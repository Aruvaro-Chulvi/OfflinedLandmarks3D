"""
Teatro romano de Mérida — Roman Theatre of Augusta Emerita, Mérida (Q2700544) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: promoted by Marcus Vipsanius Agrippa, inaugurated 16–15 BC; the present scaenae frons is a rebuilding
of the late 1st century AD (Flavian / Trajanic), reformed again in 333–337 AD (architects unknown). Excavated from
1910 (José Ramón Mélida); the frons, part of the seats and of the peristyle colonnade were rebuilt from 1962 under
José Menéndez-Pidal. The model shows the theatre as it stands today, with the restored frons. Public domain.

Measurements (see meta.json for the sources):
- Plan from OpenStreetMap relation 1316310 and way 1569394850 (the scaenae frons, 63 m) and the PNOA orthophoto (IGN,
  CC BY 4.0) in the model's axes: the edges of the seats, their openings, the ring of the upper cavea, the garden of
  the porticus with its hedges and its lattice roof (OSM ways 260417182–260417187, 260417193).
- Cavea (Wikipedia es/en): the seats of honour, the ima cavea with 22 rows, the media cavea with five and the ruined
  summa cavea. Heights checked against the IGN MDT05: the ground round the top is 8–11 m above the orchestra.
- Scaenae frons: every column placed from a frontal photograph (Wikimedia Commons, «Mérida 2024-08-20 - Teatro Romano
  03») scaled by the length of the frons: podium 2 m, lower order 6.5 m, upper order 5.4 m, 18 m above the stage
  (published 17.5 m). The two wings curve back to the exedra of the royal door (valva regia), whose two columns stand
  on their own pedestals; so do those of the side doors (valvae hospitales).
- What stands today: on the north-east half (+X) both orders with the masonry behind, the broken pediment and the
  light beams of the end bay; on the south-west half (−X) the upper order of the wing with its entablature, two
  columns with capitals and four bare shafts, open to the sky.

Axes (docs/MODEL_SPEC.md): +Y up, the scaenae frons faces +Z (heading 136°, towards the cavea), +X to the
north-east (46°). Origin at the centre of the orchestra, y = 0 on its marble floor.

    python model_sources/Q2700544_teatro_romano_de_merida.py   -> models/Q2700544/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import toledokit as T  # noqa: E402
import villakit as V  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q2700544"
rng = np.random.default_rng(1615)
arr = np.array
SEAT = arr((0.905, 0.86, 0.775))       # granite seats
GRAN = arr((0.885, 0.83, 0.735))
RUB = arr((0.84, 0.77, 0.665))         # the masonry of dark and golden stones
CONC = arr((0.80, 0.74, 0.645))        # the ruined concrete of the top
WHITE = arr((0.95, 0.925, 0.875))      # white marble
BLUE = arr((0.83, 0.85, 0.875))        # the veined marble of the shafts
STAT = arr((0.93, 0.89, 0.82))
STAGE = arr((0.86, 0.755, 0.635))
SAND = arr((0.89, 0.815, 0.69))
EARTH = arr((0.79, 0.715, 0.61))
BRK = arr((0.84, 0.64, 0.52))
DARK = arr((0.12, 0.11, 0.10))
IRON = arr((0.18, 0.18, 0.18))
HEDGE = arr((0.30, 0.40, 0.21))
LAWN = arr((0.46, 0.54, 0.31))
S_, D_, M_, W_ = "sillares", "arenisca", "mamposter", "marmol"

TH = terrain_height(QID)


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


def ccw(r):
    return list(r) if A.ring_area(r) > 0 else list(r)[::-1]


def quad(mat, P, c, n):
    A.add(mat, P, c, n)


# ── The seats ────────────────────────────────────────────────────────────────
ZE = 3.4                               # the seats end on this line, over the side entrances
R_O = 8.6                              # the orchestra
PRO = [(8.6, 0.25), (9.6, 0.55), (10.6, 0.85)]              # the three wide steps of honour
R_I0, DR, DY, N_I = 13.2, 0.80, 0.375, 22
Y_I0 = 0.95
R_I1, Y_I1 = R_I0 + N_I * DR, Y_I0 + N_I * DY                # 30.8, 9.2
R_M0, Y_M0, N_M, DRM, DYM = 33.2, 10.7, 5, 0.86, 0.43
R_M1, Y_M1 = R_M0 + N_M * DRM, Y_M0 + N_M * DYM              # 37.5, 12.85
R_S = 42.6                                                   # outer face
# openings among the seats: angle, half width (m), first and last row
HOLES = [(90, 3.3, 1, 4), (157, 0.75, 14, 17), (23, 0.75, 14, 17), (128, 0.75, 14, 17), (50, 0.75, 14, 17), (101.5, 0.75, 14, 17),
         (78.5, 0.75, 14, 17)]
STAIR = [22, 48, 76, 104, 132, 158]


def a_end(r):
    return math.asin(min(ZE / r, 0.99))


def breaks(r):
    a0 = a_end(r)
    q = {a0, math.pi - a0}
    for a, w, k0, k1 in HOLES:
        t, h = math.radians(a), w / (R_I0 + DR * (k0 + k1 + 1) / 2)
        q |= {t - h, t + h}
    for a in STAIR:
        t = math.radians(a)
        q |= {t - 0.026, t + 0.026}
    q = sorted(v for v in q if a0 - 1e-9 <= v <= math.pi - a0 + 1e-9)
    out = [q[0]]
    for v in q[1:]:
        if v - out[-1] < 0.004 and v < math.pi - a0 - 1e-6:
            continue
        n = max(1, round((v - out[-1]) * 24 / 2.3))
        b = out[-1]
        out += [b + (v - b) * (i + 1) / n for i in range(n)]
    return out


def p(r, a, y):
    a = min(max(a, a_end(r)), math.pi - a_end(r))
    return r * math.cos(a), y, r * math.sin(a)


def riser(mat, r, a, b, y0, y1, c, inward=True):
    m = (a + b) / 2
    k = -1 if inward else 1
    quad(mat, [p(r, a, y0), p(r, b, y0), p(r, b, y1), p(r, a, y1)], c, (k * math.cos(m), 0, k * math.sin(m)))


def tread(mat, r0, r1, a, b, y, c, y1=None):
    y1 = y if y1 is None else y1
    quad(mat, [p(r0, a, y), p(r0, b, y), p(r1, b, y1), p(r1, a, y1)], c, (0, 1, 0))


def in_hole(t, k):
    for a, w, k0, k1 in HOLES:
        if k0 <= k <= k1 and abs(t - math.radians(a)) < w / (R_I0 + DR * (k0 + k1 + 1) / 2):
            return a, w, k0, k1
    return None


def cavea():
    B = breaks(R_I1)
    y = 0.0
    for r, yk in PRO:                                                                  # the seats of honour
        for a, b in zip(B, B[1:]):
            riser(W_, r, a, b, y, yk, WHITE * 0.97)
            tread(W_, r, r + 1.0, a, b, yk, WHITE * rng.uniform(0.94, 1.0))
        y = yk
    for a, b in zip(B, B[1:]):                                                         # what is left of their parapet, the walk
        if rng.random() < 0.3:
            riser(W_, 11.6, a, b, 0.85, 1.65, WHITE); riser(W_, 11.8, a, b, 0.85, 1.65, WHITE, False)
            tread(W_, 11.6, 11.8, a, b, 1.65, WHITE)
        tread("losas", 11.6, R_I0, a, b, 0.85, GRAN)
    for k in range(N_I):
        r, y = R_I0 + k * DR, Y_I0 + k * DY
        for a, b in zip(B, B[1:]):
            t = (a + b) / 2
            if b <= a_end(r) + 1e-6 or a >= math.pi - a_end(r) - 1e-6:
                continue
            h = in_hole(t, k)
            c = SEAT * rng.uniform(0.95, 1.05)
            if h:
                y0 = Y_I0 + h[2] * DY - 0.1
                tread("losas", r, r + DR, a, b, y0, GRAN * 0.95)
                if k == h[3]:                                                          # the mouth of the passage under the seats
                    riser(D_, r + DR, a, b, y0, y + DY, GRAN)
                    if h[1] < 1:
                        riser("vidrio", r + DR - 0.03, a + 0.006, b - 0.006, y0, min(y + DY - 0.1, y0 + 1.9), DARK)
                for e, s in ((math.radians(h[0]) - h[1] / (R_I0 + DR * (h[2] + h[3] + 1) / 2), 1), (math.radians(h[0]) + h[1] / (R_I0 + DR * (h[2] + h[3] + 1) / 2), -1)):
                    if abs((a if s > 0 else b) - e) < 1e-6:
                        quad(D_, [p(r, e, y0), p(r + DR, e, y0), p(r + DR, e, y + DY + 0.12), p(r, e, y + DY + 0.12)], GRAN, (-s * math.sin(e), 0, s * math.cos(e)))
                continue
            if any(abs(t - math.radians(q)) < 0.02 for q in STAIR):                    # the stairs: two steps for each row
                c = GRAN * 1.04
                riser(D_, r, a, b, y - 0.02, y + DY / 2, c); tread(D_, r, r + DR / 2, a, b, y + DY / 2, c)
                riser(D_, r + DR / 2, a, b, y + DY / 2, y + DY, c); tread(D_, r + DR / 2, r + DR, a, b, y + DY, c)
                continue
            d = rng.uniform(-0.02, 0.02)
            riser(D_, r, a, b, y - 0.03, y + DY + d, c * 0.97)
            tread(D_, r, r + DR, a, b, y + DY + d, c)
    # the walk, the wall behind it with its small arches, the five rows of the middle seats
    for a, b in zip(B, B[1:]):
        tread("losas", R_I1, R_M0, a, b, Y_I1, GRAN)
    n = 24
    a0 = a_end(R_M0)
    E = [a0 + (math.pi - 2 * a0) * i / n for i in range(n + 1)]
    for i, (a, b) in enumerate(zip(E, E[1:])):
        P, Q = p(R_M0, a, 0), p(R_M0, b, 0)
        L = math.dist((P[0], P[2]), (Q[0], Q[2]))
        with A.side((Q[0], Q[2]), (P[0], P[2])):
            o = T.op("round", 0, 1.0, Y_I1 + 0.02, Y_I1 + 1.3, 5)
            ops = [o] if i % 4 == 2 else []
            T.wall(-L / 2, L / 2, Y_I1 - 0.1, Y_M0, GRAN * rng.uniform(0.96, 1.04), None, ops, course=0, mat=S_)
            for q in ops:
                T.reveal(D_, q, 0.6, GRAN * 0.9, DARK, pmat="vidrio")
                T.arch(D_, q, 0.2, GRAN * 1.05, 0.03, edge=0.03)
    for k in range(N_M):
        r, y = R_M0 + k * DRM, Y_M0 + k * DYM
        for a, b in zip(B, B[1:]):
            bad = rng.random() < 0.14
            c, mat = (SEAT * rng.uniform(0.93, 1.03), D_) if not bad else (CONC, M_)
            d = 0 if not bad else -rng.uniform(0.05, 0.3)
            if k:
                riser(mat, r, a, b, y - 0.35, y + DYM + d, c * 0.97)
            tread(mat, r, r + DRM, a, b, y + (DYM if k else 0) + d, c)
    # the ends of the seats over the side entrances, with their stepped coping
    prof = [(r, r + 1.0, y) for r, y in PRO] + [(11.6, R_I0, 0.85)] + [(R_I0 + k * DR, R_I0 + (k + 1) * DR, Y_I0 + (k + 1) * DY) for k in range(N_I)]
    prof += [(R_I1, R_M0, Y_I1)] + [(R_M0 + k * DRM, R_M0 + (k + 1) * DRM, Y_M0 + (DYM * (k + 1) if k else 0)) for k in range(N_M)]
    for s in (1, -1):
        for r0, r1, y in prof:
            x0, x1 = (s * math.sqrt(max(r * r - ZE * ZE, 0)) for r in (r0, r1))
            h = y + (0.12 if y > 1 else 0.0)
            quad(S_, [(x0, -1.5, ZE), (x1, -1.5, ZE), (x1, h, ZE), (x0, h, ZE)], GRAN * rng.uniform(0.95, 1.04), (0, 0, -1))


def summa():
    """The top of the cavea: seven masses of old concrete between their passages, and the outer wall."""
    cuts = [math.radians(q) for q in (28, 48, 69, 90, 111, 132, 152)]
    a0 = a_end(R_S)
    S = [R_M1, 38.7, 40.0, 41.4, R_S]
    n = 66
    E = [a0 + (math.pi - 2 * a0) * i / n for i in range(n + 1)]
    top = np.zeros((5, n + 1))
    base = [Y_M1 + 0.5, Y_M1 + 1.0, Y_M1 + 1.6, Y_M1 + 1.7, Y_M1 + 0.8]
    for i, a in enumerate(E):
        d = min(abs(a - q) for q in cuts)
        side = math.degrees(a)
        for k in range(5):
            y = base[k] + 0.7 * math.sin(5.3 * a + 1.1 * k) + 0.45 * math.sin(23 * a + 2 * k) + rng.uniform(-0.25, 0.25)
            if side > 128:
                y -= 0.9
            if d < 0.026:                                                              # the passages
                y = Y_M1 - 0.1
            top[k, i] = max(y, Y_M1 - 0.1)
    for i in range(n):
        a, b = E[i], E[i + 1]
        quad(M_, [p(R_M1, a, Y_M1 - 1), p(R_M1, b, Y_M1 - 1), p(R_M1, b, top[0, i + 1]), p(R_M1, a, top[0, i])], CONC * rng.uniform(0.95, 1.05),
             (-math.cos((a + b) / 2), 0, -math.sin((a + b) / 2)))
        for k in range(4):
            c = CONC * rng.uniform(0.94, 1.06)
            P, Q, R, U = p(S[k], a, top[k, i]), p(S[k], b, top[k, i + 1]), p(S[k + 1], b, top[k + 1, i + 1]), p(S[k + 1], a, top[k + 1, i])
            A.up(M_, [P, Q, R], c); A.up(M_, [P, R, U], c * 0.98)
        P, Q = p(R_S, a, 0), p(R_S, b, 0)
        lo = min(gy(P[0], P[2]), gy(Q[0], Q[2]), gy(P[0] * 1.06, P[2] * 1.06)) - 2.2
        L = math.dist((P[0], P[2]), (Q[0], Q[2]))
        deg = math.degrees((a + b) / 2)
        g = max(gy(P[0] * 1.03, P[2] * 1.03), gy(Q[0] * 1.03, Q[2] * 1.03))
        with A.side((P[0], P[2]), (Q[0], Q[2])):                                       # outside: ashlar below, broken rubble on top
            y1 = min(top[4, i], top[4, i + 1])
            ys = min(y1 - 0.4, g + 5.4)
            A.rect(S_, -L / 2, L / 2, lo, ys, GRAN * rng.uniform(0.94, 1.04))
            A.add(M_, [(-L / 2, ys, 0), (L / 2, ys, 0), (L / 2, top[4, i + 1], 0), (-L / 2, top[4, i], 0)], CONC * 1.03, (0, 0, 1))
            if i % 9 == 4 and y1 - g > 3.6:                                             # its doors
                o = T.op("round", 0, 1.35, g - 0.3, g + 2.5, 7)
                T.arch(D_, o, 0.32, GRAN * 1.05, 0.10, edge=0.1)
                A.flat("vidrio", T.outline(o), DARK, 0.04)
        if rng.random() < 0.8:
            r, t = rng.uniform(38.4, 42.0), a + rng.uniform(0, 1) * (b - a)
            if min(abs(t - q) for q in cuts) > 0.035:
                P = p(r, t, 0)
                k = 1 if r < 39.3 else 2 if r < 41 else 3
                A.boulder(M_, P[0], top[k, i], P[2], rng.uniform(0.5, 1.25), CONC * rng.uniform(0.95, 1.1), int(rng.integers(9999)), 7, (1, rng.uniform(0.6, 1.0), 1))
    for s in (1, -1):                                                                  # its ends
        E_ = [(s * math.sqrt(r * r - ZE * ZE), top[k, 0 if s > 0 else n]) for k, r in enumerate(S)]
        for (x0, y0), (x1, y1) in zip(E_, E_[1:]):
            quad(M_, [(x0, -1.5, ZE), (x1, -1.5, ZE), (x1, y1, ZE), (x0, y0, ZE)], RUB, (0, 0, -1))


def parodoi():
    """The two side entrances: paved passages, still vaulted under the top of the seats."""
    for s in (1, -1):
        x0, x1, xo = 8.6, 24.5, 41.5
        g = gy(s * 44, 1.6)
        n = 10
        for i in range(n):
            a, b = x0 + (xo + 1.5 - x0) * i / n, x0 + (xo + 1.5 - x0) * (i + 1) / n
            f = lambda x: 0.02 + max(0, x - 22) / (xo - 22) * max(0.3, min(g, 5.0))    # noqa: E731
            quad("losas", [(s * a, f(a), Z_P), (s * b, f(b), Z_P), (s * b, f(b), ZE), (s * a, f(a), ZE)], GRAN * rng.uniform(0.95, 1.03), (0, 1, 0))
        # the vaulted stretch
        w = (ZE - Z_P) / 2
        zc = (ZE + Z_P) / 2
        for xa, xb, h in ((x1, 31.0, 5.6), (36.0, xo, 7.4)):
            yf = f(xa)
            o = T.op("round", 0, 2 * w - 0.7, yf - 0.4, yf + 3.9, 9)
            for x, d in ((xa, -90), (xb, 90)):
                with A.at(d * s, s * x, zc):
                    T.wall(-w, w, yf - 0.4, max(h, yf + 4.5), RUB, None, [o], course=0, mat=M_)
                    T.arch(D_, o, 0.42, GRAN * 1.05, 0.06, foot=2.0, edge=0.06)
                    T.reveal(M_, o, (xb - xa) / 2 + 0.05, RUB * 0.75)
            A.up(M_, [(s * xa, max(h, yf + 4.5), Z_P), (s * xb, max(h, yf + 4.5), Z_P), (s * xb, max(h, yf + 4.5), ZE), (s * xa, max(h, yf + 4.5), ZE)], CONC)
            quad(M_, [(s * xa, 0, Z_P), (s * xb, 0, Z_P), (s * xb, max(h, yf + 4.5), Z_P), (s * xa, max(h, yf + 4.5), Z_P)], RUB, (0, 0, -1))
            for q in range(3):
                A.boulder(M_, s * rng.uniform(xa + 0.8, xb - 0.8), max(h, yf + 4.5), rng.uniform(Z_P + 0.6, ZE - 0.5), rng.uniform(0.5, 0.9), CONC, 60 + q)
        for a, b in ((x1, 31.0), (31.0, 36.0), (36.0, xo)):                             # the wall on the side of the stage building
            A.bx(M_, *sorted((s * a, s * b)), -1.5, f(b) + 1.0 if a == 31.0 else f(b) + 1.6, Z_P - 0.9, Z_P, RUB, "xXzZY")


# ── Orchestra and stage ──────────────────────────────────────────────────────────
Z_P, YS = 0.0, 1.2                     # front of the stage (pulpitum) and its floor


def orchestra():
    n = 40
    ring = [(12.0, ZE), (12.0, Z_P), (-12.0, Z_P), (-12.0, ZE)]
    a0 = a_end(R_O)
    ring = [(R_O * math.cos(a), R_O * math.sin(a)) for a in np.linspace(a0, math.pi - a0, n)] + [(-8.6, Z_P - 1.2), (8.6, Z_P - 1.2)]
    A.deck("losas", ccw(ring), -0.03, SAND)
    tw, td = 1.25, 0.85
    for i in range(12):                                                                # white and bluish marble slabs
        z = Z_P + 0.05 + i * td
        for k in range(-9, 9):
            x = k * tw + (tw / 2 if i % 2 else 0)
            if max(math.hypot(x, z + td), math.hypot(x + tw, z + td)) > R_O and z + td > ZE - 1 or abs(x) > 8.4 or x + tw > 8.4:
                continue
            c = WHITE * 0.97 if rng.random() < 0.6 else arr((0.76, 0.77, 0.785))
            A.add(W_, [(x + 0.02, 0.005, z + 0.02), (x + tw - 0.02, 0.005, z + 0.02), (x + tw - 0.02, 0.005, z + td - 0.02), (x + 0.02, 0.005, z + td - 0.02)],
                  c * rng.uniform(0.95, 1.03), (0, 1, 0))
    front = [(-30.4, Z_P)]                                                              # the front of the stage with its niches
    for x, k in ((-14.4, 1), (-11.0, 0), (-7.4, 1), (-3.7, 0), (0, 1), (3.7, 0), (7.4, 1), (11.0, 0), (14.4, 1)):
        if k:
            front += [(x - 1.15 * math.cos(t), Z_P - 1.15 * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
        else:
            front += [(x - 1.1, Z_P), (x - 1.1, Z_P - 0.85), (x + 1.1, Z_P - 0.85), (x + 1.1, Z_P)]
    front += [(30.4, Z_P), (30.4, -7.6), (9.0, -7.6), (4.0, -11.6), (-4.0, -11.6), (-9.0, -7.6), (-30.4, -7.6)]
    ring = ccw(front)
    A.deck("suelo", ring, YS, STAGE)
    for a, b, L in A.sides(ring):
        if a[1] < -3 or b[1] < -3:
            continue
        with A.side(a, b):
            A.rect(D_, -L / 2, L / 2, -0.8, YS, GRAN * rng.uniform(0.95, 1.04))
            A.bx(D_, -L / 2, L / 2, YS - 0.16, YS + 0.05, -0.35, 0.06, GRAN * 1.06, "xXZYy")
    for s in (1, -1):
        for k in range(4):
            A.bx(D_, *sorted((s * 5.05, s * 6.0)), 0.0, YS * (k + 1) / 5, Z_P + 0.05, Z_P + 1.3 - 0.32 * k, SEAT, "xXZY")


# ── The scaenae frons ────────────────────────────────────────────────────────────
ZC, ZW = -4.5, -7.1                    # axis of the front columns; face of the wall
Y0 = YS + 2.0                          # top of the podium
Y1 = Y0 + 6.5                          # capitals of the lower order
Y2 = Y1 + 1.4                          # its entablature
Y3 = Y2 + 1.3                          # the pedestal of the upper order
Y4 = Y3 + 5.4
Y5 = Y4 + 1.4
EC = (3.6, ZC)                         # the quarter ellipse of the wings towards the royal door


def el(ax, az, deg):
    t = math.radians(deg)
    return EC[0] + ax * math.cos(t), EC[1] - az * math.sin(t)


WING = [el(4.65, 4.1, d) for d in range(78, -1, -13)] + [(16.7, ZC), (16.7, ZW - 0.3), (9.9, ZW - 0.3)] + [el(6.85, 6.5, d) for d in (25, 40, 55, 70, 80)]
WCOL = [el(4.65, 4.1, 69), el(4.65, 4.1, 44), (8.25, ZC), (11.15, ZC), (13.95, ZC), (16.7, ZC), (16.7, -6.45)]
DOOR = [(18.9, ZC + 0.1), (22.1, ZC + 0.1)]
END = [(24.5, ZC), (29.4, ZC), (29.4, ZW - 0.3), (24.5, ZW - 0.3)]
ECOL = [(24.5, ZC), (26.95, ZC), (29.4, ZC), (24.5, -6.45)]
WALL = [(31.6, ZW), (9.9, ZW)] + [el(6.85, 6.5, d) for d in (25, 40, 55, 70, 88)] + [(1.75, -11.0)]


def mir(r, s):
    return [(s * x, z) for x, z in r]


def ringed(mat, r, prof, c, soffit=True, top=None):
    """A band with a profile round a plan ring, with its soffit."""
    r = ccw(r)
    A.mould(mat, r, prof, c, top)
    if soffit:
        A.mesh(mat, A.cap(ccw(A.grow(r, prof[0][0])), prof[0][1], c * 0.75, up=False))


def dentils(r, y, h, out, c):
    for a, b, L in A.sides(ccw(A.grow(ccw(r), out - 0.18))):
        if L < 1.0 and abs(a[1] - ZW) < 1 or min(a[1], b[1]) < -10.4 and L > 3:
            continue
        with A.side(a, b):
            n = max(1, int(L / 0.42))
            for i in range(n):
                u = -L / 2 + L * (i + 0.5) / n
                A.bx(W_, u - 0.09, u + 0.09, y, y + h, -0.1, 0.16, c, "xXZy")


def entablature(r, y, h, c=None, fine=True):
    c = WHITE if c is None else c
    e = 0.36
    ringed(W_, r, [(e, y), (e, y + 0.2 * h), (e + 0.04, y + 0.2 * h), (e + 0.04, y + 0.4 * h), (e + 0.09, y + 0.4 * h), (e + 0.09, y + 0.45 * h)], c)
    ringed(D_, r, [(e, y + 0.45 * h), (e, y + 0.72 * h)], GRAN * 1.05, False)
    ringed(W_, r, [(e + 0.1, y + 0.72 * h), (e + 0.1, y + 0.84 * h), (e + 0.46, y + 0.84 * h), (e + 0.5, y + 0.92 * h), (e + 0.56, y + h)], c * 0.99, False, c * 0.97)
    if fine:
        dentils(r, y + 0.72 * h, 0.12 * h, e + 0.42, c * 0.95)


def podium(r):
    e = 0.62
    ringed(W_, r, [(e + 0.2, YS), (e + 0.2, YS + 0.22), (e + 0.1, YS + 0.34)], WHITE * 0.95, False, WHITE * 0.95)
    ringed(D_, r, [(e, YS + 0.3), (e, Y0 - 0.24)], GRAN, False)
    ringed(W_, r, [(e + 0.02, Y0 - 0.26), (e + 0.2, Y0 - 0.14), (e + 0.2, Y0)], GRAN * 1.05, False, GRAN * 1.02)


def col(x, z, y0, y1, r, cap=True):
    b = BLUE * rng.uniform(0.95, 1.05) if rng.random() < 0.75 else WHITE * 0.97
    if cap:
        A.column(W_, x, z, y0, y1, r, b, "corinthian", 12, None, WHITE)
    else:                                                                              # a bare shaft on its base
        A.bx(W_, x - 1.4 * r, x + 1.4 * r, y0, y0 + 0.3 * r, z - 1.4 * r, z + 1.4 * r, WHITE, "xXzZY")
        A.lat(W_, [(1.38 * r, y0 + 0.3 * r), (1.38 * r, y0 + 0.55 * r), (1.1 * r, y0 + 0.75 * r), (r, y0 + 0.76 * r), (0.88 * r, y1), (0.0, y1 + 0.02)], b, 12, x, z)


def frons():
    for s in (1, -1):
        w, e = mir(WING, s), mir(END, s)
        d = mir([(18.25, ZC + 0.1), (22.75, ZC + 0.1), (22.75, ZW - 0.3), (18.25, ZW - 0.3)], s)
        for r in (w, e):
            podium(r)
            entablature(r, Y1, Y2 - Y1)
        entablature(d, Y1, Y2 - Y1)
        for r in (w, e, d):                                                            # the marble pedestal of the upper order
            ringed(W_, r, [(0.42, Y2), (0.42, Y2 + 0.16), (0.32, Y2 + 0.2), (0.32, Y3 - 0.22), (0.42, Y3 - 0.16), (0.42, Y3)], WHITE * 0.98, False, WHITE * 0.95)
        for x, z in WCOL + ECOL:
            col(s * x, z, Y0, Y1, 0.37)
        for x, z in DOOR + [(3.05, ZC - 0.25)]:                                        # columns on their own pedestals
            h, q = (0.72, 0.42) if x < 4 else (0.62, 0.38)
            A.bx(W_, s * x - h - 0.12, s * x + h + 0.12, YS, YS + 0.3, z - h - 0.12, z + h + 0.12, WHITE * 0.95, "xXzZY")
            A.bx(D_, s * x - h, s * x + h, YS + 0.3, Y0 - 0.2, z - h, z + h, GRAN, "xXzZ")
            A.bx(W_, s * x - h - 0.12, s * x + h + 0.12, Y0 - 0.2, Y0, z - h - 0.12, z + h + 0.12, GRAN * 1.05, "xXzZYy")
            col(s * x, z, Y0, Y1 + (0.25 if x < 4 else 0), q)
        # the beam from the column of the royal door back to the wall
        x = s * 3.05
        A.bx(W_, x - 0.4, x + 0.4, Y1 + 0.25, Y1 + 0.95, -10.9, ZC + 0.25, WHITE, "xXzZYy")
        A.bx(W_, x - 0.52, x + 0.52, Y1 + 0.95, Y1 + 1.15, -10.9, ZC + 0.37, WHITE, "xXzZYy")
        # upper order
        for x, z in WCOL:
            col(s * x, z, Y3, Y4, 0.30)
        entablature(w, Y4, Y5 - Y4, WHITE * 0.99)
        for a, b, L in A.sides(ccw(A.grow(ccw(w), 0.85))):                              # its worn top
            if L > 2.0 and max(a[1], b[1]) > -4:
                with A.side(a, b):
                    for u in np.arange(-L / 2 + 0.3, L / 2 - 0.3, 0.55):
                        if rng.random() < 0.7:
                            A.bx(D_, u - 0.24, u + 0.24, Y5 - 0.02, Y5 + rng.uniform(0.08, 0.24), -0.5, -0.04, GRAN * rng.uniform(0.95, 1.08), "xXzZY")
        if s > 0:
            for x, z in DOOR:
                col(x, z, Y3, Y4, 0.30)
            for x in (18.9, 22.1):                                                      # light beams back to the wall, the broken pediment
                A.bx(W_, x - 0.3, x + 0.3, Y4, Y4 + 0.55, ZW, ZC + 0.4, WHITE, "xXzZYy")
            A.bx(W_, 18.35, 22.65, Y4, Y4 + 0.5, ZC - 0.25, ZC + 0.45, WHITE, "xXzZYy")
            A.bx(D_, 18.4, 22.6, Y4 + 0.5, Y4 + 0.85, ZC - 0.25, ZC + 0.42, GRAN * 1.05, "xXzZ")
            A.bx(W_, 17.95, 23.05, Y4 + 0.85, Y4 + 1.12, ZC - 0.25, ZC + 0.85, WHITE, "xXzZYy")
            for u in np.arange(18.2, 22.9, 0.42):
                A.bx(W_, u - 0.08, u + 0.08, Y4 + 0.7, Y4 + 0.86, ZC + 0.4, ZC + 0.72, WHITE * 0.95, "xXZy")
            with A.at(0, 20.5, ZC):
                yb = Y4 + 1.12
                for q in (-1, 1):
                    A.slab(D_, [(q * 0.45, yb), (q * 2.1, yb), (q * 1.55, yb + 0.55), (q * 0.45, yb + 1.05)], -0.2, 0.38, GRAN * 1.06)
                    pts = [(2.5 * math.sin(t), yb - 1.2 + 2.62 * math.cos(t)) for t in np.linspace(0.16, 1.02, 6)]
                    for (u0, v0), (u1, v1) in zip(pts, pts[1:]):                        # the curved cornice, open at the middle
                        A.slab(W_, [(q * u0, v0), (q * u1, v1), (q * u1 * 1.1, v1 + 0.3), (q * u0 * 1.1, v0 + 0.3)], -0.25, 0.85, WHITE)
            for x, z in ECOL:
                col(x, z, Y3, Y4 - 0.6, 0.29)
            yb = Y4 - 0.6
            for q in ((24.2, 29.7, ZC - 0.25, ZC + 0.28), (24.2, 24.75, ZW, ZC - 0.25), (29.15, 29.7, ZW, ZC - 0.25)):
                A.bx(W_, q[0], q[1], yb, yb + 0.55, q[2], q[3], WHITE, "xXzZYy")
        else:
            for x, z in DOOR:
                col(-x, z, Y3, Y4, 0.30)
            for (x, z), h in zip(ECOL, (4.6, 4.3, 3.3, 4.0)):
                col(-x, z, Y3, Y3 + h, 0.29, False)
        # statues between the columns, on the podium
        for k, (x, z) in enumerate(((9.7, -5.6), (12.5, -5.6), (15.3, -5.7), (28.1, -5.6))):
            if (k == 2 and s > 0) or (k == 3 and s < 0):
                continue
            A.bx(W_, s * x - 0.36, s * x + 0.36, Y0, Y0 + 0.22, z - 0.3, z + 0.3, STAT, "xXzZY")
            A.person(W_, s * x, Y0 + 0.22, z, 2.15, STAT * rng.uniform(0.96, 1.04), rng.uniform(-12, 12), "stand", k % 2)
        wall(s)
    # the royal door: its jambs and lintel with the seated goddess on it
    with A.at(0, 0, -11.0):
        A.bx(M_, -4.0, -1.75, YS - 1, Y1 + 1.1, -1.7, 0.0, RUB, "xXzZY")
        A.bx(M_, 1.75, 4.0, YS - 1, Y1 + 2.6, -1.7, 0.0, RUB, "xXzZY")
        A.bx(D_, -1.95, 1.95, YS + 5.7, YS + 6.55, -1.5, 0.12, GRAN * 1.04, "xXzZYy")
        for s in (-1, 1):
            A.bx(D_, *sorted((s * 1.55, s * 1.95)), YS, YS + 5.7, -1.5, 0.12, GRAN * 1.04, "xXzZ")
        for k in range(4):
            A.bx("losas", -2.4, 2.4, YS - 0.05, YS + 0.18 * (k + 1), -1.6, 1.9 - 0.38 * k, GRAN, "xXZY")
        A.bx(W_, -0.55, 0.55, YS + 6.55, YS + 7.35, -1.1, -0.2, STAT, "xXzZY")
        A.person(W_, 0, YS + 6.7, -0.5, 2.5, STAT, 0, "sit", 0)


def wall(s):
    """The masonry behind the columns: complete to the top on the north-east half, broken at the first floor on the other."""
    W = mir(WALL, s)
    if s < 0:
        W = W[::-1]
    # from the end towards the royal door (s > 0) or the other way
    tall = lambda x: (Y5 + 0.4 if 6 < x < 19.5 else Y5 + 0.4 - (x - 19.5) * 0.55 if x >= 19.5 else Y3 + 0.4 + (x - 1.7) * 2.0) if s > 0 else (  # noqa: E731
        Y2 + 0.7 if x > 9 else Y2 + 1.8 if x > 4 else Y2 - 0.2)
    for a, b in zip(W, W[1:]):
        L = math.dist(a, b)
        n = max(1, round(L / 1.45))
        q = (arr(b) - arr(a)) / L
        nrm = arr((-q[1], q[0]))
        if nrm[1] < 0:
            nrm = -nrm
        for i in range(n):
            P, Q = arr(a) + q * L * i / n, arr(a) + q * L * (i + 1) / n
            m = abs((P[0] + Q[0]) / 2)
            y0, y1 = (tall(abs(t[0])) + 0.55 * math.sin(3.1 * t[0]) + 0.3 * math.sin(7.7 * t[0] + 1) for t in (P, Q))
            c = RUB * rng.uniform(0.95, 1.05)
            door = 19.7 < m < 21.3
            yb = YS + 3.9 if door else -1.5
            B_ = [tuple(P - nrm * 1.7), tuple(Q - nrm * 1.7)]
            quad(M_, [(P[0], yb, P[1]), (Q[0], yb, Q[1]), (Q[0], y1, Q[1]), (P[0], y0, P[1])], c, (nrm[0], 0, nrm[1]))
            quad(M_, [(B_[0][0], yb, B_[0][1]), (B_[1][0], yb, B_[1][1]), (B_[1][0], y1, B_[1][1]), (B_[0][0], y0, B_[0][1])], c, (-nrm[0], 0, -nrm[1]))
            A.up(M_, [(P[0], y0, P[1]), (Q[0], y1, Q[1]), (B_[1][0], y1, B_[1][1]), (B_[0][0], y0, B_[0][1])], CONC)
            if door:
                quad("vidrio", [(P[0], YS, P[1] - 0.9), (Q[0], YS, Q[1] - 0.9), (Q[0], yb, Q[1] - 0.9), (P[0], yb, P[1] - 0.9)], DARK, (0, 0, 1))
                A.up(M_, [(P[0], yb, P[1]), (Q[0], yb, Q[1]), (B_[1][0], yb, B_[1][1]), (B_[0][0], yb, B_[0][1])], RUB * 0.7)
    x = s * 20.5
    for q in (-1, 1):                                                                  # the side door: jambs, lintel, steps
        A.bx(D_, *sorted((x + q * 0.72, x + q * 1.1)), YS, YS + 3.9, ZW - 0.9, ZW + 0.12, GRAN, "xXzZ")
    A.bx(D_, x - 1.1, x + 1.1, YS + 3.6, YS + 4.2, ZW - 0.9, ZW + 0.14, GRAN * 1.04, "xXzZYy")
    for k in range(3):
        A.bx("losas", x - 1.15, x + 1.15, YS, YS + 0.2 * (k + 1), ZW, ZC + 0.4 - 0.5 * k, GRAN, "xXZY")
    # marble pilasters still standing against the wall, some to the top
    for x_ in (10.6, 12.6, 15.0, 17.3, 23.6, 25.7, 28.2):
        h = rng.choice([1.0, 1.0, 0.75, 0.5])
        A.bx(D_, s * x_ - 0.24, s * x_ + 0.24, Y0 if 8 < x_ < 17 or x_ > 24 else YS, Y0 + (Y1 - Y0) * h, ZW - 0.1, ZW + 0.16, GRAN * 1.05, "xXZY")
        if s > 0 and x_ < 20:
            A.bx(D_, x_ - 0.22, x_ + 0.22, Y3, Y3 + (Y4 - Y3) * rng.uniform(0.7, 1.0), ZW - 0.1, ZW + 0.14, GRAN * 1.05, "xXZY")
    for x_ in (11.6, 14.2, 26.6):                                                      # slabs of the old facing
        for k in range(4):
            if rng.random() < 0.7:
                y = Y0 + 2.2 + k * 1.05
                with A.at(0, s * x_, ZW):
                    A.flat(W_, [(-0.3, y), (0.24, y - 0.1), (0.33, y + 0.55), (-0.1, y + 0.7)], WHITE * 0.92, 0.09)
    # the end wall and the piers of the rear
    X = s * 31.6
    A.bx(M_, *sorted((X, X - s * 1.5)), -1.5, Y2 + (0.6 if s < 0 else 2.6), -9.0, ZW + 3.6, RUB, "xXzZY")
    for k, x_ in enumerate((6.2, 10.6, 15.0, 18.4, 22.8, 27.2, 30.8)):
        t = tall(x_) - rng.uniform(0.3, 1.4)
        z = -8.7 if x_ > 9 else -11.8
        A.bx(M_, s * x_ - 0.75, s * x_ + 0.75, -1.5, t, z - 1.9, z + 0.3, RUB * rng.uniform(0.96, 1.05), "xXzZY")
        A.bx(D_, s * x_ - 0.8, s * x_ + 0.8, -1.5, YG + 2.2, z - 1.97, z - 1.5, GRAN, "xXzZY")


# ── Behind the stage: the rooms and the garden of the porticus ───────────────────
YG = 1.0
GARDEN = {   # OSM ways, in model metres (x, z)
    "bed_w_out": [(-3.6, -58.9), (-3.4, -56.5), (-24.5, -56.2), (-24.6, -26.3), (-28.1, -26.4), (-27.8, -59.0)],
    "bed_e_out": [(26.5, -27.7), (25.8, -59.1), (3.6, -58.8), (3.3, -56.5), (23.0, -56.5), (24.0, -27.6)],
    "bed_w_in": [(-4.0, -52.8), (-3.3, -52.1), (-3.3, -51.2), (-3.9, -50.6), (-18.3, -50.5), (-18.6, -28.4),
                 (-12.8, -28.0), (-12.3, -27.1), (-12.8, -26.3), (-20.9, -26.4), (-20.4, -52.9)],
    "bed_e_in": [(3.0, -53.2), (20.2, -53.4), (20.9, -26.8), (12.5, -26.6), (12.0, -27.5), (12.6, -28.3),
                 (13.6, -28.4), (18.8, -28.7), (18.0, -51.3), (3.0, -51.6), (2.6, -52.2), (2.7, -52.9)],
    "lawn_e": [(4.0, -49.8), (17.0, -50.0), (17.5, -29.7), (14.8, -29.8), (14.7, -30.7), (14.4, -31.4),
               (13.5, -31.7), (12.4, -31.5), (11.9, -30.7), (11.8, -30.0), (3.4, -29.5), (3.7, -35.3),
               (5.8, -36.2), (7.4, -37.8), (7.8, -40.0), (6.7, -42.2), (5.2, -43.7), (4.0, -43.8)],
    "lawn_w": [(-3.3, -49.5), (-17.1, -49.5), (-17.4, -29.5), (-11.9, -29.7), (-11.4, -31.0), (-10.9, -31.8),
               (-9.9, -32.2), (-8.7, -31.5), (-8.1, -30.6), (-8.0, -29.4), (-3.0, -29.8), (-3.0, -35.4),
               (-5.7, -35.7), (-7.2, -36.6), (-8.1, -38.6), (-7.9, -40.5), (-7.2, -42.3), (-6.3, -43.2),
               (-4.7, -43.4), (-3.7, -43.4)],
}


def ruin(x0, x1, z0, z1, y0, h, c=None, amp=0.35):
    c = RUB if c is None else c
    along = abs(x1 - x0) > abs(z1 - z0)
    n = max(1, round(max(abs(x1 - x0), abs(z1 - z0)) / 1.5))
    t = 0.0
    for i in range(n):
        a, b = i / n, (i + 1) / n
        q = (x0 + (x1 - x0) * a, x0 + (x1 - x0) * b, z0, z1) if along else (x0, x1, z0 + (z1 - z0) * a, z0 + (z1 - z0) * b)
        t = 0.6 * t + rng.normal(0, amp)
        A.bx(M_, *sorted(q[:2]), y0, y0 + max(0.4, h + t), *sorted(q[2:]), c * rng.uniform(0.95, 1.05), "xXzZY")


def rear():
    ring = ccw([(-37.0, -8.0), (37.0, -8.0), (37.0, -70.0), (-37.0, -70.0)])
    A.deck("suelo", ring, YG, SAND)
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            A.rect(M_, -L / 2, L / 2, -2.5, YG, RUB)
    for s in (1, -1):                                                                  # the rooms
        for xa, xb, h in ((2.4, 9.0, 3.4), (10.6, 19.0, 2.2), (21.0, 31.0, 1.6)):
            ruin(s * xa, s * xb, -17.6, -16.5, YG - 0.5, h)
        for x in (2.4, 9.8, 20.0, 31.0):
            ruin(s * x - 0.45, s * x + 0.45, -16.5, -11.0, YG - 0.5, 1.8)
    for k in ("bed_w_out", "bed_e_out", "bed_w_in", "bed_e_in"):                       # hedges
        r = ccw(GARDEN[k])
        A.deck("jardin", r, YG + 0.75, HEDGE)
        for a, b, L in A.sides(r):
            with A.side(a, b):
                A.rect("jardin", -L / 2, L / 2, YG - 0.1, YG + 0.75, HEDGE * 0.85)
    for k in ("lawn_e", "lawn_w"):
        A.deck("jardin", ccw(GARDEN[k]), YG + 0.05, LAWN)
    A.lat(D_, [(3.0, YG), (3.0, YG + 0.5), (2.65, YG + 0.5), (2.65, YG + 0.35)], SEAT, 24, 0, -40.0)
    A.lat("water", [(2.65, YG + 0.36), (0.0, YG + 0.361)], (0.24, 0.31, 0.30), 24, 0, -40.0)
    A.lat(D_, [(0.35, YG + 0.36), (0.22, YG + 0.8), (0.5, YG + 1.0), (0.0, YG + 0.95)], SEAT, 10, 0, -40.0)
    # the double colonnade round the garden: stumps, some still with their red stucco
    rows = []
    for d in (0.0, 4.2):
        xe, ze = 30.4 + d, -63.0 - d
        for z in np.arange(-24.5, ze, -3.7):
            rows.append((-xe, z))
            if z > -38.0:
                rows.append((xe - 2.6, z))
        for x in np.arange(-xe, 27.5, 3.7):
            if abs(x) > 4.0:
                rows.append((x, ze))
    for x in np.arange(-28.0, 27.0, 3.7):
        rows.append((x, -21.6))
    for x, z in rows:
        h = float(rng.choice([0.6, 1.0, 1.6, 2.4, 3.7], p=[0.22, 0.26, 0.2, 0.18, 0.14]))
        c = BRK if rng.random() < 0.3 else GRAN
        A.bx(D_, x - 0.42, x + 0.42, YG, YG + 0.22, z - 0.42, z + 0.42, GRAN, "xXzZY")
        if h > 3:
            A.column(D_, x, z, YG + 0.2, YG + 3.9, 0.29, GRAN, "tuscan", 10)
        else:
            A.lat(D_, [(0.36, YG + 0.22), (0.36, YG + 0.36), (0.3, YG + 0.42), (0.28, YG + 0.2 + h), (0.0, YG + 0.22 + h)], c * rng.uniform(0.94, 1.05), 10, x, z)
    # the stretch under its modern lattice roof, on the north-east side
    for z in np.arange(-39.4, -61.5, -3.6):
        for x in (27.0, 34.4):
            A.column(D_, x, z, YG, YG + 3.9, 0.29, GRAN, "tuscan", 10)
    for x in np.arange(26.4, 35.2, 0.95):
        A.bx("madera", x - 0.09, x + 0.09, YG + 4.0, YG + 4.25, -60.6, -38.6, (0.80, 0.76, 0.69), "xXzZYy")
    for z in np.arange(-60.4, -38.4, 1.0):
        A.bx("madera", 26.0, 35.4, YG + 4.25, YG + 4.42, z - 0.08, z + 0.08, (0.86, 0.82, 0.75), "xXzZYy")
    for x in (27.0, 34.4):
        A.bx("madera", x - 0.2, x + 0.2, YG + 3.88, YG + 4.02, -60.8, -38.4, (0.72, 0.66, 0.58), "xXzZYy")
    # the wall of the far end with the hall of the imperial cult on the axis
    ruin(-37.0, -5.2, -70.2, -69.3, YG - 1.0, 3.4)
    ruin(5.2, 37.0, -70.2, -69.3, YG - 1.0, 3.4)
    for q in ((-5.2, -4.4, -76.5, -69.3), (4.4, 5.2, -76.5, -69.3), (-5.2, 5.2, -77.3, -76.5)):
        ruin(*q, YG - 2.0, 4.6)
    A.deck(W_, ccw([(-4.4, -76.5), (4.4, -76.5), (4.4, -70.0), (-4.4, -70.0)]), YG + 0.15, WHITE * 0.95)
    A.bx(W_, -3.4, 3.4, YG, YG + 0.9, -76.4, -75.2, WHITE * 0.93, "xXzZY")
    for x in (-2.2, 0.0, 2.2):
        A.person(W_, x, YG + 0.9, -75.8, 1.9, STAT, 0, "stand", 0)
    LEAF = arr((0.34, 0.42, 0.24))
    for i, (x, z, h, r) in enumerate(((-9.0, -53.4, 5.5, 1.9), (-14.2, -53.2, 4.0, 1.2), (-16.0, -34.0, 6.0, 3.6), (-9.0, -34.5, 5.0, 2.6), (6.5, -35.0, 5.5, 3.0),
                                      (13.0, -45.0, 6.5, 3.4), (12.0, -36.0, 6.0, 3.2), (9.0, -53.4, 4.5, 1.8), (14.4, -53.4, 5.0, 1.8), (20.2, -33.8, 4.5, 2.0),
                                      (-26.4, -47.4, 6.0, 2.6), (-20.2, -47.0, 4.5, 1.7), (-26.5, -33.5, 5.0, 1.8))):
        A.leafy(x, z, YG, h, r, LEAF * rng.uniform(0.92, 1.1), 300 + i, 12)


def rails():
    for r, y in ((R_M0 - 2.0, Y_I1),):
        o = None
        for t in np.linspace(0.16, math.pi - 0.16, 48):
            q = p(r, t, y)
            A.bx("hierro", q[0] - 0.025, q[0] + 0.025, y, y + 1.0, q[2] - 0.025, q[2] + 0.025, IRON, "xXzZY")
            if o:
                A.limb("hierro", (o[0], y + 1.0, o[2]), (q[0], y + 1.0, q[2]), 0.025, 0.025, IRON, 4)
            o = q


def main():
    cavea()
    summa()
    parodoi()
    orchestra()
    frons()
    rear()
    rails()
    A.save(QID, vary=0.09, freq=0.25)


if __name__ == "__main__":
    main()
