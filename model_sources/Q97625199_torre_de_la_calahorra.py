"""
Torre de la Calahorra (Q97625199), Córdoba — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the fortress-gate at the south end of the Roman bridge: an Islamic gate turned by Enrique II (1369) into a
castle of three towers joined by two half-cylinders, with a moat and a low outer wall. A museum. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap ways 94126687 (the fortress with its outer wall, 36.3 x 28.3 m) and 586961826 (the towers).
- PNOA orthophoto (IGN, CC BY 4.0): the merlons, the terrace with its stair head and small dome, the moat and its
  retaining wall towards the street.
- Photographs on Wikimedia Commons: wall head 17.9 m over the bridge, string course at 13.2 m on the towers only, the
  cylinders a little lower, square windows one over the other, capped merlons, the battered foot of the outer wall
  with its gun-ports, the old horseshoe gate walled up on the bridge side.
- IGN MDT05: the bridge end and the streets at 96.0 m (y = 0), the river bank at 88–90 m.

Axes (docs/MODEL_SPEC.md): +Y up, y = 0 the end of the bridge (96.0 m); the bridge side faces +Z (315.4°), +X to the
south-west (the river bank downstream).

    python model_sources/Q97625199_torre_de_la_calahorra.py   -> models/Q97625199/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import damkit  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q97625199"
arr = np.array
STONE = arr((0.92, 0.855, 0.735))
NEW = arr((0.95, 0.90, 0.80))
OLD = arr((0.85, 0.77, 0.645))
DARK = arr((0.13, 0.12, 0.11))
YARD = arr((0.83, 0.755, 0.62))
PAVE = arr((0.72, 0.69, 0.65))
S_ = "stone"
FOUND = -8.5
HEAD, CYL_HEAD, COURSE, WH = 17.9, 17.2, 13.2, 1.3

TOWER = [(14.2, 10.0), (13.4, 2.2), (10.5, 2.3), (10.4, 1.4), (10.3, 0.5), (9.9, -0.2), (9.3, -1.0), (8.5, -1.5),
         (7.8, -1.9), (7.0, -2.0), (6.0, -2.0), (5.1, -1.7), (4.8, -5.0), (-3.4, -4.0), (-3.1, -1.4), (-4.3, -1.5),
         (-5.5, -1.3), (-6.4, -0.9), (-7.3, -0.1), (-7.9, 0.7), (-8.4, 1.8), (-8.6, 2.8), (-8.6, 3.7), (-13.0, 4.0),
         (-12.7, 7.0), (-12.4, 14.4), (-4.2, 13.6), (-0.7, 13.2), (2.9, 12.6)]
# the same without the two half-cylinders (their chords instead), for the upper part of the towers
TOWER_SQ = [(14.2, 10.0), (13.4, 2.2), (10.5, 2.3), (5.1, -1.7), (4.8, -5.0), (-3.4, -4.0), (-3.1, -1.4),
            (-8.6, 3.7), (-13.0, 4.0), (-12.7, 7.0), (-12.4, 14.4), (-4.2, 13.6), (-0.7, 13.2), (2.9, 12.6)]
CYL = [((7.8, 0.4), 2.7), ((-5.9, 1.2), 2.75)]
OUTLINE = [(16.6, 9.6), (14.2, 10.0), (2.9, 12.6), (-0.7, 13.2), (-4.2, 13.6), (-12.4, 14.4), (-12.7, 7.0), (-19.3, 2.4),
           (-12.6, -7.4), (-13.2, -8.1), (-13.6, -8.9), (-13.7, -9.7), (-13.7, -10.5), (-13.4, -11.5), (-12.8, -12.4),
           (-12.2, -13.0), (-11.4, -13.3), (-10.3, -13.6), (-9.3, -13.7), (-8.4, -13.3), (-7.4, -12.7), (-6.9, -12.0),
           (-6.4, -11.0), (3.1, -11.7), (3.2, -14.3), (3.8, -15.4), (4.7, -16.2), (6.2, -16.8), (7.6, -16.8), (8.8, -16.4),
           (9.7, -15.7), (10.4, -14.7), (10.8, -13.6), (10.9, -12.4), (10.5, -11.2), (9.9, -10.2), (16.3, -4.5)]
FULL = [TOWER_SQ[i] for i in range(len(TOWER_SQ))]
OUTER = OUTLINE[6:] + OUTLINE[:2]                       # the outer wall with its two round turrets, end to end
MOAT = [(-19.6, 3.4), (-22.8, 1.2), (-23.2, -4.5), (-21.2, -12.0), (-16.4, -19.2), (-9.8, -23.9), (8.0, -25.4), (27.5, -27.2)]
damkit.lower(QID, lambda x, z: (x > 8) & (x < 27) & (z > -23) & (z < 9), 90.6)      # the open ground at the end of the moat
TH = terrain_height(QID)


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0]) - 0.5


def windows(L, a, b):
    """The square windows of a wall by its length and place."""
    m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    if m[1] > 10.5:
        return []
    if L > 7:
        return [(u, y) for u, y in ((0.0, 14.6), (0.3, 7.6), (-0.2, 1.7))] if m[0] > 12 else [(-1.6, 6.2), (1.7, 11.0), (0.6, 15.0)]
    return [(0.0, 5.2), (-0.3, 10.6)] if L > 4 else []


def merlons(P, y, r, inset=0.35, w=0.95, gap=0.85, h=1.15, t=0.6, c=NEW, close=False):
    """Capped merlons walked along a line of points, inside it (the inside is towards the origin)."""
    P = [arr(p, float) for p in P] + ([arr(P[0], float)] if close else [])
    S = [0.0]
    for p, q in zip(P, P[1:]):
        S.append(S[-1] + float(np.hypot(*(q - p))))
    n = max(1, round(S[-1] / (w + gap)))
    for k in range(n):
        s = (k + 0.5) * S[-1] / n
        i = min(len(P) - 2, int(np.searchsorted(S, s) - 1))
        p, q = P[i], P[i + 1]
        d = (q - p) / np.hypot(*(q - p))
        m = arr((d[1], -d[0]))
        if np.dot(m, p) < 0:
            m = -m
        x, z = p + d * (s - S[i]) - m * inset
        k_ = c * r.uniform(0.95, 1.03)
        with A.at(math.degrees(math.atan2(m[0], m[1])), x, z):
            A.bx(S_, -w / 2, w / 2, y, y + h, -t / 2, t / 2, k_, "xXzZ")
            e = 0.05
            R = [(-w / 2 - e, y + h, -t / 2 - e), (w / 2 + e, y + h, -t / 2 - e), (w / 2 + e, y + h, t / 2 + e), (-w / 2 - e, y + h, t / 2 + e)]
            for u, v, nn in ((0, 1, (0, 0.6, -1)), (1, 2, (1, 0.6, 0)), (2, 3, (0, 0.6, 1)), (3, 0, (-1, 0.6, 0))):
                A.add(S_, [R[u], R[v], (0, y + h + 0.62, 0)], k_ * 1.03, nn)


def tower():
    r = np.random.default_rng(1369)
    for i, (a, b, L) in enumerate(A.sides(FULL)):                                      # the three towers
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        hidden = any(math.dist(m, c) < 1.9 for c, _ in CYL)
        if hidden:                                                                     # mostly behind a cylinder
            with A.side(a, b):
                A.rect(S_, -L / 2, L / 2, FOUND, HEAD + 0.02, STONE * 0.97)
            continue
        with A.side(a, b):
            ops = [A.op(u, 0.85, y, y + 0.95, 0) for u, y in windows(L, a, b)]
            hi = [o for o in ops if o[2] > COURSE + 0.4]
            A.wall(S_, -L / 2, L / 2, FOUND, COURSE, STONE * r.uniform(0.99, 1.01), 0, [o for o in ops if o not in hi])
            A.wall(S_, -L / 2, L / 2, COURSE, HEAD + 0.02, STONE * 1.01, 0, hi)
            for o in ops:
                A.recess(S_, o, 0.55, STONE * 0.85, DARK, 0, pane=True)
                A.band(S_, o, 0.16, NEW, 0.04)
            for y0, y1, d in ((COURSE, COURSE + 0.2, 0.13), (COURSE + 0.62, COURSE + 0.78, 0.1)):
                A.bx(S_, -L / 2 - 0.05, L / 2 + 0.05, y0, y1, -0.1, d, NEW, "xXyYZ")
        with A.side(b, a):                                                             # the inside of the parapet
            A.rect(S_, -L / 2, L / 2, HEAD - 0.9, HEAD + 0.02, STONE * 0.95, 0.6)
        n = arr((-(b[1] - a[1]), b[0] - a[0])) / L * 0.6
        A.add(S_, [(a[0], HEAD + 0.02, a[1]), (b[0], HEAD + 0.02, b[1]), (b[0] - n[0], HEAD + 0.02, b[1] - n[1]), (a[0] - n[0], HEAD + 0.02, a[1] - n[1])], NEW, (0, 1, 0))
        merlons([a, b], HEAD, r)
    for (cx, cz), R in CYL:                                                            # the two half-cylinders
        n = 20
        q = [(cx + R * math.cos(t), cz + R * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n + 1)]
        for k, (a, b) in enumerate(zip(q, q[1:])):
            for y0, y1, c in ((FOUND, 4, 0.98), (4, 11, 1.0), (11, CYL_HEAD, 1.02)):
                A.add(S_, [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])], STONE * c, ((a[0] + b[0]) / 2 - cx, 0, (a[1] + b[1]) / 2 - cz))
        A.prism(S_, R + 0.1, R + 0.1, CYL_HEAD - 0.25, CYL_HEAD, NEW, 20, cx, cz, "tb")
        out = math.atan2(cz - 4, cx)                                                   # windows on its outer side
        for da, y in ((0.12, 14.0), (-0.1, 7.6), (0.1, 2.6)):
            t = out + da
            with A.at(math.degrees(math.atan2(math.cos(t), math.sin(t))), cx + R * math.cos(t), cz + R * math.sin(t)):
                A.bx(S_, -0.55, 0.55, y - 0.15, y + 1.05, -0.4, 0.05, NEW, "xXyYZ")
                A.rect("madera", -0.38, 0.38, y, y + 0.88, DARK, 0.09)
        t0 = math.atan2(cz - 4, cx)
        arc = [(cx + R * math.cos(t), cz + R * math.sin(t)) for t in np.linspace(t0 - 1.45, t0 + 1.45, 14)]
        merlons(arc, CYL_HEAD, r, gap=0.7)
    A.deck("losas", FULL if A.ring_area(FULL) > 0 else FULL[::-1], HEAD - 0.9, PAVE)
    A.bx(S_, -7.0, -3.9, HEAD - 0.9, HEAD + 1.1, 2.6, 4.7, NEW, "xXzZ")                # stair head, dome, flags
    A.hip("teja", [(-7.2, 2.4), (-3.7, 2.4), (-3.7, 4.9), (-7.2, 4.9)], HEAD + 1.1, 0.7, (0.74, 0.58, 0.47))
    A.lat(S_, [(1.3, 0), (1.3, 0.5), (1.1, 1.1), (0.6, 1.55), (0.0, 1.7)], NEW, 12, 3.2, 3.4, HEAD - 0.9)
    for x, c in ((-1.0, ((0.1, 0.42, 0.2), (0.93, 0.93, 0.9), (0.1, 0.42, 0.2))), (0.9, ((0.7, 0.1, 0.1), (0.9, 0.7, 0.1), (0.7, 0.1, 0.1)))):
        A.prism("hierro", 0.06, 0.04, HEAD - 0.9, HEAD + 7.0, (0.8, 0.8, 0.8), 6, x, 11.6)
        for k, col in enumerate(c):
            y = HEAD + 6.7 - k * 0.42
            for s in (1, -1):
                A.add("tela", [(x + 0.05, y - 0.42, 11.6 + s * 0.01), (x + 1.7, y - 0.62, 11.6 + s * 0.01), (x + 1.7, y - 0.2, 11.6 + s * 0.01), (x + 0.05, y, 11.6 + s * 0.01)], col, (0, 0, s))
    # the bridge side: the old horseshoe gate walled up, its frame, door, shield and windows
    a, b = (-4.2, 13.6), (2.9, 12.6)
    with A.side(a, b):
        A.bx(S_, -2.75, 2.75, 0, 8.2, -0.1, 0.1, NEW, "xXyYZ")
        R, yc = 2.24, 4.86
        pm = math.pi - math.asin(2.0 / R)
        h = [(-2.0, 0.0)] + [(R * math.sin(t), yc + R * math.cos(t)) for t in np.linspace(-pm, pm, 17)] + [(2.0, 0.0)]
        A.flat("mamposter", h, OLD * 0.94, 0.14)
        o = [(u * 1.0 + 0.62 * math.sin(t), v + 0.62 * math.cos(t)) for (u, v), t in zip(h[1:-1], np.linspace(-pm, pm, 17))]
        for k in range(16):
            A.add("dovela", [(*h[k + 1], 0.2), (*h[k + 2], 0.2), (*o[k + 1], 0.2), (*o[k], 0.2)], (NEW if k % 2 else OLD) * r.uniform(0.96, 1.03), (0, 0, 1))
        A.bx(S_, -0.85, 0.85, 0, 2.95, 0.1, 0.24, NEW, "xXYZ")
        A.rect("madera", -0.62, 0.62, 0.02, 2.65, (0.30, 0.22, 0.15), 0.27)
        A.bx("marmol", -0.75, 0.75, 10.0, 11.7, 0, 0.14, NEW, "xXyYZ")
        for u in (-0.9, 0.9):
            A.bx(S_, u - 0.62, u + 0.62, 14.3, 16.1, 0, 0.09, NEW, "xXyYZ")
            A.flat("madera", [(u - 0.4, 14.45)] + [(u + 0.4, 14.45), (u + 0.4, 15.4), (u + 0.2, 15.75), (u - 0.2, 15.75), (u - 0.4, 15.4)], DARK, 0.12)
    for a, b, us in (((-12.4, 14.4), (-4.2, 13.6), (-0.8,)), ((2.9, 12.6), (14.2, 10.0), (0.6, 3.6))):
        with A.side(a, b):
            for u in us:
                for y in (4.6, 9.8, 14.6):
                    A.bx(S_, u - 0.5, u + 0.5, y - 0.12, y + 1.0, 0, 0.06, NEW, "xXyYZ")
                    A.rect("madera", u - 0.36, u + 0.36, y, y + 0.86, DARK, 0.09)


def shift(P, d):
    """An open line moved outwards by d (away from the origin), with mitred corners."""
    P = [arr(p, float) for p in P]
    N = []
    for p, q in zip(P, P[1:]):
        e = (q - p) / np.hypot(*(q - p))
        m = arr((e[1], -e[0]))
        N.append(m if np.dot(m, (p + q) / 2 - arr((0, 1.0))) > 0 else -m)
    out = []
    for i, p in enumerate(P):
        a, b = N[max(0, i - 1)], N[min(len(N) - 1, i)]
        m = (a + b) / max(0.6, 1 + float(np.dot(a, b)))
        out.append(tuple(p + m * d))
    return out, N


def outer_wall():
    r = np.random.default_rng(1514)
    prof = [(1.25, FOUND), (0.75, -5.4), (0.14, -2.5), (0.14, -2.2), (0.0, -2.2), (0.0, WH)]
    L = [shift(OUTER, d)[0] for d, _ in prof]
    N = shift(OUTER, 0)[1]
    for i in range(len(OUTER) - 1):
        for k, ((d0, y0), (d1, y1)) in enumerate(zip(prof, prof[1:])):
            c = (OLD if k < 2 else NEW if k in (2, 3) else STONE) * r.uniform(0.97, 1.02)
            A.add("mamposter" if k < 2 else S_, [(L[k][i][0], y0, L[k][i][1]), (L[k][i + 1][0], y0, L[k][i + 1][1]), (L[k + 1][i + 1][0], y1, L[k + 1][i + 1][1]), (L[k + 1][i][0], y1, L[k + 1][i][1])],
                  c, (N[i][0], 1.0 if k == 3 else 0.2, N[i][1]))
    I = shift(OUTER, -0.75)[0]
    for i in range(len(OUTER) - 1):
        a, b, p, q = OUTER[i], OUTER[i + 1], I[i], I[i + 1]
        A.add(S_, [(p[0], -0.6, p[1]), (q[0], -0.6, q[1]), (q[0], WH, q[1]), (p[0], WH, p[1])], STONE * 0.95, (-N[i][0], 0, -N[i][1]))
        A.add(S_, [(a[0], WH, a[1]), (b[0], WH, b[1]), (q[0], WH, q[1]), (p[0], WH, p[1])], NEW, (0, 1, 0))
        Ls = math.dist(a, b)
        if Ls > 5 or i % 5 == 2:                                                       # gun-ports
            with A.at(math.degrees(math.atan2(N[i][0], N[i][1])), (a[0] + b[0]) / 2, (a[1] + b[1]) / 2):
                for u in ((-Ls * 0.27, Ls * 0.27) if Ls > 8 else (0.0,)):
                    A.bx(S_, u - 0.45, u + 0.45, -1.4, -0.55, -0.2, 0.05, NEW, "xXyYZ")
                    A.rect("madera", u - 0.27, u + 0.27, -1.25, -0.72, DARK, 0.08)
    merlons(OUTER, WH, r, inset=0.37, w=0.95, gap=0.8, h=0.85, t=0.62)
    A.deck("suelo", OUTLINE if A.ring_area(OUTLINE) > 0 else OUTLINE[::-1], 0.0, YARD)


def moat():
    """The dry moat towards the street: its floor, the retaining wall and the railing."""
    r = np.random.default_rng(7)
    y = -5.3
    inner = shift(OUTER, 0.7)[0]
    P = MOAT + [(27.0, -21.6), (13.5, -20.4), (11.6, -16.5)] + [p for p in inner[1:] if p[1] < -9.8 or p[0] < -11][::-1]
    A.deck("suelo", P if A.ring_area(P) > 0 else P[::-1], y, YARD * 1.02)
    G, N = shift(MOAT, 0.45)
    for i, (a, b) in enumerate(zip(MOAT, MOAT[1:])):
        n = max(1, round(math.dist(a, b) / 3))
        for k in range(n):
            u = [arr(a) + (arr(b) - arr(a)) * t / n for t in (k, k + 1)]
            v = [arr(G[i]) + (arr(G[i + 1]) - arr(G[i])) * t / n for t in (k, k + 1)]
            h = [max(gy(*p), -1.0) + 0.3 for p in v]
            h = [min(0.6, q) for q in h]
            c = NEW * r.uniform(0.93, 1.0)
            A.add(S_, [(u[0][0], y - 0.5, u[0][1]), (u[1][0], y - 0.5, u[1][1]), (u[1][0], h[1], u[1][1]), (u[0][0], h[0], u[0][1])], c, (-N[i][0], 0, -N[i][1]))
            A.add(S_, [(v[0][0], y, v[0][1]), (v[1][0], y, v[1][1]), (v[1][0], h[1], v[1][1]), (v[0][0], h[0], v[0][1])], c, (N[i][0], 0, N[i][1]))
            A.add(S_, [(u[0][0], h[0], u[0][1]), (u[1][0], h[1], u[1][1]), (v[1][0], h[1], v[1][1]), (v[0][0], h[0], v[0][1])], NEW, (0, 1, 0))
            m = [(p + q) / 2 for p, q in zip(u, v)]
            for f in (0.45, 1.0):
                A.limb("hierro", (m[0][0], h[0] + f, m[0][1]), (m[1][0], h[1] + f, m[1][1]), 0.03, 0.03, (0.45, 0.46, 0.47), 4)
            for t in np.linspace(0, 1, 5)[:-1]:
                p = m[0] + (m[1] - m[0]) * t
                q = h[0] + (h[1] - h[0]) * t
                A.limb("hierro", (p[0], q, p[1]), (p[0], q + 1.0, p[1]), 0.02, 0.02, (0.45, 0.46, 0.47), 3)


def main():
    tower()
    outer_wall()
    moat()
    A.save(QID, vary=0.09, freq=0.15)


if __name__ == "__main__":
    main()
