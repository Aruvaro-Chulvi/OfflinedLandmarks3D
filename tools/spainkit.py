"""
spainkit: walls, towers, houses, naves and domes in one call each, on top of archkit, for castles, churches and palaces.

    import spainkit as K
    K.site("Q…")                                   # the real ground of the model (terrain.json): K.gy(x, z)
    K.curtain([(x, z), …], top=6, th=2.2, c=STONE)  # a battlemented wall that goes down to its own ground
    K.round_tower(x, z, r, y1, c=STONE)
    K.block(ring, y1, rows=[K.row(1.2, 1.1, 2.0, 3.2)], roof=3.5)

Plans are (x, z) in model metres. Open walls are listed from left to right as seen from outside. Every wall reaches
1.2 m under the lowest ground beside it, so nothing floats.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archkit as A  # noqa: E402
import townkit as W  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

arr = np.array
GLASS, DARK = arr((0.17, 0.19, 0.21)), arr((0.13, 0.12, 0.11))
TILE, SLATE, LEAD = arr((0.66, 0.45, 0.34)), arr((0.35, 0.375, 0.41)), arr((0.52, 0.55, 0.57))
WOOD, IRON, PAVE = arr((0.34, 0.24, 0.17)), arr((0.15, 0.15, 0.16)), arr((0.76, 0.71, 0.63))
rng = np.random.default_rng(11)
TH = [lambda x, z: np.zeros_like(np.asarray(x, float))]


def site(q):
    TH[0] = terrain_height(q)


def gy(x, z):
    return float(np.asarray(TH[0](x, z)).ravel()[0])


def low(a, b, t=0.0, down=1.2, n=5):
    """The foot of a wall from a to b (t = thickness inwards)."""
    a, b = arr(a, float), arr(b, float)
    L = max(np.hypot(*(b - a)), 1e-6)
    o = arr((-(b - a)[1], (b - a)[0])) / L                       # inwards or outwards: both are looked at
    return min(gy(*(a + (b - a) * f + o * d)) for f in np.linspace(0, 1, n) for d in (-1.0, 0.0, 1.0)) - down


def high(a, b, n=5):
    a, b = arr(a, float), arr(b, float)
    return max(gy(*(a + (b - a) * f)) for f in np.linspace(0, 1, n))


# ── Military ─────────────────────────────────────────────────────────────────
def slit(u, y, w=0.0, h=1.3, t=0.22):
    A.rect("stone", u - t / 2, u + t / 2, y, y + h, DARK, w + 0.03)


def door(u, w, h, c, out=0.0, mat="madera", col=WOOD, y=0.0, frame=0.45, fm="arenisca", kind="round"):
    """A closed doorway laid on a wall: a band of dressed stone and the leaves, a little in front of the face."""
    o = A.op(u, w, y, y + h, {"round": w / 2, "sq": 0, "pt": 0.8 * w}[kind])
    A.band(fm, o, frame, c, out + 0.07)
    A.flat(mat, A.shape(o), col, out + 0.05)


def curtain(P, top=None, h=None, th=2.0, c=(0.8, 0.72, 0.58), mat="sillares", closed=False, merl=(1.0, 1.1, 0.8), walk=1.1,
            step=9.0, slits=0.0, worn=0.0, inner=True, ends=True, yin=None, inn=None):
    """A wall with its walk. top = height of the parapet (one value or one per point) or h = height over its own ground
    (inn: over the ground that many metres behind it, for the scarp of a rampart)."""
    P = [tuple(map(float, p)) for p in P]
    if closed and A.ring_area([p[:2] for p in P]) > 0:
        P = P[::-1]
    n = len(P)
    last = None
    for i in range(n if closed else n - 1):
        a, b = arr(P[i][:2]), arr(P[(i + 1) % n][:2])
        L = math.dist(a, b)
        if L < 0.3:
            continue
        k = 1 if h is None and np.isscalar(top) else max(1, round(L / step))
        for j in range(k):
            p, q = a + (b - a) * j / k, a + (b - a) * (j + 1) / k
            if h is not None:
                y = high(p, q) + h
                if inn is not None:
                    o = arr((-(q - p)[1], (q - p)[0])) / max(np.hypot(*(q - p)), 1e-6)
                    y = max(high(p - o * d, q - o * d) for d in ((inn * 0.5, inn) if inn > 0 else (inn * 0.5, inn))) + h
            elif np.isscalar(top):
                y = top
            else:
                y = top[i] + (top[(i + 1) % n] - top[i]) * (j + 0.5) / k
            if worn:
                y += rng.uniform(-worn, worn)
            l, g = L / k, low(p, q, th)
            col = arr(c) * rng.uniform(0.97, 1.03)
            f = y - walk if walk else y
            with A.side(p, q):
                A.rect(mat, -l / 2, l / 2, g, y, col)
                if walk:
                    A.up(mat, [(-l / 2, y, 0), (l / 2, y, 0), (l / 2, y, -0.55), (-l / 2, y, -0.55)], col)
                    A.add(mat, [(-l / 2, f, -0.55), (l / 2, f, -0.55), (l / 2, y, -0.55), (-l / 2, y, -0.55)], col, (0, 0, -1))
                A.up("empedrado" if walk else mat, [(-l / 2, f, -0.55 if walk else 0), (l / 2, f, -0.55 if walk else 0), (l / 2, f, -th), (-l / 2, f, -th)], PAVE if walk else col)
                if inner:
                    A.add(mat, [(-l / 2, yin if yin is not None else g, -th), (l / 2, yin if yin is not None else g, -th), (l / 2, f, -th), (-l / 2, f, -th)], col, (0, 0, -1))
                for u, s, yy in ((-l / 2, -1, last),) if last is not None and abs(last - y) > 0.05 else ():
                    A.add(mat, [(u, min(y, yy) - walk, 0), (u, min(y, yy) - walk, -th), (u, max(y, yy), -th), (u, max(y, yy), 0)], col, (s if y > yy else -s, 0, 0))
                if ends and not closed:
                    for u, s, e in ((-l / 2, -1, i == 0 and j == 0), (l / 2, 1, i == n - 2 and j == k - 1)):
                        if e:
                            A.add(mat, [(u, g, 0), (u, g, -th), (u, f, -th), (u, f, 0)], col, (s, 0, 0))
                            if walk:
                                A.add(mat, [(u, f, 0), (u, f, -0.55), (u, y, -0.55), (u, y, 0)], col, (s, 0, 0))
                if merl and l > 1.5:
                    A.merlons(mat, -l / 2 + 0.1, l / 2 - 0.1, y, merl[0], merl[1], merl[2], 0.55, col)
                if slits and l > slits:
                    m = int(l / slits)
                    for r in range(m):
                        slit(-l / 2 + l * (r + 0.5) / m, max(high(p, q) + 1.5, y - 3.6))
            last = y


def round_tower(x, z, r, y1, c=(0.8, 0.72, 0.58), mat="sillares", merl=(1.0, 1.0, 0.7), para=1.0, seg=18, y0=None, machi=0.0, roof=None,
                slits=3, taper=0.0, rcol=SLATE, rmat="slate", over=0.35, bands=()):
    """A round tower: shaft, corbelled parapet (machi = how far it stands out), merlons, or a conical roof of height roof."""
    g = min(gy(x + r * math.cos(t), z + r * math.sin(t)) for t in np.linspace(0, 6.28, 9)) - 1.2 if y0 is None else y0
    c = arr(c) * rng.uniform(0.97, 1.03)
    A.prism(mat, r + taper, r, g, y1 if not machi else y1 - 1.2, c, seg, x, z, caps="")
    R = r
    if machi:
        A.prism(mat, r, r + machi, y1 - 1.2, y1 - 0.3, c * 0.9, seg, x, z, caps="")
        R = r + machi
        A.prism(mat, R, R, y1 - 0.3, y1, c, seg, x, z, caps="")
    for b in bands:
        A.prism("arenisca", r + 0.12, r + 0.12, b, b + 0.3, c * 1.06, seg, x, z, caps="tb")
    if roof:
        A.lat(rmat, [(R + over, y1 - 0.12), (R + over, y1), ((R + over) * 0.5, y1 + roof * 0.48), (0.0, y1 + roof)], rcol, seg, x, z)
        A.prism(rmat, R + over, R * 0.9, y1 - 0.14, y1 - 0.12, arr(rcol) * 0.6, seg, x, z, caps="b")
    else:
        A.prism(mat, R, R, y1, y1 + para, c, seg, x, z, caps="")
        A.deck("empedrado", [(x + (R - 0.5) * math.cos(t), z + (R - 0.5) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, seg + 1)[:-1]], y1, PAVE)
        k = 1 / math.cos(math.pi / seg)
        t = [2 * math.pi * (i + 0.5) / seg for i in range(seg)]
        I, O = ([(x + q * k * math.sin(s), z + q * k * math.cos(s)) for s in t] for q in (R - 0.5, R))
        A.loop(mat, I, y1, I, y1 + para, c * 0.95, "in")
        A.loop(mat, I, y1 + para, O, y1 + para, c, "up")
        if merl:
            w = 2 * R * math.tan(math.pi / seg)
            m = max(3, round(2 * math.pi * R / (merl[1] + merl[2])))
            for i in range(m):
                with A.at(360 * i / m, x, z):
                    A.bx(mat, -merl[1] / 2, merl[1] / 2, y1 + para - 0.02, y1 + para + merl[0], R - 0.52, R * math.cos(math.pi / seg) + 0.02 + 0 * w, c)
    for i in range(slits):
        an = 360 * (i + 0.3) / slits
        with A.at(an, x, z):
            for y in np.arange(max(g + 3.5, y1 - 9), y1 - 2.4, 4.5):
                slit(0, y, r * 1.0 + 0.01)
    return g


def machicolation(ring, y, d, c, mat, step=1.1, h=1.3):
    """Corbels under a parapet that stands out d from the plan ring."""
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            n = max(2, round(L / step))
            for i in range(n):
                u = -L / 2 + L * (i + 0.5) / n
                A.add(mat, [(u - 0.22, y - h, 0), (u + 0.22, y - h, 0), (u + 0.22, y, d), (u - 0.22, y, d)], arr(c) * 0.95, (0, -1, 1))
                for s in (-1, 1):
                    A.add(mat, [(u + s * 0.22, y - h, 0), (u + s * 0.22, y, d), (u + s * 0.22, y, 0)], arr(c) * 0.9, (s, 0, 0))
    O = A.grow(ring, d)
    I = A.grow(ring, 0.0)
    A.loop(mat, I, y, O, y, arr(c) * 0.75, "down")
    return [tuple(p) for p in O]


def tower(ring, y1, c=(0.8, 0.72, 0.58), mat="sillares", merl=(1.0, 1.0, 0.7), para=1.0, y0=None, machi=0.0, slits=0.0, roof=None,
          rcol=TILE, rmat="teja", wins=(), bands=(), over=0.4, quoin=None):
    """A tower on any plan. wins: (side, u, y, w, h, kind) with kind sq | round | pt; side counts as in archkit.sides(ring)."""
    R0 = [tuple(map(float, p[:2])) for p in ring]
    c = arr(c) * rng.uniform(0.97, 1.03)
    top = y1 if roof is not None else y1 + (0 if machi else para)
    for i, (a, b, L) in enumerate(A.sides(R0)):
        g = low(a, b) if y0 is None else y0
        al = [A.op(u, w, y, y + h, {"sq": 0, "round": w / 2, "pt": 0.8 * w}[k]) for s, u, y, w, h, k in wins if s == i]
        with A.side(a, b):
            A.wall(mat, -L / 2, L / 2, g, top, c, 0, al)
            for o in al:
                A.recess("arenisca", o, 0.5, c * 1.03, DARK, 0, pmat="stone")
            for y in bands:
                A.bx("arenisca", -L / 2 - 0.12, L / 2 + 0.12, y, y + 0.3, 0, 0.12, c * 1.06, "xXZYy")
            if quoin is not None:
                for s in (-1, 1):
                    u = s * (L / 2 - 0.4)
                    A.rect("arenisca", u - 0.4, u + 0.4, g, top, quoin, 0.03)
            if slits:
                for y in np.arange(high(a, b) + 3, y1 - 2, slits):
                    slit(0, y)
    if roof is not None:
        hip_roof(R0, y1, roof, rcol, rmat, over)
        return
    O = R0
    if machi:
        O = machicolation(R0, y1, machi, c, mat)
        for a, b, L in A.sides(O):
            with A.side(a, b):
                A.rect(mat, -L / 2, L / 2, y1, y1 + para, c)
    crown(O, y1, c, mat, merl, para)


def crown(ring, y, c, mat="sillares", merl=(1.0, 1.0, 0.7), para=1.0, th=0.55, floor=PAVE):
    """What is behind and over a parapet whose outer face already stands: inner face, top, merlons and the floor."""
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            if para:
                A.add(mat, [(-L / 2 + th, y, -th), (L / 2 - th, y, -th), (L / 2 - th, y + para, -th), (-L / 2 + th, y + para, -th)], arr(c) * 0.95, (0, 0, -1))
                A.up(mat, [(-L / 2, y + para, 0), (L / 2, y + para, 0), (L / 2 - th, y + para, -th), (-L / 2 + th, y + para, -th)], c)
            if merl and L > 1.2:
                A.merlons(mat, -L / 2, L / 2, y + para - 0.01, merl[0], merl[1], merl[2], th, c)
    if floor is not None:
        A.deck("empedrado", ring, y, floor)


def surface(q):
    """The lidar surface kept in model_sources/<q>_surface.json: a function (x, z) -> y and its grid."""
    import json
    d = json.loads((A.ROOT / "model_sources" / f"{q}_surface.json").read_text())
    H = arr(d["h"], float).reshape(d["nz"], d["nx"]) / 10

    def f(x, z):
        i, j = (x - d["x0"]) / d["s"], (z - d["z0"]) / d["s"]
        a, b = int(np.clip(i, 0, d["nx"] - 2)), int(np.clip(j, 0, d["nz"] - 2))
        u, v = np.clip(i - a, 0, 1), np.clip(j - b, 0, 1)
        return float((H[b, a] * (1 - u) + H[b, a + 1] * u) * (1 - v) + (H[b + 1, a] * (1 - u) + H[b + 1, a + 1] * u) * v)
    f.d, f.H = d, H
    return f


def inside(P, x, z):
    c = False
    for (x0, z0), (x1, z1) in zip(P, list(P[1:]) + [P[0]]):
        if (z0 > z) != (z1 > z) and x < (x1 - x0) * (z - z0) / (z1 - z0) + x0:
            c = not c
    return c


def rock(f, poly, cell=3.0, c=(0.62, 0.58, 0.50), mat="roca", over=0.8, cap=None, holes=(), jit=0.25, sink=1.5, sea=None):
    """Bare rock inside poly from the lidar surface f, where it stands more than over above the ground; cap = highest y;
    sea = level under which there is none; c may be a function (up, (x, y, z)) -> colour, up = how level the face is."""
    xs, zs = [p[0] for p in poly], [p[1] for p in poly]
    nx, nz = int((max(xs) - min(xs)) / cell) + 3, int((max(zs) - min(zs)) / cell) + 3
    x0, z0 = min(xs) - cell, min(zs) - cell
    r = np.random.default_rng(3)
    N = {}
    for j in range(nz):
        for i in range(nx):
            x, z = x0 + i * cell, z0 + j * cell
            g = gy(x, z)
            ins = inside(poly, x, z) and not any(inside(h, x, z) for h in holes)
            y = f(x, z) if ins else g - sink
            if cap is not None:
                y = min(y, cap(x, z) if callable(cap) else cap)
            up = ins and y > (g + over if sea is None else sea)
            d = r.uniform(-jit, jit, 3) * cell if up else (0, 0, 0)
            N[i, j] = (x + d[0], y if up else g - sink, z + d[1], up)
    n = 0
    for j in range(nz - 1):
        for i in range(nx - 1):
            q = [N[i, j], N[i, j + 1], N[i + 1, j + 1], N[i + 1, j]]
            for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                if any(v[3] for v in t):
                    P = [v[:3] for v in t]
                    e1, e2 = arr(P[1]) - P[0], arr(P[2]) - P[0]
                    m = np.cross(e1, e2)
                    m = m if m[1] >= 0 else -m
                    u = m[1] / max(np.linalg.norm(m), 1e-9)
                    k = 0.84 + 0.26 * u
                    A.add(mat, P, arr(c(u, P[0]) if callable(c) else c) * k * r.uniform(0.93, 1.07), m)
                    n += 1
    return n


# ── Houses, palaces, churches ────────────────────────────────────────────────
def hip_roof(ring, y, h, c=TILE, mat="teja", over=0.4, holes=(), soffit=True, slope=None):
    """Hipped roof on any plan (h = its height; slope = metres of rise per metre instead)."""
    O = [tuple(p) for p in (A.grow(ring, over) if over else ring)]
    H = [[tuple(p) for p in A.grow(q, -over)] if over else q for q in holes]
    F = W.hipped(O, H)
    d = max(float(np.dot(arr(p), n) - o) for Q, n, o in F for p in Q)
    k = h / d if slope is None else slope
    for Q, n, o in F:
        V = [(p[0], y + k * max(0.0, float(np.dot(arr(p), n) - o)), p[1]) for p in Q]
        if len(V) >= 3:
            A.add(mat, V, arr(c) * rng.uniform(0.95, 1.05), (0, 1, 0))
    if over and soffit:
        A.loop(mat, [tuple(p) for p in A.grow(ring, 0.0)], y - 0.02, [tuple(p) for p in A.grow(ring, over)], y - 0.02, arr(c) * 0.55, "down")
    return y + k * d


def gable_roof(x0, x1, z0, z1, y, h, c=TILE, mat="teja", axis="x", over=0.4, ends=None, emat="sillares", hipped=(False, False)):
    """A ridge along axis; ends = colour of the two gables."""
    if axis == "z":
        with A.at(90):
            return gable_roof(-z1, -z0, x0, x1, y, h, c, mat, "x", over, ends, emat, hipped[::-1])
    zc, hw = (z0 + z1) / 2, (z1 - z0) / 2
    dy = over * h / hw
    ia, ib = (hw * 0.9 if q else -over for q in hipped)
    for s in (-1, 1):
        A.add(mat, [(x0 - over, y - dy, zc + s * (hw + over)), (x1 + over, y - dy, zc + s * (hw + over)), (x1 - ib, y + h, zc), (x0 + ia, y + h, zc)], c, (0, 1, s))
        A.add(mat, [(x0 - over, y - dy - 0.02, zc + s * (hw + over)), (x1 + over, y - dy - 0.02, zc + s * (hw + over)), (x1 + over, y - 0.02, zc + s * hw), (x0 - over, y - 0.02, zc + s * hw)], arr(c) * 0.55, (0, -1, 0))
    for x, s, q, i in ((x0, -1, hipped[0], ia), (x1, 1, hipped[1], ib)):
        if q:
            A.add(mat, [(x + s * over, y - dy, zc - hw - over), (x + s * over, y - dy, zc + hw + over), (x - s * i, y + h, zc)], c, (s, 1, 0))
        elif ends is not None:
            A.add(emat, [(x, y - 0.05, z0), (x, y - 0.05, z1), (x, y + h - 0.02, zc)], ends, (s, 0, 0))


def row(sill, w, h, step, kind="sq", frame=0.16, glass=None, mull=True, balcony=False, skip=0.0, hood=False, depth=0.28):
    return dict(sill=sill, w=w, h=h, step=step, kind=kind, frame=frame, glass=GLASS if glass is None else glass, mull=mull, balcony=balcony, skip=skip, hood=hood, d=depth)


def facade(L, y0, y1, rows, c, mat, tc, tm="arenisca", us=None, margin=1.2, w0=0.0, no=()):
    """The wall -L/2..L/2 of the current frame with its rows of windows; us = axes for every row; no = stretches (ua, ub) without."""
    al, ex = [], []
    for r in rows:
        if us is not None:
            U = us
        else:
            n = int((L - 2 * margin + r["step"] - r["w"]) / r["step"])
            U = [(i - (n - 1) / 2) * r["step"] for i in range(n)]
        for u in U:
            if any(a < u < b for a, b in no) or abs(u) > L / 2 - r["w"] / 2 - 0.25:
                continue
            k = {"sq": 0, "round": r["w"] / 2, "pt": 0.8 * r["w"], "seg": 0.2 * r["w"]}[r["kind"]]
            o = A.op(round(u, 4), r["w"], r["sill"], r["sill"] + r["h"], k)
            al.append(o); ex.append((o, r))
    A.wall(mat, -L / 2, L / 2, y0, y1, c, w0, al)
    for o, r in ex:
        u, w, s, t, k = o
        A.recess(tm, o, r["d"], arr(tc) * 0.95, r["glass"] * rng.uniform(0.85, 1.25), w0, pmat="glass")
        if r["frame"]:
            A.band(tm, o, r["frame"], tc, w0 + 0.05, foot=True)
        if r["mull"]:
            A.bx("madera", u - 0.04, u + 0.04, s, t - k * 0.4, w0 - r["d"], w0 - r["d"] + 0.06, (0.80, 0.78, 0.74), "xXZ")
            A.rect("madera", u - w / 2, u + w / 2, s + r["h"] * 0.62, s + r["h"] * 0.62 + 0.07, (0.80, 0.78, 0.74), w0 - r["d"] + 0.05)
        if r["hood"]:
            A.bx(tm, u - w / 2 - 0.3, u + w / 2 + 0.3, t + 0.25, t + 0.45, w0, w0 + 0.3, tc, "xXZYy")
        if r["balcony"]:
            A.bx(tm, u - w / 2 - 0.35, u + w / 2 + 0.35, s - 0.18, s, w0, w0 + 0.65, tc, "xXZYy")
            A.bx("hierro", u - w / 2 - 0.33, u + w / 2 + 0.33, s + 0.92, s + 1.0, w0 + 0.58, w0 + 0.64, IRON, "zZYy")
            for i in range(7):
                x = u + (w / 2 + 0.3) * (i / 3 - 1)
                A.bx("hierro", x - 0.02, x + 0.02, s, s + 0.95, w0 + 0.59, w0 + 0.62, IRON, "xXZ")


def block(ring, y1, rows=(), c=(0.85, 0.8, 0.7), mat="plaster", tc=(0.8, 0.74, 0.63), tm="arenisca", y0=None, roof=3.0, rcol=TILE, rmat="teja",
          over=0.5, corn=0.45, plinth=1.0, quoin=True, skip=(), only=None, bands=(), us=None, holes=(), no=None, slope=None):
    """A building on any plan: windows in rows, cornice, plinth, quoins and a hipped roof (roof=None: none, 0: flat with parapet)."""
    for hole, rg in [(False, ring)] + [(True, q) for q in holes]:
        S = list(A.sides(rg))
        if hole:
            S = [(b, a, L) for a, b, L in S]
        for i, (a, b, L) in enumerate(S):
            if not hole and i in skip:
                continue
            g = low(a, b) if y0 is None else y0
            with A.side(a, b):
                facade(L, g, y1, rows if only is None or i in only or hole else (), c, mat, tc, tm, us=None if us is None or hole else us.get(i), no=() if no is None or hole else no.get(i, ()))
                if plinth and not hole:
                    gh = max(high(a, b), g + 1.2)
                    A.rect(tm, -L / 2, L / 2, g, gh + plinth, arr(tc) * 0.9, 0.06) if not rows or min(r["sill"] for r in rows) > gh + plinth else None
                if quoin and L > 4 and not hole:
                    for s in (-1, 1):
                        u = s * (L / 2 - 0.35)
                        A.rect(tm, u - 0.35, u + 0.35, g, y1, tc, 0.05)
                for y in bands:
                    A.bx(tm, -L / 2, L / 2, y, y + 0.28, 0, 0.14, tc, "ZYy")
                if corn:
                    A.cornice(tm, -L / 2 - corn * 0.5, L / 2 + corn * 0.5, y1 - corn, corn, corn * 0.8, tc)
    if roof:
        return hip_roof(ring, y1, roof, rcol, rmat, over, holes, slope=slope)
    if roof == 0:
        A.deck("losas", ring, y1, PAVE * 0.95, [list(h) for h in holes])
    return y1


def dome(x, z, y, r, h, c=LEAD, mat="lead", ribs=8, rib_c=None, seg=24, lantern=0.0, lc=(0.85, 0.8, 0.7), bulb=0.0, fin=1.5):
    """A dome of height h with ribs, a lantern of height lantern and its cross."""
    T = np.linspace(0, math.pi / 2, 7)
    top = 0.12 if lantern else 0.0
    P = [(max(r * ((1 - top) * math.cos(t) + top) * (1 + bulb * math.sin(2 * t)), 0.0), y + h * math.sin(t)) for t in T]
    A.lat(mat, P, c, seg, x, z)
    rc = arr(c) * 1.12 if rib_c is None else rib_c
    for i in range(ribs):
        t = 2 * math.pi * (i + 0.5) / ribs
        for (r0, y0), (r1, y1) in zip(P, P[1:]):
            w = 0.035 * r + 0.06
            with A.at(math.degrees(t), x, z):
                A.add(mat, [(-w, y0, r0 * 1.02 + 0.03), (w, y0, r0 * 1.02 + 0.03), (w * 0.8, y1, r1 * 1.02 + 0.03), (-w * 0.8, y1, r1 * 1.02 + 0.03)], rc, (0, 0.3, 1))
    if lantern:
        q = r * top * 1.25
        A.prism("arenisca", q, q, y + h - 0.2, y + h + lantern * 0.6, lc, 8, x, z)
        for i in range(8):
            with A.at(45 * i, x, z):
                A.rect("glass", -q * 0.2, q * 0.2, y + h + 0.1 * lantern, y + h + 0.5 * lantern, GLASS, q + 0.02)
        A.lat(mat, [(q * 1.25, y + h + lantern * 0.6), (q * 0.9, y + h + lantern * 0.8), (0.0, y + h + lantern)], c, 12, x, z)
        y, h = y + lantern, h
    if fin:
        cross(x, z, y + h, fin)


def cross(x, z, y, h, c=(0.25, 0.25, 0.25), ang=0.0):
    with A.at(ang, x, z):
        t = 0.04 * h
        A.bx("hierro", -t, t, y - 0.1, y + h, -t, t, c)
        A.bx("hierro", -0.28 * h, 0.28 * h, y + 0.6 * h, y + 0.6 * h + 2 * t, -t, t, c, "xXzZYy")


def octagon(x, z, r, turn=True, n=8):
    k = 1 / math.cos(math.pi / n)
    return [(x + r * k * math.sin(2 * math.pi * (i + (0.5 if turn else 0)) / n), z + r * k * math.cos(2 * math.pi * (i + (0.5 if turn else 0)) / n)) for i in range(n)]


def rc(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def turned(x, z, hw, hd, ang):
    """A rectangle of half sides hw, hd turned ang degrees (as archkit.at)."""
    t = math.radians(ang)
    return [(x + u * math.cos(t) + w * math.sin(t), z - u * math.sin(t) + w * math.cos(t)) for u, w in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))]


def gothic_side(L, n, y0, y1, c, glass=(0.22, 0.24, 0.30), sill=None, head=None, ww=0.55, but=(1.4, 1.1), lights=2, mat="arenisca", pin=0.0, w0=0.0, corn=True):
    """n bays of pointed windows between buttresses, in the current frame."""
    b = L / n
    sill = y0 + 2 if sill is None else sill
    head = y1 - 1 if head is None else head
    al = [A.op(round(-L / 2 + b * (i + 0.5), 4), b * ww, sill, head) for i in range(n)]
    A.wall(mat, -L / 2, L / 2, y0, y1, c, w0, al)
    for o in al:
        A.window(mat, o, 0.5, c, arr(glass), lights=lights, t=0.2, w0=w0, n=3, tmat=mat)
    for i in range(n + 1):
        u = -L / 2 + b * i
        if but:
            A.buttress(mat, u, but[1] / 2, [(but[0], y0, y0 + (y1 - y0) * 0.6), (but[0] * 0.6, y0 + (y1 - y0) * 0.6, y1 - 0.4)], c, w0)
            if pin:
                A.pinnacle(mat, u, w0 + but[0] * 0.3, y1 - 0.3, 0.4, pin, c)
    if corn:
        A.cornice(mat, -L / 2, L / 2, y1 - 0.4, 0.4, 0.3, c, w0)


def meta(q, name, lat, lon, heading, src, architects, built, sources, notes, keep=True, ground_at=None, status="public_domain", note=None, **more):
    """Writes models/<q>/meta.json for a new landmark (kept if it is there: only the seat's own fields survive)."""
    import json
    p = A.ROOT / "models" / q / "meta.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    ign = {"title": "IGN relief, lidar surface and PNOA orthophoto, © Instituto Geográfico Nacional de España, CC BY 4.0 (scne.es) — ground levels, heights and roofs",
           "url": "https://centrodedescargas.cnig.es/CentroDescargas/index.jsp"}
    j = {"id": q, "name": name, "heading": heading, "position": {"lat": lat, "lon": lon, "source": src},
         "authors": [{"name": "Álvaro C. Chulvi", "url": "https://github.com/Aruvaro-Chulvi"}], "license": "CC-BY-4.0",
         "rights": {"status": status, "architects": [dict(zip(("name", "died"), a)) if isinstance(a, tuple) and a[1] else {"name": a if isinstance(a, str) else a[0]} for a in architects], "built": built},
         "sources": [{"title": t, "url": u} for t, u in sources] + [ign], "country": "ES", "notes": notes}
    if note:
        j["rights"]["note"] = note
    if keep:
        j["ground"] = "keep"
        j["ground_at"] = list(ground_at or (0, 0))
    j.update(more)
    for k in ("seat", "ground_hole", "triangles", "footprint"):
        if k in old and k not in j:
            j[k] = old[k]
    p.write_bytes((json.dumps(j, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def lace_spire(cx, cz, r, y0, y1, c, n=8, rows=7, crock=0.17, top=0.62, mat="arenisca"):
    """An octagonal spire of open stonework: dark lozenges on its eight faces and crockets on the edges."""
    c = arr(c)
    for a, b, L in A.sides(octagon(cx, cz, r, n=n)):
        m = arr([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
        d = (m - (cx, cz)) / np.hypot(*(m - (cx, cz)))
        pt = lambda t, s: ((1 - t) * (m[0] + (b[0] - a[0]) * s / 2) + t * cx, y0 + (y1 - y0) * t, (1 - t) * (m[1] + (b[1] - a[1]) * s / 2) + t * cz)
        A.add(mat, [pt(0, -1), pt(0, 1), pt(1, 0)], c * 0.98, (d[0], 0.15, d[1]))
        h = top / rows
        for i in range(rows):
            t = 0.05 + i * h
            q = [pt(t, 0), pt(t + h * 0.42, 0.5), pt(t + h * 0.84, 0), pt(t + h * 0.42, -0.5)]
            A.add("stone", [(x + d[0] * 0.055, y, z + d[1] * 0.055) for x, y, z in q], DARK * 1.6, (d[0], 0.15, d[1]))
        for t in np.arange(0.1, 0.95, 0.1):
            if crock:
                A.ball(mat, *pt(t, 1), crock, c, 4)


def lights(us, y, w, h, c, k=0.8, t=0.2, w0=0.0, glass=GLASS, mat="arenisca"):
    """Pointed (k > 0.5), round (0.5) or square (0) windows drawn on a wall: glass and its frame."""
    for u in us:
        o = A.op(round(u, 4), w, y, y + h, w * k)
        A.flat("glass", A.shape(o), arr(glass) * rng.uniform(0.9, 1.3), w0 + 0.05)
        if t:
            A.band(mat, o, t, c, w0 + 0.17, foot=True, n=3)


def path(P, f):
    """Runs f(length, i) in the frame of every stretch of a line [(x, z)] seen from outside (outside to the right hand)."""
    for i, (a, b) in enumerate(zip(P, P[1:])):
        with A.side(a, b):
            f(math.hypot(b[0] - a[0], b[1] - a[1]), i)


def along(S, P, step=10.0, add=0.0, least=3.0, r=2.5, most=99.0):
    """A wall that follows the lidar surface S: the polyline P cut every step metres and the height of the wall at each
    point (the highest of S round it + add, at least least and at most most over the ground)."""
    Q, T = [], []
    for i, (a, b) in enumerate(zip(P, P[1:])):
        n = max(1, round(math.dist(a, b) / step))
        Q += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    Q.append(tuple(P[-1]))
    for x, z in Q:
        v = [S(x + r * math.cos(t), z + r * math.sin(t)) for t in np.arange(0, 6.2, 1.05)] + [S(x, z)]
        g = gy(x, z)
        T.append(min(max(float(np.sort(v)[-2]) + add, g + least), g + most))
    T = [float(np.median(T[max(0, i - 1):i + 2])) if 0 < i < len(T) - 1 else t for i, t in enumerate(T)]
    return Q, T


def skin(mat, G, c, centre, both=False, inner=None):
    """A curved surface given as a grid of points (rows of (x, y, z)), facing away from centre."""
    G = arr(G, float)
    for i in range(len(G) - 1):
        for j in range(len(G[0]) - 1):
            p = [G[i, j], G[i, j + 1], G[i + 1, j + 1], G[i + 1, j]]
            m = np.mean(p, 0)
            o = m - arr(centre(m) if callable(centre) else centre, float)
            A.add(mat, p, c, o)
            if both:
                A.add(mat, p, arr(c if inner is None else inner), -o)
