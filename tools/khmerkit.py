"""
khmerkit: the temples of Angkor for the generators in model_sources/: lotus-bud towers in redented tiers, the faces of the
Bayon, corbelled galleries with their pillars, cruciform gopuras with flame-shaped pediments, balustered windows, naga
balustrades, lions, kneeling giants, and the trees that grow on the ruins. It stands on archkit.
"""
import math

import numpy as np

import archkit as A
import townkit as K
from archkit import at, bx, rect
from meshkit import Mesh, fbm

STONE = np.array((0.56, 0.51, 0.43))
LIGHT = np.array((0.66, 0.60, 0.50))
ROOF = np.array((0.45, 0.42, 0.37))
DARK = np.array((0.085, 0.08, 0.07))
LATERITE = np.array((0.50, 0.31, 0.21))
GREENS = [(0.22, 0.34, 0.13), (0.27, 0.40, 0.16), (0.18, 0.30, 0.12), (0.31, 0.43, 0.18), (0.24, 0.36, 0.17)]
MAT, MROOF = "sillares", "piedra"
RNG = np.random.default_rng(1113)
LITE = False                                              # fewer triangles: for the large temples
FEW = False                            # towers with one setback at the corners instead of two
RIB = 1.0                                                 # width of the strips of the roofs, times the one asked for


def tone(c, a=0.07):
    return np.clip(np.asarray(c, float) * RNG.uniform(1 - a, 1 + a), 0, 1)


def cross(cx, cz, lx, lz, wx, wz):
    """A cross: a bar along x (half length lx, half width wz) and one along z (lz, wx)."""
    return K.ccw([(cx + x, cz + z) for x, z in ((wx, lz), (-wx, lz), (-wx, wz), (-lx, wz), (-lx, -wz), (-wx, -wz), (-wx, -lz), (wx, -lz), (wx, -wz),
                                                (lx, -wz), (lx, wz), (wx, wz))])


def star(h, cx=0.0, cz=0.0, a=0.5, m=0.78):
    """The redented square of a Khmer tower: half width h, two setbacks at each corner (20 points)."""
    q = [(h, a * h), (m * h, a * h), (m * h, m * h), (a * h, m * h), (a * h, h)]
    if FEW:                                                    # one setback (12 points), for temples of many towers
        k = (a + m) / 2 + 0.06
        q = [(h, k * h), (k * h, k * h), (k * h, h)]
    return np.array([(cx + x * c - z * s, cz + x * s + z * c) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)) for x, z in q])


def skin(mat, rings, c, top=None, jit=0.06):
    """The side of a stack of rings [(ring, y), …] from the foot up, each with the same number of points (counter-clockwise);
    c: a colour or one per band."""
    V, F, C, n = [], [], [], len(rings[0][0])
    cs = c if isinstance(c, list) else [c] * (len(rings) - 1)
    for (P, ya), (Q, yb), k in zip(rings, rings[1:], cs):
        P, Q = np.asarray(P, float), np.asarray(Q, float)
        o, j = len(V) * 4 * n, np.arange(n)
        P2, Q2 = np.roll(P, -1, 0), np.roll(Q, -1, 0)
        v = np.empty((n, 4, 3))
        for b, (p, y) in enumerate(((P, ya), (Q, yb), (Q2, yb), (P2, ya))):
            v[:, b, 0], v[:, b, 1], v[:, b, 2] = p[:, 0], y, p[:, 1]
        V.append(v.reshape(-1, 3))
        F += [np.stack([o + 4 * j, o + 4 * j + 1, o + 4 * j + 2], 1), np.stack([o + 4 * j, o + 4 * j + 2, o + 4 * j + 3], 1)]
        C.append(np.repeat(np.clip(np.asarray(k, float) * RNG.uniform(1 - jit, 1 + jit, (n, 1)), 0, 1), 4, 0))
    A.mesh(mat, Mesh(np.vstack(V), np.vstack(F), np.vstack(C)))
    if top is not None:
        A.deck(mat, [tuple(p) for p in rings[-1][0]], rings[-1][1], top)


def grown(ring, d):
    """A ring pushed out by d (mitred), its points in the same order."""
    P = np.asarray(ring, float)
    a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
    n1, n2 = (np.stack([e[:, 1], -e[:, 0]], 1) / np.maximum(np.hypot(*e.T), 1e-9)[:, None] for e in (a, b))
    return P + (n1 + n2) * (d / np.maximum(1 + (n1 * n2).sum(1), 0.35))[:, None]


PLINTH = ((0.55, 0.0), (0.55, 0.16), (0.38, 0.22), (0.40, 0.33), (0.16, 0.42), (0.16, 0.56), (0.36, 0.66), (0.40, 0.76), (0.62, 0.84), (0.62, 1.0))
PLAIN = ((0.5, 0.0), (0.5, 0.22), (0.1, 0.34), (0.1, 0.68), (0.5, 0.8), (0.5, 1.0))


def plinth(ring, y0, y1, c=None, top=None, k=1.0, prof=PLAIN, found=1.0, mat=None):
    """A moulded base round a plan: its mouldings stand out by k × the profile."""
    c = STONE if c is None else c
    R = K.ccw(ring)
    if LITE and len(prof) > 6:
        prof = [prof[i] for i in (0, 1, 3, 4, 6, 8, 9)]
    rs = [(grown(R, prof[0][0] * k), y0 - found)] + [(grown(R, d * k), y0 + (y1 - y0) * f) for d, f in prof]
    skin(mat or MAT, rs, [np.asarray(c) * (0.9 if i % 2 else 1.04) for i in range(len(rs) - 1)], LIGHT if top is None else top)


def antefix(mat, x, y, z, ox, oz, w, h, c):
    """A pointed leaf of stone standing on a ledge, leaning inwards; (ox, oz) = outwards."""
    t = (-oz, ox)
    b = [(x + t[0] * w * s, y, z + t[1] * w * s) for s in (-1, 1)]
    if LITE:
        p, q = (x - ox * 0.3 * h, y + h, z - oz * 0.3 * h), (x - ox * 1.3 * w, y, z - oz * 1.3 * w)
        A.add(mat, [b[0], b[1], p], c, (ox, 0.2, oz)); A.add(mat, [b[0], p, q], c, (-t[0] - ox, 0.1, -t[1] - oz)); A.add(mat, [b[1], p, q], c, (t[0] - ox, 0.1, t[1] - oz))
        return
    m = [(x + t[0] * w * 0.8 * s - ox * 0.06 * h, y + 0.5 * h, z + t[1] * w * 0.8 * s - oz * 0.06 * h) for s in (-1, 1)]
    p, q = (x - ox * 0.3 * h, y + h, z - oz * 0.3 * h), (x - ox * 0.75 * w, y, z - oz * 0.75 * w)
    A.add(mat, [b[0], b[1], m[1], p, m[0]], c, (ox, 0.2, oz))
    for s, e in ((0, -1), (1, 1)):
        A.add(mat, [b[s], m[s], p], c, (t[0] * e, 0.1, t[1] * e)); A.add(mat, [b[s], p, q], c, (t[0] * e - ox, 0.1, t[1] * e - oz))


FLAME = ((1.0, 0.0), (1.08, 0.16), (0.96, 0.34), (0.80, 0.42), (0.70, 0.60), (0.50, 0.68), (0.36, 0.88), (0.16, 0.98), (0.0, 1.25))


LEAF = ((1.0, 0.0), (1.1, 0.25), (0.72, 0.55), (0.42, 0.86), (0.0, 1.25))


def flame(hw, h, y=0.0, k=1.0, line=FLAME):
    r = [(hw * u * k, y + h * v * k) for u, v in line]
    return r + [(-u, v) for u, v in r[-2::-1]]


def pediment(hw, y, h, w, c=None, mat=None, deep=0.35, naga=True, back=True, carved=None):
    """The flame-shaped pediment over a door or at the end of a roof: naga border, carved tympanum."""
    c, mat = STONE if c is None else np.asarray(c), mat or MAT
    if LITE:
        P = flame(hw, h, y, line=LEAF)
        A.slab(mat, P, w - deep, w, c, back=False, front=False, skip=(len(P) - 1,))
        I = flame(hw * 0.72, h * 0.72, y, line=LEAF)
        A.strip(mat, P, I, tone(c * 1.08), w); A.flat(mat, I, c * 0.66 if carved is None else carved, w - 0.1)
        if naga:
            for s in (-1, 1):
                A.flat(mat, [(hw * u * s, y + h * v) for u, v in ((0.9, 0), (1.42, 0.08), (1.5, 0.46), (1.02, 0.34))], c * 1.05, w + 0.04)
        return
    P = flame(hw, h, y)
    A.slab(mat, P, w - deep, w, c, back=back, front=False, skip=(len(P) - 1,))
    I = flame(hw * 0.74, h * 0.74, y)
    A.strip(mat, P, I, tone(np.asarray(c) * 1.08), w)
    A.flat(mat, I, np.asarray(c) * 0.62 if carved is None else carved, w - 0.12)
    J = flame(hw * 0.46, h * 0.44, y + 0.08 * h)
    A.flat(mat, J, np.asarray(c) * 0.92, w - 0.04)
    if naga:
        for s in (-1, 1):
            q = [(hw * 0.9 * s, y), (hw * 1.28 * s, y - 0.02 * h), (hw * 1.5 * s, y + 0.2 * h), (hw * 1.46 * s, y + 0.44 * h), (hw * 1.22 * s, y + 0.52 * h), (hw * 1.02 * s, y + 0.36 * h)]
            A.slab(mat, q, w - deep * 0.8, w + 0.04, tone(np.asarray(c) * 1.02))


def door(u, w, h, y, d, c=None, mat=None, false=False, lintel=True):
    """A doorway on a wall: dark opening (or a carved false leaf), frame, colonnettes and lintel."""
    c, mat = LIGHT if c is None else np.asarray(c), mat or MAT
    rect(mat, u - w / 2, u + w / 2, y, y + h, np.asarray(c) * 0.72 if false else DARK, d + 0.03)
    if false:
        rect(mat, u - 0.04 * w, u + 0.04 * w, y, y + h, np.asarray(c) * 0.95, d + 0.07)
    f = 0.16 * w + 0.06
    for s in (-1, 1):
        a = u + s * w / 2
        bx(mat, min(a, a + s * f), max(a, a + s * f), y, y + h + f * 0.8, d, d + 0.16, c, "xXZ")
    rect(mat, u - w / 2, u + w / 2, y + h, y + h + f * 0.8, c, d + 0.16)
    if lintel and LITE:
        rect(mat, u - w / 2 - 1.5 * f, u + w / 2 + 1.5 * f, y + h + f * 0.6, y + h + f + 0.3 * w, np.asarray(c) * 0.9, d + 0.22)
    elif lintel:
        bx(mat, u - w / 2 - 1.6 * f, u + w / 2 + 1.6 * f, y + h + f * 0.8, y + h + f * 0.8 + 0.3 * w, d, d + 0.3, np.asarray(c) * 0.9, "xXZYy")
        for s in (-1, 1):
            A.prism(mat, 0.07 * w, 0.07 * w, y, y + h + f * 0.8, c, 6, u + s * (w / 2 + 1.25 * f), d + 0.2, caps="")


def window(u, w, h, y, d, c=None, mat=None, n=5, blind=False):
    """A window closed by turned stone balusters."""
    c, mat = LIGHT if c is None else np.asarray(c), mat or MAT
    rect(mat, u - w / 2, u + w / 2, y, y + h, np.asarray(c) * 0.55 if blind else DARK, d + 0.025)
    A.strip(mat, [(u - w / 2, y), (u + w / 2, y), (u + w / 2, y + h), (u - w / 2, y + h), (u - w / 2, y)],
            [(u - w / 2 - 0.16, y - 0.16), (u + w / 2 + 0.16, y - 0.16), (u + w / 2 + 0.16, y + h + 0.16), (u - w / 2 - 0.16, y + h + 0.16), (u - w / 2 - 0.16, y - 0.16)], c, d + 0.09)
    n = 2 if LITE else n
    for i in range(n):
        x, r = u - w / 2 + w * (i + 0.5) / n, w / n * 0.3
        rect(mat, x - r, x + r, y, y + h * 0.58 if blind else y + h, np.asarray(c) * (0.9 if i % 2 else 1.0), d + 0.06)


def vprof(hw, ye, yr, over=0.35):
    """Half the section of a corbelled vault: [(u, y)] from the eaves to the ridge."""
    a, h = hw + over, yr - ye
    if LITE:
        return [(a, ye), (0.95 * a, ye + 0.28 * h), (0.62 * a, ye + 0.69 * h), (0.12 * a, yr)]
    return [(a, ye), (a, ye + 0.09 * h), (0.9 * a, ye + 0.34 * h), (0.70 * a, ye + 0.60 * h), (0.42 * a, ye + 0.83 * h), (0.12 * a, yr)]


def vault(hw, ye, yr, z0, z1, c=None, rib=1.1, over=0.35, crest=True, mat=None, sides=(-1, 1), lost=0.0):
    """A corbelled stone roof along z, its rows of tiles in strips of alternate tone; crest: the pointed stones of the ridge;
    lost: the share of strips gone."""
    c, mat = ROOF if c is None else np.asarray(c), mat or MROOF
    P = vprof(hw, ye, yr, over)
    n = max(1, int(round((z1 - z0) / rib / RIB)))
    Z = np.linspace(z0, z1, n + 1)
    V, F, C = [], [], []
    for i in range(n):
        if lost and RNG.random() < lost:
            continue
        e = 0.05 if i % 2 else 0.0
        for s in sides:
            k = np.clip(np.asarray(c) * (0.9 if i % 2 else 1.05) * RNG.uniform(0.9, 1.08), 0, 1)
            for (a, b), (d, f) in zip(P, P[1:]):
                o = len(V)
                V += [(s * (a - e), b, Z[i]), (s * (a - e), b, Z[i + 1]), (s * (d - e), f - e, Z[i + 1]), (s * (d - e), f - e, Z[i])]
                F += [(o, o + 2, o + 1), (o, o + 3, o + 2)] if s > 0 else [(o, o + 1, o + 2), (o, o + 2, o + 3)]
                C += [k * (0.82 if b == ye else 1.0)] * 4
    if V:
        A.mesh(mat, Mesh(V, F, np.array(C)))
    add = A.add
    if len(sides) == 2 and not lost:
        add(mat, [(-P[-1][0], yr, z0), (P[-1][0], yr, z0), (P[-1][0], yr, z1), (-P[-1][0], yr, z1)], c, (0, 1, 0))
        if crest:
            m = max(1, int((z1 - z0) / (2.6 if LITE else 1.3)))
            g = (z1 - z0) / m
            for i in range(m):
                z = z0 + (i + 0.5) * g
                for s in (-1, 1):
                    add(mat, [(s * 0.07, yr - 0.03, z - 0.32 * g), (s * 0.07, yr - 0.03, z + 0.32 * g), (0, yr + 0.55, z)], tone(c), (s, 0.2, 0))


def half_vault(w0, w1, yb, yt, u0, u1, c=None, rib=1.1, mat=None):
    """The lean-to half vault over a side aisle, from the wall (w0, yt) down to the eaves (w1, yb); u along the wall."""
    c, mat = ROOF if c is None else np.asarray(c), mat or MROOF
    d, h = w1 - w0, yt - yb
    P = [(w1 + 0.35, yb - 0.1), (w1 + 0.35, yb + 0.14), (w0 + 0.72 * d, yb + 0.52 * h), (w0 + 0.36 * d, yb + 0.84 * h), (w0, yt)]
    P = P[1:3] + P[4:] if LITE else P
    n = max(1, int(round((u1 - u0) / rib / RIB)))
    U = np.linspace(u0, u1, n + 1)
    V, F, C = [], [], []
    for i in range(n):
        k = np.clip(np.asarray(c) * (0.9 if i % 2 else 1.05) * RNG.uniform(0.9, 1.08), 0, 1)
        for (a, b), (e, f) in zip(P, P[1:]):
            o = len(V)
            V += [(U[i], b, a), (U[i + 1], b, a), (U[i + 1], f, e), (U[i], f, e)]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]; C += [k] * 4
    A.mesh(mat, Mesh(V, F, np.array(C)))
    A.add(mat, [(u0, yb - 0.1, w1 + 0.35), (u1, yb - 0.1, w1 + 0.35), (u1, yt - 0.6, w0), (u0, yt - 0.6, w0)], np.asarray(c) * 0.5, (0, -1, 0))


def pillar(x, z, y0, y1, s=0.28, c=None, mat=None, base=True):
    """A square pillar with its moulded foot and capital."""
    c, mat = tone(LIGHT if c is None else c, 0.1), mat or MAT
    bx(mat, x - s, x + s, y0, y1, z - s, z + s, c, "xXzZ")
    g = s * 1.35
    bx(mat, x - g, x + g, y1 - 1.1 * s, y1, z - g, z + g, c * 0.95, "xXzZy")
    if base and not LITE:
        bx(mat, x - g, x + g, y0, y0 + 0.9 * s, z - g, z + g, c * 0.92, "xXzZY")


def gallery(a, b, y, W, ye, yr, out="pillars", back="windows", aisle=0.0, step=2.7, rib=1.1, lost=0.0, ends=(False, False), crest=True, c=None,
            wall_c=None, roof=True, drop=1.5):
    """A gallery from a to b (x, z), seen from outside with a on the left; the front line runs along a–b and the gallery is W deep.
    out: "pillars", "windows", "wall" or None on the front line; back: the same on the other one. aisle: a lower half-vaulted
    aisle in front on shorter pillars."""
    c = STONE if c is None else np.asarray(c)
    wc = c if wall_c is None else wall_c
    L = math.dist(a, b)
    with A.side(a, b):
        h = L / 2
        for kind, turn in ((out, 0), (back, 180)):
            with at(turn, 0, 0 if turn == 0 else -W):
                if kind == "pillars":
                    n = max(1, int(round(L / step)))
                    for i in range(n + 1):
                        pillar(-h + L * i / n, -0.3, y, ye - 0.5, c=c * 1.08)
                    bx(MAT, -h, h, ye - 0.5, ye + 0.04, -0.65, 0.05, c * 1.02, "Zzy")
                elif kind in ("windows", "wall", "relief"):
                    m = max(1, int(round(L / 9)))
                    for i in range(m):
                        rect(MAT, -h + L * i / m, -h + L * (i + 1) / m, y, ye, tone(wc, 0.05), 0.0)
                    bx(MAT, -h, h, y, y + 0.45, 0, 0.16, c * 0.95, "ZY"); bx(MAT, -h, h, ye - 0.4, ye + 0.04, 0, 0.22, c * 1.06, "Zy")
                    if kind == "windows":
                        n = max(1, int(round(L / (step * 1.35))))
                        for i in range(n):
                            window(-h + L * (i + 0.5) / n, 1.5, max(0.8, (ye - y) * 0.45), y + (ye - y) * 0.25, 0.0, c * 1.08)
        if out == "pillars" and back in ("windows", "wall", "relief"):
            rect(MAT, -h, h, y, ye, np.asarray(wc) * 0.62, -W + 0.5)
        if aisle:
            n = max(1, int(round(L / step)))
            for i in range(n + 1):
                pillar(-h + L * i / n, aisle - 0.3, y, ye - drop - 0.45, 0.24, c * 1.1)
            bx(MAT, -h, h, ye - drop - 0.45, ye - drop + 0.02, aisle - 0.6, aisle + 0.02, c * 1.02, "Zzy")
            half_vault(0.0, aisle, ye - drop, ye - 0.35, -h, h, rib=rib)
        if roof:
            with at(90, 0, -W / 2):
                vault(W / 2, ye, yr, -h, h, rib=rib, lost=lost, crest=crest)
            for e, s in zip(ends, (-1, 1)):
                if e:
                    with at(90 * s, 0, -W / 2):
                        gable(W / 2, y, ye, yr, h, c)


def gable(hw, y, ye, yr, w, c, mat=None, doorway=True):
    """The end of a vaulted hall: wall, door and pediment."""
    mat = mat or MAT
    rect(mat, -hw, hw, y, ye, c, w)
    P = [(u, v) for u, v in vprof(hw, ye, yr, 0.0)]
    A.flat(mat, P + [(-u, v) for u, v in P[::-1]], np.asarray(c) * 0.9, w)
    pediment(hw * 0.86, ye - 0.1, (yr - ye) * 1.12, w + 0.35, c)
    if doorway:
        door(0.0, min(1.5, hw * 0.75), min(2.7, (ye - y) * 0.72), y, w, lintel=True)


def arm(ang, x, z, y, r0, r1, hw, ye, yr, c=None, doorway=True, porch=0.0, windows=True, rib=1.0, crest=True):
    """An arm of a cruciform hall, from r0 to r1 from its centre: side walls with windows, vault, pedimented front, and a porch
    on four pillars, lower, in front."""
    c = STONE if c is None else np.asarray(c)
    with at(ang, x, z):
        for s in (-1, 1):
            with at(90 * s, s * hw, 0):
                u0, u1 = (-r1, -r0) if s > 0 else (r0, r1)
                rect(MAT, u0, u1, y, ye, tone(c, 0.05), 0.0)
                bx(MAT, u0, u1, y, y + 0.4, 0, 0.16, c * 0.95, "ZY"); bx(MAT, u0, u1, ye - 0.4, ye + 0.04, 0, 0.22, c * 1.06, "Zy")
                if windows and r1 - r0 > 2.4:
                    n = max(1, int((r1 - r0) / 2.9))
                    for i in range(n):
                        window(u0 + (u1 - u0) * (i + 0.5) / n, 1.3, (ye - y) * 0.45, y + (ye - y) * 0.26, 0.0, c * 1.08)
        vault(hw, ye, yr, r0, r1, rib=rib, crest=crest)
        gable(hw, y, ye, yr, r1, c, doorway=doorway)
        if porch:
            e, t, q = y + (ye - y) * 0.82, y + (ye - y) * 0.82 + (yr - ye) * 0.72, hw * 0.74
            for s in (-1, 1):
                for w in (r1 + porch - 0.35, r1 + 0.5):
                    pillar(s * (q - 0.3), w, y, e - 0.4, 0.27, c * 1.1)
                bx(MAT, min(s * q, s * (q - 0.6)), max(s * q, s * (q - 0.6)), e - 0.4, e + 0.03, r1, r1 + porch, c * 1.02, "xXyZ")
            vault(q, e, t, r1, r1 + porch, rib=rib, crest=False)
            pediment(q * 0.95, e - 0.1, (t - e) * 1.25, r1 + porch + 0.2, c)
            bx(MAT, -q, q, e - 0.4, e, r1 + porch - 0.5, r1 + porch, c * 1.04, "Zzy")


def steps(ang, x, z, y0, y1, r, run, w, c=None, n=None, cheek=True, mat=None):
    """A flight going down outwards (+w of the frame) from y1 at r to y0 at r + run."""
    c, mat = STONE if c is None else np.asarray(c), mat or MAT
    n = n or max(2, int(round((y1 - y0) / 0.32)))
    with at(ang, x, z):
        for i in range(n):
            a, b = y1 - (y1 - y0) * (i + 1) / n, r + run * i / n
            yt = y1 - (y1 - y0) * i / n
            k = tone(c, 0.05)
            rect(mat, -w / 2, w / 2, a, yt, k * 0.86, b)
            A.add(mat, [(-w / 2, a, b), (w / 2, a, b), (w / 2, a, b + run / n), (-w / 2, a, b + run / n)], k * 1.1, (0, 1, 0))
        if cheek:
            t = min(0.55, 0.16 * w)
            m = max(1, int(round((y1 - y0) / 2.6)))
            for s in (-1, 1):
                for i in range(m):                            # the stepped side walls where the lions sit
                    a, b = y0 + (y1 - y0) * (m - i) / m, r + run * (i + 1) / m
                    x0, x1 = sorted((s * w / 2, s * (w / 2 + t)))
                    bx(mat, x0, x1, y0 - 0.5, a, r + run * i / m - 0.2, b - 0.12 * run / m, tone(c, 0.05), "xXZY")


# ── Towers ───────────────────────────────────────────────────
def bud(t):
    t = np.clip(t, 0, 1)
    return (1 - t ** 2.3) ** 0.62 * (1 + 0.07 * math.sin(math.pi * min(1, t * 1.5)))


def prasat(cx, cz, y0, y1, w, tiers=7, prof=bud, c=None, trunc=1.0, ante=True, peds=True, worn=0.03, mat=None, crown=True, shrink=0.88, dark=True, a=0.5, m=0.78, leaf=0.5):
    """The top of a Khmer tower: receding tiers of a redented plan, antefixes on every ledge, a small false door with its pediment
    in the middle of each side, and the lotus crown. trunc < 1: ruined at that share of its height."""
    c, mat = STONE if c is None else np.asarray(c), mat or MAT
    H = (y1 - y0) * (0.9 if crown else 1.0)
    f = np.cumsum([0] + [shrink ** i for i in range(tiers)]); f /= f[-1]
    jig = lambda P: P * 1.0 if not worn else np.array([cx, cz]) + (P - (cx, cz)) * RNG.uniform(1 - worn, 1 + worn * 0.4, (len(P), 1))   # noqa: E731
    last = None
    for i in range(tiers):
        if f[i] >= trunc:
            break
        ya, yb = y0 + H * f[i], y0 + H * f[i + 1]
        h = yb - ya
        wa, wn = w * prof(f[i]), w * prof(f[i + 1]) if i + 1 < tiers else w * prof(0.97) * 0.9
        wb = wa * 0.97
        k = tone(c, 0.08)
        if LITE:
            skin(mat, [(jig(star(wa, cx, cz, a, m)), ya), (jig(star(wb * 1.0, cx, cz, a, m)), ya + 0.6 * h), (jig(star(wb * 1.11, cx, cz, a, m)), ya + 0.8 * h),
                       (star(max(wn * 0.92, 0.05), cx, cz, a, m), yb)], [k * 0.84, k * 1.1, k * 1.02], jit=0.1)
        else:
            skin(mat, [(jig(star(wa, cx, cz, a, m)), ya), (jig(star(wb, cx, cz, a, m)), ya + 0.60 * h), (jig(star(wb * 1.09, cx, cz, a, m)), ya + 0.74 * h),
                       (jig(star(wb * 1.10, cx, cz, a, m)), ya + 0.86 * h), (star(wb * 1.02, cx, cz, a, m), ya + 0.88 * h), (star(max(wn * 0.9, 0.05), cx, cz, a, m), yb)],
                 [k * 0.86, k * 0.8, k * 1.1, k, k * 1.05], jit=0.09)
        last = (wn * 0.95, yb)
        r, g = wb * 1.0, min(h * 0.95, leaf * wb)
        for d in range(4):
            with at(90 * d, cx, cz):
                if peds:
                    q = wa * a * 0.62
                    rect(mat, -q * 0.5, q * 0.5, ya + 0.02 * h, ya + 0.5 * h, DARK * 1.6 if dark else k * 0.6, wa + 0.05)
                    P = flame(q, 0.62 * h, ya + 0.48 * h, line=LEAF)
                    A.slab(mat, P, wa * 0.9, wb * 1.14, k * 1.08, back=False, skip=(len(P) - 1,))
                if ante:
                    u = wb * 0.085 + 0.05
                    for x, z in ((a * r, r), (-a * r, r), (m * r, m * r)):
                        if worn and RNG.random() < 0.12 + worn:
                            continue
                        o = math.hypot(x, z)
                        antefix(mat, x, ya + 0.87 * h, z, x / o, z / o, u, g * RNG.uniform(0.75, 1.1), k * 1.03)
    if trunc < 1.0 and last:
        rw, yb = last
        skin(mat, [(star(rw * 1.05, cx, cz, a, m), yb - 0.4), (jig(star(rw * 0.95, cx, cz, a, m)), yb + 0.5)], c, np.asarray(c) * 0.8)
        for _ in range(7):                                     # what is left of the next tier
            x, z = cx + RNG.uniform(-0.7, 0.7) * rw, cz + RNG.uniform(-0.7, 0.7) * rw
            s, q = rw * RNG.uniform(0.16, 0.34), RNG.uniform(0.3, 1.7)
            bx(mat, x - s, x + s, yb + 0.3, yb + 0.5 + q, z - s * 0.8, z + s * 0.8, tone(c, 0.12), "xXzZY")
    elif crown:
        r = w * prof(0.97)
        q = y1 - (y0 + H)
        r = max(r, 0.2 * w)
        A.lat(mat, [(r * 0.85, 0), (r * 1.1, 0.16 * q), (r * 0.72, 0.34 * q), (r * 0.86, 0.46 * q), (r * 0.45, 0.66 * q), (r * 0.5, 0.76 * q), (0.0, q)], np.asarray(c) * 1.05, 10, cx, cz, y0 + H)


def shrine(cx, cz, y0, y1, w, c=None, mat=None, false=(), dw=None, dh=None, a=0.5, m=0.78, doors=(0, 1, 2, 3), ped=True):
    """The body of a tower: redented walls on a moulded foot, a cornice, and a door (or false door) with its pediment on each side."""
    c, mat = STONE if c is None else np.asarray(c), mat or MAT
    h = y1 - y0
    S = lambda r: star(r, cx, cz, a, m)                        # noqa: E731
    skin(mat, [(S(w * 1.10), y0), (S(w * 1.10), y0 + 0.07 * h), (S(w * 1.02), y0 + 0.13 * h), (S(w), y0 + 0.15 * h), (S(w), y0 + 0.82 * h), (S(w * 1.05), y0 + 0.87 * h), (S(w * 1.12), y0 + 0.94 * h), (S(w * 1.12), y1)],
         [c * 0.95, c * 1.05, c * 0.9, c, c * 0.92, c * 1.08, c * 1.02], np.asarray(c) * 0.9)
    dw, dh = dw or w * 0.5, dh or h * 0.6
    for d in doors:
        with at(90 * d, cx, cz):
            door(0.0, dw, dh, y0 + 0.07 * h, w + 0.02, c * 1.1, mat, false=d in false)
            if ped:
                pediment(dw * 1.0, y0 + 0.07 * h + dh + 0.35 * dw, max(h * 0.3, dw * 0.75), w + 0.42, c, mat, naga=False, back=False)


# ── The faces ─────────────────────────────────────────────────
def face(W, H, c=None, fine=1, mat=None):
    """The smiling face of the Bayon on the plane w = 0, from y = 0 to H, W wide (without the ears)."""
    c, mat = STONE if c is None else np.asarray(c), mat or MAT
    if fine == 2:
        hu, vs = np.linspace(0, 1.0, 13), np.linspace(0, 1, 37)
        us = np.concatenate([-hu[:0:-1], hu])
    elif fine == 1:
        us, vs = [-1, -0.86, -0.62, -0.38, -0.2, -0.1, 0, 0.1, 0.2, 0.38, 0.62, 0.86, 1], [0, 0.08, 0.17, 0.24, 0.285, 0.33, 0.39, 0.45, 0.52, 0.565, 0.62, 0.67, 0.73, 0.80, 0.84, 0.93, 1]
    else:
        us, vs = [-1, -0.7, -0.38, -0.13, 0, 0.13, 0.38, 0.7, 1], [0, 0.14, 0.25, 0.29, 0.34, 0.44, 0.53, 0.60, 0.68, 0.75, 0.83, 1]
    U, V = np.meshgrid(us, vs)
    g = lambda x, s: np.exp(-(x / s) ** 2)                    # noqa: E731
    a = np.abs(U)
    z = 0.34 * (1 - a ** 3.2) * (1 - 0.35 * np.clip((0.16 - V) / 0.16, 0, 1) ** 2)
    nose = np.clip((0.70 - V) / 0.26, 0, 1) * (V > 0.40)
    z = z + 0.24 * nose * g(U, 0.10 + 0.05 * nose) + 0.09 * g(a - 0.14, 0.07) * g(V - 0.445, 0.035)
    z += 0.10 * g(V - (0.705 - 0.05 * (a - 0.42) ** 2 / 0.16), 0.035) * np.clip(1.25 - a, 0, 1) * (a > 0.08)
    z -= 0.07 * g(a - 0.42, 0.24) * g(V - 0.645, 0.03)
    z += 0.085 * g(a - 0.42, 0.20) * g(V - 0.60, 0.04)
    lip = 0.30 + 0.085 * a ** 2
    z += 0.13 * g(V - (lip + 0.035), 0.028) * (a < 0.56) * g(U, 0.5) + 0.12 * g(V - (lip - 0.042), 0.03) * g(U, 0.42)
    z -= 0.05 * g(V - lip, 0.014) * (a < 0.6)
    z += 0.06 * g(V - 0.13, 0.06) * g(U, 0.3)
    z += np.where(V > 0.815, 0.11, 0) + np.where((V > 0.9) & (a < 0.2), 0.07, 0)
    t = 1 - 0.5 * g(V - lip, 0.018) * (a < 0.56) - 0.5 * g(V - 0.565, 0.018) * g(a - 0.42, 0.22) - 0.22 * g(V - 0.66, 0.03) * g(a - 0.4, 0.25) - 0.2 * g(V - 0.395, 0.03) * g(U, 0.2)
    t -= 0.16 * (np.abs(V - 0.815) < 0.02)
    t = np.clip(t, 0.3, 1.1) * (1 + 0.07 * (np.sin(V * 43.0 + U * 3) > 0.3) - 0.04)
    k = W / 2
    P = np.stack([U * k, V * H, z * k], -1).reshape(-1, 3)
    n, m = len(us), len(vs)
    o = (np.arange(n - 1)[None] + n * np.arange(m - 1)[:, None]).ravel()
    F = np.vstack([np.stack([o, o + 1, o + n + 1], 1), np.stack([o, o + n + 1, o + n], 1)])
    A.mesh(mat, Mesh(P, F, np.clip(np.outer(t.ravel(), c * 1.08), 0, 1)))
    for s in (-1, 1):                                         # the long ears
        x0, x1 = sorted((s * 0.98 * k, s * 1.17 * k))
        bx(mat, x0, x1, 0.20 * H, 0.70 * H, -0.3 * k, 0.13 * k, c * 0.9, "xXZY")
        x0, x1 = sorted((s * 1.01 * k, s * 1.14 * k))
        bx(mat, x0, x1, 0.04 * H, 0.20 * H, -0.3 * k, 0.10 * k, c * 1.02, "xXZy")


def face_tower(cx, cz, y0, top, w, c=None, fine=1, body=0.25, doors=(0, 1, 2, 3), head=None, tiers=4, dirs=(0, 1, 2, 3), trunc=1.0, turn=0.0, worn=0.05):
    """A face tower: shrine body, the four faces under their diadem, and the tiers up to the lotus; head = height of the faces."""
    c = STONE if c is None else np.asarray(c)
    H = top - y0
    with at(turn, cx, cz):
        y1 = y0 + body * H
        if body > 0.02:
            shrine(0, 0, y0, y1, w, c, doors=doors, ped=True)
        else:
            y1 = y0
        hf = head or min(2.0 * w, 0.52 * H)
        r = w * 0.84
        skin(MAT, [(star(r * 1.06, a=0.72, m=0.86), y1), (star(r * 1.06, a=0.72, m=0.86), y1 + 0.05 * hf), (star(r, a=0.72, m=0.86), y1 + 0.07 * hf), (star(r * 0.96, a=0.72, m=0.86), y1 + 0.8 * hf),
                   (star(r * 1.05, a=0.66, m=0.84), y1 + 0.84 * hf), (star(r * 1.02, a=0.6, m=0.82), y1 + hf)], [c * 0.9, c, c * 0.88, c * 1.04, c], c)
        for d in dirs:
            with at(90 * d, 0, 0, y1 + 0.05 * hf):
                with at(0, 0, r * 0.90):
                    face(1.34 * r, 0.93 * hf, c, fine)
        for d in range(4):                                    # the garudas and leaves of the corners of the diadem
            with at(90 * d):
                antefix(MAT, 0.78 * r, y1 + hf, 0.78 * r, 0.707, 0.707, 0.16 * r, 0.3 * hf, c * 1.04)
        prasat(0, 0, y1 + hf, top, r * 0.94, tiers, prof=lambda t: (1 - t ** 1.9) ** 0.7, c=c, a=0.55, m=0.8, trunc=trunc, peds=False, worn=worn, leaf=0.3)


# ── Balustrades and statues ─────────────────────────────────────────────
def rring(x0, x1, z0, z1, step=12.0):
    """A rectangle with points along its sides, for long walls whose tone must vary."""
    P = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    out = []
    for a, b in zip(P, P[1:] + P[:1]):
        n = max(1, int(round(math.dist(a, b) / step)))
        out += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
    return out


def pavilion(cx, cz, y, L, hw, ye, yr, c=None, porch=0.0, arms=(0, 90, 180, 270), step=1.5, doors=True, tall=0.55, core=True):
    """A cruciform pavilion: arms of length L (one or one per arm) roofed in two heights, and the crossing. Returns the height where
    a tower can stand."""
    c = STONE if c is None else np.asarray(c)
    L = L if isinstance(L, (tuple, list)) else [L] * len(arms)
    porch = porch if isinstance(porch, (tuple, list)) else [porch] * len(arms)
    for a, l, p in zip(arms, L, porch):
        arm(a, cx, cz, y, hw, l, hw * 0.9, ye, yr, c, doorway=doors, porch=p)
        if step:
            r = hw + (l - hw) * tall
            with at(a, cx, cz):
                for s in (-1, 1):
                    with at(90 * s, s * hw * 0.9, 0):
                        u0, u1 = (-r, -hw * 0.9) if s > 0 else (hw * 0.9, r)
                        rect(MAT, u0, u1, ye - 0.1, ye + step, c * 0.95, 0.02)
                vault(hw * 0.9, ye + step, yr + step, 0.0, r, crest=False)
                P = [(u, v) for u, v in vprof(hw * 0.9, ye + step, yr + step, 0.0)]
                A.flat(MAT, P + [(-u, v) for u, v in P[::-1]], c * 0.9, r)
                rect(MAT, -hw * 0.9, hw * 0.9, ye, ye + step, c * 0.95, r)
                pediment(hw * 0.8, ye + step, (yr - ye) * 1.05, r + 0.3, c)
    if core:
        with at(0, cx, cz):
            for k in range(4):
                with at(90 * k):
                    rect(MAT, -hw, hw, y, yr + step, c * 0.96, hw)
    return yr + step


def hood(w, h, c, heads=7, mat=None, t=0.3):
    """The fan of cobra heads at the end of a naga balustrade, facing +w."""
    mat = mat or MAT
    c = np.asarray(c)
    heads = 5 if LITE else heads
    P = [(0.24 * w, 0.0), (0.30 * w, 0.28 * h)]
    for i in range(heads):
        a0, a1 = (math.pi * (0.06 + 0.88 * (i + e) / heads) for e in (0.0, 0.5))
        k = 1.0 if i != heads // 2 else 1.08
        P += [(0.43 * w * math.cos(a0), (0.46 + 0.36 * math.sin(a0)) * h), (0.52 * w * math.cos(a1) * k, (0.46 + 0.56 * math.sin(a1)) * h * k)]
    P += [(0.43 * w * math.cos(0.94 * math.pi), (0.46 + 0.36 * math.sin(0.94 * math.pi)) * h), (-0.30 * w, 0.28 * h), (-0.24 * w, 0.0)]
    A.slab(mat, P, -t / 2, t / 2, c)
    Q = [(u * 0.55, v * 0.92 + 0.03 * h) for u, v in P[1:-1]]
    A.slab(mat, Q, t / 2, t / 2 + 0.12, c * 1.1, back=False)


def naga(pts, y, c=None, heads=(True, True), h=0.95, r=0.26, step=2.4, size=2.3, mat=None):
    """A naga balustrade along a line: the serpent's body on short carved posts, a hood at its ends."""
    c, mat = LIGHT if c is None else np.asarray(c), mat or MAT
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        L = math.dist(a, b)
        d = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
        m = max(1, int(round(L / 9)))
        for k in range(m):
            p, q = ((a[0] + d[0] * L * e / m, y + h - r, a[1] + d[1] * L * e / m) for e in (k, k + 1))
            A.limb(mat, p, q, r, r, tone(c), 6)
        n = max(1, int(L / step))
        for k in range(n + 1):
            x, z = a[0] + d[0] * L * k / n, a[1] + d[1] * L * k / n
            with at(math.degrees(math.atan2(d[0], d[1])), x, z):
                bx(mat, -r * 0.85, r * 0.85, y, y + h - 1.7 * r, -0.24, 0.24, tone(c) * 0.92, "xXzZ")
    for on, p, q in ((heads[0], pts[0], pts[1]), (heads[1], pts[-1], pts[-2])):
        if on:
            with at(math.degrees(math.atan2(p[0] - q[0], p[1] - q[1])), p[0], p[1], y):
                A.limb(mat, (0, h - r, -0.4), (0, h + 0.35 * size, 0.28), r, r * 1.15, c, 6)
                with at(0, 0, 0.35, h * 0.35):
                    hood(size, size * 1.15, c, mat=mat)


def lion(x, z, y, ang=0.0, s=1.0, c=None, mat=None):
    """A guardian lion seated on its block."""
    c, mat = tone(LIGHT if c is None else c), mat or MAT
    with at(ang, x, z, y):
        bx(mat, -0.42 * s, 0.42 * s, -0.1, 0.28 * s, -0.75 * s, 0.6 * s, c * 0.9, "xXzZY")
        A.limb(mat, (0, 0.5 * s, -0.42 * s), (0, 1.15 * s, 0.18 * s), 0.34 * s, 0.30 * s, c, 6)
        for q in (-1, 1):
            A.limb(mat, (q * 0.2 * s, 0.25 * s, 0.42 * s), (q * 0.2 * s, 1.1 * s, 0.22 * s), 0.10 * s, 0.13 * s, c, 4)
            A.limb(mat, (q * 0.27 * s, 0.28 * s, -0.1 * s), (q * 0.25 * s, 0.7 * s, -0.45 * s), 0.15 * s, 0.2 * s, c * 0.95, 4)
        A.ball(mat, 0, 1.45 * s, 0.25 * s, 0.34 * s, c * 1.04, 6); A.ball(mat, 0, 1.38 * s, 0.52 * s, 0.17 * s, c * 0.9, 5)


def giant(x, z, y, ang, s=1.0, demon=False, c=None, mat=None, headless=False, naga_y=0.95):
    """A god or a demon kneeling on a causeway and holding the serpent in front of it (+w), as tall as 2.4 s."""
    c, mat = tone(LIGHT if c is None else c, 0.12), mat or MAT
    with at(ang, x, z, y):
        bx(mat, -0.55 * s, 0.55 * s, 0, 0.34 * s, -0.55 * s, 0.45 * s, c * 0.88, "xXzZY")
        for q in (-1, 1):
            A.limb(mat, (q * 0.2 * s, 0.45 * s, -0.25 * s), (q * 0.46 * s, 0.55 * s, 0.38 * s), 0.2 * s, 0.15 * s, c * 0.95, 5)
            A.limb(mat, (q * 0.42 * s, 1.5 * s, -0.12 * s), (q * 0.55 * s, 1.0 * s, 0.1 * s), 0.13 * s, 0.11 * s, c, 4)
            A.limb(mat, (q * 0.55 * s, 1.0 * s, 0.1 * s), (q * 0.3 * s, naga_y, 0.55 * s), 0.11 * s, 0.09 * s, c, 4)
        A.limb(mat, (0, 0.4 * s, -0.2 * s), (0, 1.55 * s, -0.12 * s), 0.3 * s, 0.4 * s, c, 6)
        if not headless:
            A.ball(mat, 0, 1.92 * s, -0.05 * s, 0.27 * s, c * 1.08, 7, (0.95, 1.1, 1.0))
            bx(mat, -0.07 * s, 0.07 * s, 1.84 * s, 1.96 * s, 0.1 * s, 0.27 * s, c * 0.95, "xXZY")
            if demon:
                A.lat(mat, [(0.31 * s, 0), (0.33 * s, 0.1 * s), (0.2 * s, 0.3 * s), (0.0, 0.36 * s)], c * 0.85, 7, 0, -0.05 * s, 2.02 * s)
            else:
                A.lat(mat, [(0.29 * s, 0), (0.30 * s, 0.1 * s), (0.17 * s, 0.24 * s), (0.18 * s, 0.32 * s), (0.0, 0.66 * s)], c * 0.9, 7, 0, -0.05 * s, 2.02 * s)


def monk(x, z, y):
    c = np.array((0.86, 0.42, 0.08)) * RNG.uniform(0.9, 1.08)
    A.limb("tela", (x, y, z), (x, y + 1.42, z), 0.24, 0.17, c, 5); A.ball("tela", x, y + 1.58, z, 0.12, (0.62, 0.45, 0.33), 5)


# ── Trees ────────────────────────────────────────────────────
def jungle(x, z, y, h, r, seed=0, n=4, leaves=5, bark=(0.47, 0.42, 0.34), c=None, seg=4):
    """A forest tree: a tall clear trunk and a broad crown of a few ragged masses."""
    R = np.random.default_rng(seed)
    c = np.asarray(GREENS[seed % len(GREENS)] if c is None else c) * R.uniform(0.85, 1.15)
    t = 0.4 + 0.15 * R.random()
    A.limb("madera", (x, y - 0.4, z), (x + R.uniform(-0.03, 0.03) * h, y + h * (t + 0.15), z), 0.019 * h, 0.011 * h, np.asarray(bark) * R.uniform(0.85, 1.1), seg)
    for k in range(n):
        a = k * 2.4 + R.uniform(0, 1)
        g = 0.0 if k == 0 else r * R.uniform(0.42, 0.62)
        A.clump(x + g * math.cos(a), y + h * (t + 0.30 + (0.22 if k == 0 else R.uniform(-0.06, 0.12))), z + g * math.sin(a), r * (0.72 if k == 0 else R.uniform(0.5, 0.66)), c * (1.08 if k == 0 else 0.95), int(R.integers(1 << 30)), leaves, 0.62)


def spung(x, z, y, h, seed=0, crown=9.0, lean=(0.0, 0.0), fins=6, fin=2.4, bark=(0.70, 0.66, 0.57), leaf=(0.36, 0.45, 0.20), n=11, drape=()):
    """A silk-cotton tree (Tetrameles): a pale trunk 30–40 m tall on buttress roots, bare up to its spreading crown; drape =
    paths [(x, y, z), …] of the roots that run from it over the stones."""
    R = np.random.default_rng(seed)
    b = np.asarray(bark)
    r0 = 0.026 * h + 0.15
    P = [np.array((x + lean[0] * f * f, y + h * f * 0.66, z + lean[1] * f * f)) for f in (0.0, 0.12, 0.4, 0.72, 1.0)]
    for i, (a, q) in enumerate(zip(P, P[1:])):
        A.limb("madera", a - (0, 0.5 if i == 0 else 0, 0), q, r0 * (1.25, 1.0, 0.85, 0.72)[i], r0 * (1.0, 0.85, 0.72, 0.58)[i], b * R.uniform(0.95, 1.04), 8)
    for i in range(fins):                                     # buttress roots
        a = 2 * math.pi * i / fins + R.uniform(-0.3, 0.3)
        d = np.array((math.cos(a), 0, math.sin(a)))
        L, H = fin * R.uniform(0.8, 1.35), fin * R.uniform(1.1, 1.8)
        o = np.array((x, y, z))
        s = np.array((-d[2], 0, d[0]))
        top, mid, end = o + d * r0 * 0.7 + (0, H, 0), o + d * (r0 + 0.35 * L) + (0, 0.38 * H, 0), o + d * (r0 + L)
        for q in (-1, 1):
            A.add("madera", [o + s * 0.4 * q * r0 - (0, 0.4, 0), end - (0, 0.4, 0), mid, top], b * 0.93, s * q + d * 0.1)
    t = P[-1]
    for k in range(n):                                        # boughs and thin clouds of leaves
        a, e = k * 2.4 + R.uniform(-0.3, 0.3), (k + 0.5) / n
        g = crown * math.sqrt(e) * R.uniform(0.75, 1.0)
        q = np.array((t[0] + g * math.cos(a), y + h * (0.99 - 0.20 * e ** 1.5) - 0.05 * h, t[2] + g * math.sin(a)))
        m = (t * 0.45 + q * 0.55) + (0, 0.02 * h, 0)
        f = P[3] * (0.5 * e) + t * (1 - 0.5 * e)
        A.limb("madera", f, m, r0 * 0.34, r0 * 0.2, b * 0.98, 4); A.limb("madera", m, q, r0 * 0.2, r0 * 0.06, b, 3)
        A.clump(q[0], q[1] + 0.3, q[2], crown * R.uniform(0.26, 0.38), np.asarray(leaf) * R.uniform(0.85, 1.15), int(R.integers(1 << 30)), 5 if LITE else 6, 0.6)
    for path in drape:
        root(path, r0 * R.uniform(0.35, 0.6), b * R.uniform(0.9, 1.05), R, 4 if LITE else 5)


def root(path, r, c, R=None, seg=5):
    """A root flowing along a path, thinning towards its tip."""
    n = len(path) - 1
    for i, (a, b) in enumerate(zip(path, path[1:])):
        A.limb("madera", a, b, r * (1 - 0.6 * i / n), r * (1 - 0.6 * (i + 1) / n), np.asarray(c), seg)


def sugar_palm(x, z, y, h, seed=0):
    """A sugar palm: a straight dark trunk and a round head of stiff fans."""
    R = np.random.default_rng(seed)
    t = np.array((x + R.uniform(-0.03, 0.03) * h, y + h, z + R.uniform(-0.03, 0.03) * h))
    A.limb("madera", (x, y - 0.3, z), t, 0.3, 0.2, (0.33, 0.29, 0.24), 5)
    V, F, C = [], [], []
    c = np.array((0.25, 0.37, 0.15))
    for i in range(14):
        w, a = -0.55 + 1.5 * i / 14, i * 2.4
        q = math.sqrt(max(0.05, 1 - w * w * 0.8))
        d = np.array((q * math.cos(a), w, q * math.sin(a)))
        s = np.array((-math.sin(a), 0, math.cos(a)))
        u = np.cross(s, d)
        p, o = t + d * 1.1, len(V)
        V += [t, p + s * 0.75 + d * 0.5, p + s * 0.45 + d * 1.25 + u * 0.15, p + d * 1.5, p - s * 0.45 + d * 1.25 + u * 0.15, p - s * 0.75 + d * 0.5]
        k = R.uniform(0.8, 1.2)
        C += [c * 0.6] + [c * k * e for e in (0.9, 1.1, 1.2, 1.1, 0.9)]
        for g in range(1, 5):
            F += [(o, o + g, o + g + 1), (o, o + g + 1, o + g)]
    A.mesh("jardin", Mesh(V, F, np.clip(C, 0, 1)))


# ── Age ─────────────────────────────────────────────────────
def lichen(amount=0.5, mats=None, seed=3, dark=(0.20, 0.20, 0.18), moss=None, moss_k=0.3, freq=0.11):
    """Darkens what is built so far: black lichen in patches and running down the walls, green moss where it is damp."""
    for mat in mats or (MAT, MROOF):
        if mat not in A.D:
            continue
        V, F, C = A.D[mat]
        p = np.vstack(V)
        c = np.vstack([np.broadcast_to(np.asarray(k, float), np.shape(v)) for k, v in zip(C, V)])
        o = np.cumsum([0] + [len(v) for v in V[:-1]])
        f = np.vstack([np.asarray(g) + k for g, k in zip(F, o)])
        a = np.clip((fbm(p, (0.33, 0.045, 0.33), seed + 5, 2) - 0.46) * 3.4, 0, 1) * 0.6 + np.clip((fbm(p, freq * 0.5, seed + 9, 2) - 0.5) * 3, 0, 1) * 0.55
        a = np.clip(a * amount * 1.5, 0, 0.78)[:, None]
        c = c * (1 - a) + np.asarray(dark) * a
        if moss is not None:
            b = np.clip((fbm(p, freq, seed + 21, 2) - 0.5) * 3.5, 0, 1)[:, None] * moss_k
            c = c * (1 - b) + np.asarray(moss) * b
        A.D[mat] = ([p], [f], [np.clip(c, 0, 1)])
