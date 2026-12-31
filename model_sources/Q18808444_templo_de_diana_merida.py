"""
Templo de Diana, Mérida (Q18808444) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: a Roman temple of the imperial cult in the municipal forum of Augusta Emerita (time of Tiberius, early
1st century AD, granite), wrongly called «of Diana» since the 17th century; in the 16th century the palace of the
Conde de los Corbos was built inside its cella, which saved part of the colonnade. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 202213495: the podium, 32.4 × 18.1 m, long axis at 143.1°; the front (south-east, where the
  base of the stair was found) faces 143.1°. Wikipedia: podium 3.23 m high, plan 32 × 18.5 m, peripteral and
  hexastyle with 11 columns on each long side, Corinthian columns of granite about 8 m high with Attic bases and
  fluted shafts; a relieving arch over the pediment, now rebuilt.
- PNOA orthophoto (IGN, CC BY 4.0) in the model's axes: the palace across the whole podium, the pools on both long
  sides, the excavation in front with its platform and steps, the concrete deck of the modern precinct.
- IGN height model of buildings (MDS05) and photographs on Wikimedia Commons (front, both front corners, the north
  corner) for which columns stand, the heights and the palace.

What stands: the six front columns with their architrave, the attic and the rebuilt relieving arch; a second row one
bay behind (pronaos) tied to the front by beams; the south-west flank (−X) with eight columns, the architrave over the
first six and the seventh without its capital; the north-east flank (+X) with two free columns, a third without
capital joined to them by the gate wall with the coat of arms, and two more half-sunk in the palace; the bases of the
rest round the empty rear of the podium. The palace: two floors, cream render, the two-storey Renaissance loggia on
the front, two Mudéjar twin windows in brick frames on the rear, door and windows on the north-east side, a low tiled
roof. Around: the sandy precinct, the two Roman pools, the excavation of the stair and the raised concrete walkway of
the modern precinct (its glass-and-concrete rooms are drawn by the map).

Axes (docs/MODEL_SPEC.md): +Y up, the temple front faces +Z (south-east), +X to the north-east,
origin on the plaza in the middle of the podium.

    python model_sources/Q18808444_templo_de_diana_merida.py   -> models/Q18808444/model.glb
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

QID = "Q18808444"
rng = np.random.default_rng(1912)
arr = np.array
GRAN = arr((0.92, 0.865, 0.755))       # weathered golden granite
OLD = arr((0.87, 0.805, 0.69))         # the ashlar of the podium
RUB = arr((0.84, 0.755, 0.63))         # its concrete core
CONC = arr((0.93, 0.915, 0.88))        # the concrete of the modern precinct, the new stone of the arch
PLAS = arr((0.95, 0.905, 0.81))        # the palace
SHADE = arr((0.72, 0.67, 0.59))
BRK = arr((0.84, 0.68, 0.56))
ROOF = arr((0.73, 0.56, 0.455))
SAND = arr((0.88, 0.80, 0.67))
EARTH = arr((0.76, 0.67, 0.54))
DARK = arr((0.13, 0.12, 0.11))
GLASS = arr((0.20, 0.25, 0.30))
IRON = arr((0.15, 0.15, 0.15))
S_, D_, M_ = "sillares", "arenisca", "mamposter"

PH = 3.23                              # the podium
HX, HZ = 9.06, 16.2
CX, CZ = 7.96, 15.1                    # axes of the outer columns
FX = [-CX + i * 2 * CX / 5 for i in range(6)]
SZ = [CZ - i * 3.02 for i in range(11)]
COL = 8.0
TOP = PH + COL                         # top of the capitals
AH = 0.85                              # architrave
R0 = 0.53


def tone(c, d=0.04):
    return arr(c) * (1 + rng.normal(0, d))


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x0, z1), (x1, z1), (x1, z0)]


# ── The order ────────────────────────────────────────────────────────────────
def drums(x, z, y0, y1, h=6.4, jit=0.014):
    """A fluted shaft of granite drums, each a little out of true and with its own bites."""
    n, m = max(1, round((y1 - y0) / 0.92)), 24
    for i in range(n):
        ya, yb = y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n
        ra, rb = (R0 * (1 - 0.13 * (y - PH - 0.6) / h) for y in (ya, yb))
        dx, dz = rng.normal(0, jit, 2)
        c = tone(GRAN, 0.035)
        a = 2 * math.pi * np.arange(m) / m + rng.uniform(0, 0.05)
        k = np.where(np.arange(m) % 2 == 0, 1.0, 0.90)
        worn = rng.random(m) < 0.12
        k = np.where(worn, 0.88, k)
        for j in range(m):
            q = (j + 1) % m
            P = [(x + dx + ra * k[j] * math.cos(a[j]), ya, z + dz + ra * k[j] * math.sin(a[j])),
                 (x + dx + ra * k[q] * math.cos(a[q]), ya, z + dz + ra * k[q] * math.sin(a[q])),
                 (x + dx + rb * k[q] * math.cos(a[q]), yb, z + dz + rb * k[q] * math.sin(a[q])),
                 (x + dx + rb * k[j] * math.cos(a[j]), yb, z + dz + rb * k[j] * math.sin(a[j]))]
            e = (a[j] + a[q] + (2 * math.pi if q == 0 else 0)) / 2
            A.add(D_, P, c * (1.0 if k[j] > 0.95 else 0.93), (math.cos(e), 0, math.sin(e)))


def base(x, z):
    """The Attic base on its plinth."""
    A.bx(D_, x - 0.72, x + 0.72, PH, PH + 0.16, z - 0.72, z + 0.72, tone(GRAN), "xXzZY")
    A.lat(D_, [(0.72, PH + 0.16), (0.74, PH + 0.26), (0.68, PH + 0.34), (0.58, PH + 0.38), (0.58, PH + 0.44), (0.64, PH + 0.50),
               (0.60, PH + 0.57), (0.50, PH + 0.60), (0.0, PH + 0.60)], tone(GRAN), 16, x, z)


def capital(x, z):
    """The Corinthian capital: bell, two rows of leaves, corner volutes and the hollow-sided abacus."""
    y, k, h = PH + 7.0, 0.47, 1.0
    c = tone(GRAN, 0.02) * 1.02
    A.lat(D_, [(k, y), (k + 0.06, y + 0.03), (k + 0.06, y + 0.08), (k, y + 0.11), (k * 1.02, y + 0.5), (k * 1.28, y + 0.84)], c * 0.86, 10, x, z)
    for row, (h0, rr) in enumerate(((0.42, 1.24), (0.68, 1.36))):
        for i in range(8):
            with A.at(45 * (i + 0.5 * row), x, z):
                w = 0.17
                yb, yt = y + 0.1, y + h0
                A.add(D_, [(-w, yb, k * 1.04), (w, yb, k * 1.04), (w, yt - 0.08, k * rr), (-w, yt - 0.08, k * rr)], c, (0, 0, 1))
                A.add(D_, [(-w, yt - 0.08, k * rr), (w, yt - 0.08, k * rr), (0.06, yt, k * rr * 1.2), (-0.06, yt, k * rr * 1.2)], c * 1.05, (0, 1, 0.6))
                A.add(D_, [(-0.06, yt, k * rr * 1.2), (0.06, yt, k * rr * 1.2), (0.0, yt - 0.13, k * rr * 1.24)], c * 0.95, (0, -0.2, 1))
    for i in range(4):
        with A.at(45 + 90 * i, x, z):
            A.limb(D_, (0, y + 0.55, k * 1.15), (0, y + 0.80, k * 1.72), 0.07, 0.13, c, 6)
    a = 0.70                                                                           # abacus
    ring = []
    for i in range(4):
        t = math.pi / 4 + i * math.pi / 2
        for d in (-0.13, 0.13):
            ring.append((x + a * 1.32 * math.cos(t + d), z + a * 1.32 * math.sin(t + d)))
        t += math.pi / 4
        ring.append((x + a * 0.86 * math.cos(t), z + a * 0.86 * math.sin(t)))
    if A.ring_area(ring) < 0:
        ring = ring[::-1]
    for p, q, L in A.sides(ring):
        with A.side(p, q):
            A.rect(D_, -L / 2, L / 2, y + 0.84, y + h, c * 1.03)
    A.deck(D_, ring, y + h, c * 1.05)
    A.mesh(D_, A.cap(ring, y + 0.84, c * 0.8, up=False))


def column(x, z, top=None):
    base(x, z)
    if top is None:
        drums(x, z, PH + 0.6, PH + 7.0)
        capital(x, z)
    else:
        drums(x, z, PH + 0.6, PH + top)
        A.prism(D_, R0 * 0.93, R0 * 0.72, PH + top, PH + top + 0.14, tone(GRAN) * 0.97, 10, x, z)


def beam(p, q, h=AH, w=0.46, c=GRAN, y=TOP):
    """An architrave of blocks with two fasciae and its crowning moulding, from column axis to column axis."""
    L = math.dist(p, q)
    n = max(1, round(L / 3.1))
    with A.side(p, q):
        for i in range(n):
            u0, u1 = -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n
            k = tone(c, 0.03)
            d = rng.uniform(0, 0.02)
            A.bx(D_, u0, u1, y, y + 0.34, -w + d, w - d, k, "xXzZy")
            A.bx(D_, u0, u1, y + 0.34, y + h - 0.2, -w - 0.03 + d, w + 0.03 - d, k * 1.02, "xXzZy")
            A.bx(D_, u0, u1, y + h - 0.2, y + h, -w - 0.12, w + 0.12, k * 1.04, "xXzZyY")


# ── The podium ───────────────────────────────────────────────────────────────
def podium():
    ring = rect(-HX, HX, -HZ, HZ)
    A.deck(D_, ring if A.ring_area(ring) > 0 else ring[::-1], PH, OLD * 0.98)
    for a, b, L in A.sides(ring):
        front = a[1] > 15 and b[1] > 15
        with A.side(a, b):
            A.rect(M_, -L / 2, L / 2, -2.0, PH, RUB, -0.10)
            y, k = 0.42, 0
            while y < PH - 0.02:
                last = PH - (0.36 if not front else 0.0)
                y1 = min(y + (0.56 if k % 2 else 0.50), last)
                if y1 - y < 0.1:
                    break
                u = -L / 2
                while u < L / 2 - 1e-6:
                    e = min(u + rng.uniform(0.75, 1.55), L / 2)
                    if L / 2 - e < 0.5:
                        e = L / 2
                    lost = front and rng.random() < 0.36 and abs(u) < L / 2 - 1.5
                    if not lost:                                                       # each block a little proud of the core
                        d = rng.uniform(-0.035, 0.03) - (rng.uniform(0, 0.05) if front else 0)
                        A.bx(D_ if not front else S_, u + 0.012, e - 0.012, y + 0.01, y1 - 0.01, -0.16, d, tone(OLD, 0.05), "xXYyZ")
                    elif rng.random() < 0.7:
                        for q in (0.3, 0.7):                                           # small stones of the core
                            m, h = u + (e - u) * q, rng.uniform(0.1, 0.2)
                            A.bx(M_, m - h, m + h, y + 0.02, y + rng.uniform(0.25, 0.48), -0.2, rng.uniform(-0.08, 0.0), tone(RUB, 0.08), "xXYyZ")
                    u = e
                y, k = y1, k + 1
            f = 0.62 if L > 20 else 1.0                                                # the plinth, and the cornice where it is left
            if not front:
                A.bx(D_, -L / 2 - 0.3, L / 2 + 0.3, -2.0, 0.24, -0.2, 0.32, OLD * 0.97, "xXZY")
                A.bx(D_, -L / 2 - 0.16, L / 2 + 0.16, 0.24, 0.42, -0.2, 0.17, OLD, "xXZY")
                back = 1 if b[1] < a[1] else -1                                        # towards the rear of the temple
                for u0, u1 in ([(-L / 2, L / 2)] if L < 20 else [(-L / 2, L / 2)] if a[0] < 0 else [(L / 2 - L * f, L / 2)] if back > 0 else [(-L / 2, -L / 2 + L * f)]):
                    e0, e1 = (0.42 if u0 < -L / 2 + 0.1 else 0), (0.42 if u1 > L / 2 - 0.1 else 0)
                    A.bx(D_, u0 - e0 * 0.4, u1 + e1 * 0.4, PH - 0.36, PH - 0.22, -0.2, 0.14, OLD, "xXZy")
                    A.bx(D_, u0 - e0, u1 + e1, PH - 0.16, PH + 0.0, -0.2, 0.42, OLD * 1.02, "xXZyY")
                    for u in np.arange(u0 + 0.15, u1, 0.62):                            # modillions
                        if rng.random() < 0.93:
                            A.bx(D_, u, u + 0.24, PH - 0.30, PH - 0.16, 0.0, 0.36, OLD * 0.97, "xXZy")
                    if u1 - u0 < L - 1:
                        A.rect(D_, -L / 2, u0, PH - 0.36, PH, RUB, -0.06) if u0 > -L / 2 + 1 else A.rect(D_, u1, L / 2, PH - 0.36, PH, RUB, -0.06)
            else:
                A.bx(M_, -L / 2, L / 2, -2.0, 0.42, -0.2, 0.1, RUB * 0.98, "xXZY")
    for x, z in [(FX[i], -CZ) for i in range(6)] + [(-CX, SZ[i]) for i in (8, 9)] + [(CX, SZ[i]) for i in (8, 9)]:      # bases left on the rear
        base(x, z)
        if rng.random() < 0.5:
            h = rng.uniform(0.25, 0.6)
            drums(x, z, PH + 0.6, PH + 0.6 + h)
            A.prism(D_, R0 * 0.95, R0 * 0.8, PH + 0.6 + h, PH + 0.68 + h, tone(GRAN), 10, x, z)
    for x, z, a in ((-3.6, -11.6, 20), (1.0, -11.0, 70), (4.4, -12.2, -15), (-1.4, -9.4, 45)):                 # fallen drums
        with A.at(a, x, z, PH):
            A.limb(D_, (-0.45, 0.5, 0), (0.45, 0.5, 0), 0.5, 0.48, tone(GRAN), 12)
            for s in (-1, 1):
                with A.at(90 * s):
                    A.disc(D_, 0, 0.5, 0.49, tone(GRAN), 0.45, 12)


# ── The colonnade ────────────────────────────────────────────────────────────
def temple():
    for x in FX:
        column(x, SZ[0])
    for x in FX[1:5]:
        column(x, SZ[1])
    for i in range(1, 8):
        column(-CX, SZ[i], 6.9 if i == 6 else None)
    column(CX, SZ[1])
    column(CX, SZ[2], 6.5)
    column(CX, SZ[6], 7.05)
    column(CX, SZ[7], 7.75)
    beam((-CX - 0.5, CZ), (CX + 0.5, CZ))
    beam((-CX + 0.46, SZ[1]), (CX - 0.46, SZ[1]))
    for x in FX[1:5]:
        beam((x, CZ - 0.5), (x, SZ[1] + 0.5), 0.72, 0.36, CONC)
    beam((-CX, CZ - 0.5), (-CX, SZ[5] - 0.45))
    beam((CX, SZ[1] - 0.45), (CX, CZ - 0.5))
    # the attic and the rebuilt arch
    y = TOP + AH
    with A.at(0, 0, CZ):
        A.bx(D_, -4.95, 4.6, y, y + 0.42, -0.55, 0.42, CONC, "xXzZY")
        A.bx(D_, -3.85, 3.85, y + 0.42, y + 0.72, -0.6, 0.45, GRAN, "xXzZ")
        for k, (d, h0, h1) in enumerate(((0.52, 0.72, 0.9), (0.68, 0.9, 1.08), (0.95, 1.08, 1.4))):
            for i in range(6):
                u0, u1 = -3.85 - d * 0.35 + (7.7 + d * 0.7) * i / 6, -3.85 - d * 0.35 + (7.7 + d * 0.7) * (i + 1) / 6
                A.bx(D_, u0, u1, y + h0, y + h1, -0.62, d + rng.uniform(-0.02, 0.02), tone(CONC if i % 3 else GRAN), "xXzZyY")
        for u in np.arange(-3.6, 3.7, 0.55):
            A.bx(D_, u - 0.11, u + 0.11, y + 0.9, y + 1.07, 0.6, 0.9, GRAN, "xXZy")
        y += 1.4
        for u0, u1, h in ((-3.3, -2.2, 0.45), (-2.6, -1.9, 0.95), (1.9, 2.55, 0.95), (2.2, 3.4, 0.55)):
            A.bx(D_, u0, u1, y, y + h, -0.46, 0.36, tone(CONC), "xXzZY")
        n, ri, ro = 11, 1.42, 2.02
        for i in range(n):                                                             # the voussoirs
            a0, a1 = math.pi * i / n + 0.006, math.pi * (i + 1) / n - 0.006
            p = [(ri * math.cos(a0), y + ri * math.sin(a0)), (ro * math.cos(a0), y + ro * math.sin(a0)),
                 (ro * math.cos((a0 + a1) / 2) * 1.03, y + ro * math.sin((a0 + a1) / 2) * 1.03),
                 (ro * math.cos(a1), y + ro * math.sin(a1)), (ri * math.cos(a1), y + ri * math.sin(a1))]
            A.slab(D_, p, -0.42, 0.36 + rng.uniform(-0.02, 0.02), tone(CONC, 0.03))


# ── The palace of the Conde de los Corbos ────────────────────────────────────
X0, X1, Z0, Z1 = -7.62, 7.75, -6.6, 5.0
EV = PH + 6.6                          # eaves
F2 = PH + 3.55                         # the upper floor
B = 2.7                                # depth of the loggia


def palace():
    # front: the two arcades
    zb = Z1 - B
    W = X1 - X0
    m = (X0 + X1) / 2
    sp = PH + 1.95
    n = 6
    bay = (W - 0.5) / n
    lo = [T.op("round", m - (n - 1) * bay / 2 + i * bay, bay - 0.34, sp, sp + (bay - 0.34) / 2 + 0.02, 7) for i in range(n)]
    ub, nu = 1.52, 6
    uc = m - 0.9
    up = [T.op("round", uc - (nu - 1) * ub / 2 + i * ub, ub - 0.26, F2 + 0.85, F2 + 2.35, 6) for i in range(nu)]
    with A.at(0, 0, Z1):
        T.wall(X0, X1, sp, EV, PLAS, None, lo + up, course=0, mat="plaster")
        for o in lo:
            T.reveal("plaster", o, 0.42, PLAS * 0.95)
            T.arch(D_, o, 0.22, GRAN, 0.03, edge=0.03)
        for o in up:
            T.reveal("plaster", o, 0.35, PLAS * 0.95)
            T.arch(D_, o, 0.1, GRAN, 0.03, edge=0.03)
        for i in range(n + 1):                                                         # the columns of the lower gallery
            u = m - n * bay / 2 + i * bay
            A.column(D_, u, -0.21, PH, sp, 0.17, GRAN, "tuscan", 10)
        for i in range(nu + 1):
            u = uc - nu * ub / 2 + i * ub
            A.column(D_, u, 0.0, F2 + 0.85, F2 + 1.72, 0.085, GRAN * 1.03, "tuscan", 8)
            A.bx(D_, u - 0.13, u + 0.13, F2 + 1.72, F2 + 1.84, -0.2, 0.12, GRAN, "xXZyY")
        A.bx(D_, uc - nu * ub / 2 - 0.3, uc + nu * ub / 2 + 0.3, F2 + 0.72, F2 + 0.85, -0.35, 0.09, GRAN, "xXZYy")
        A.bx(D_, X0, X1, F2 - 0.22, F2 - 0.05, -0.1, 0.07, GRAN, "xXZYy")
    A.bx("plaster", X0, X1, PH, EV, Z0 + 0.3, zb, SHADE, "Z")                          # inside the galleries
    for y in (F2 - 0.32, EV - 0.15):
        A.mesh("madera", A.cap(ccw(rect(X0, X1, zb, Z1 - 0.3)), y, SHADE * 0.6, up=False))
    A.deck("losas", ccw(rect(X0, X1, zb, Z1 - 0.35)), F2, SHADE)
    for x in (-4.6, 0.2, 5.1):
        A.rect("madera", x - 0.65, x + 0.65, PH, PH + 2.3, (0.25, 0.18, 0.14), zb + 0.03)
        A.rect("vidrio", x - 1.0, x + 0.1, F2, F2 + 2.1, DARK, zb + 0.03)
    # the two sides
    for a, b in (((X1, Z1), (X1, Z0)), ((X0, Z0), (X0, Z1))):
        L = math.dist(a, b)
        with A.side(a, b):
            O = []
            if a[0] > 0:
                f = lambda z: Z1 - z - L / 2                                           # noqa: E731
                door = T.op("round", f(0.9), 1.25, PH + 0.1, PH + 2.35, 6)
                O = [(door, 0), (T.op("flat", f(1.9), 0.95, F2 + 0.75, F2 + 2.35), 1), (T.op("flat", f(-4.5), 0.95, F2 + 0.75, F2 + 2.5), 1),
                     (T.op("flat", f(-4.7), 0.9, PH + 1.1, PH + 2.35), 2)]
            T.wall(-L / 2, L / 2, PH, EV, PLAS, None, [o for o, _ in O], course=0, mat="plaster")
            for o, k in O:
                T.reveal("plaster", o, 0.3, PLAS * 0.93, DARK if k == 0 else GLASS, pmat="madera" if k == 0 else "vidrio")
                if k == 0:
                    T.arch(D_, o, 0.3, GRAN, 0.04, edge=0.04)
                else:
                    y, h = o["P"][0]
                    A.bx(D_, o["u"] - h - 0.2, o["u"] + h + 0.2, y - 0.2, y, -0.1, 0.13, GRAN, "xXZYy")
                if k == 2:
                    V.rail(o["u"] - 0.55, o["u"] + 0.55, o["P"][0][0] - 0.05, 0.2, 1.4, IRON, 0.13)
    # the rear: two Mudéjar twin windows in their brick frames, two low doors
    with A.side((X1, Z0), (X0, Z0)):
        L = X1 - X0
        big = [T.op("flat", u, 1.75, F2 + 0.35, F2 + 2.55) for u in (-3.6, 2.7)]
        low = [T.op("round", u, 1.0, PH + 0.05, PH + 1.75, 6) for u in (-3.3, 2.9)]
        T.wall(-L / 2, L / 2, PH, EV, PLAS, None, big + low, course=0, mat="plaster")
        for o in low:
            T.reveal("plaster", o, 0.3, PLAS * 0.93, DARK, pmat="madera")
            T.arch(D_, o, 0.16, GRAN, 0.03, edge=0.03)
        for o in big:
            u = o["u"]
            tw = [T.op("shoe", u + e, 0.46, F2 + 0.75, F2 + 1.95, 7) for e in (-0.29, 0.29)]
            T.wall(u - 0.875, u + 0.875, F2 + 0.35, F2 + 2.55, BRK, None, tw, course=0, mat="ladrillo", w=0.03)
            T.arch("ladrillo", o, 0.02, BRK, 0.03, edge=0.03)
            for t in tw:
                T.reveal("ladrillo", t, 0.22, BRK * 0.9, DARK, 0.03, pmat="vidrio")
            A.column("marmol", u, 0.02, F2 + 0.75, F2 + 1.5, 0.05, CONC, "tuscan", 8)
    # the low tiled roof and its eaves
    q = [(X0 - 0.4, Z1 + 0.45), (X1 + 0.4, Z1 + 0.45), (X1 + 0.4, Z0 - 0.4), (X0 - 0.4, Z0 - 0.4)]
    A.hip("teja", q, EV + 0.02, 1.95, ROOF, (None, None), 0.0)
    for a, b, L in A.sides(q):
        with A.side(a, b):
            A.bx("teja", -L / 2, L / 2, EV - 0.1, EV + 0.05, -0.42, 0.0, ROOF * 0.85, "xXZy")
    for x, z in ((3.6, -2.5), (-4.4, 0.6)):
        A.bx("plaster", x - 0.35, x + 0.35, EV + 0.4, EV + 2.4, z - 0.3, z + 0.3, PLAS, "xXzZY")


def ccw(r):
    return list(r) if A.ring_area(r) > 0 else list(r)[::-1]


def gate():
    """The fragment of the palace front between two temple columns: the gate, the window with its balusters, the arms."""
    a, b = (CX, SZ[1]), (CX, SZ[2])
    L = math.dist(a, b)
    y0, y1 = PH, PH + 6.5
    door = T.op("flat", 0, 1.35, PH + 0.02, PH + 2.35)
    win = T.op("round", 0, 0.95, PH + 3.35, PH + 4.75, 7)
    for p, q, s in ((a, b, 1), (b, a, -1)):
        with A.side(p, q):
            w = 0.3
            T.wall(-L / 2, L / 2, y0, PH + 2.75, PLAS, None, [door], course=0, w=w, mat="plaster")
            T.wall(-L / 2, L / 2, PH + 2.75, y1, GRAN if s > 0 else PLAS, None, [win], course=0, w=w, mat=D_ if s > 0 else "plaster")
            for o in (door, win):
                T.reveal(D_, o, 0.3, GRAN * 0.95, None, w)
                T.arch(D_, o, 0.14, GRAN, w + 0.05, edge=0.05)
            if s > 0:
                for u in np.linspace(-0.55, 0.55, 8):
                    A.lat(D_, [(0.05, PH + 2.8), (0.075, PH + 2.95), (0.035, PH + 3.05), (0.06, PH + 3.15), (0.05, PH + 3.25)], GRAN, 6, u, w + 0.05)
                A.bx(D_, -0.72, 0.72, PH + 3.25, PH + 3.37, 0.2, w + 0.16, GRAN, "xXZyY")
                hood = T.op("round", 0, 1.9, PH + 4.55, PH + 6.1, 8)
                T.arch(D_, hood, 0.16, GRAN * 1.04, w + 0.12, edge=0.12)
                for u in (-1.03, 1.03):
                    A.bx(D_, u - 0.13, u + 0.13, PH + 4.4, PH + 4.56, w, w + 0.18, GRAN, "xXZyY")
                A.slab(D_, [(-0.26, PH + 5.85), (-0.26, PH + 5.25), (0, PH + 5.0), (0.26, PH + 5.25), (0.26, PH + 5.85)], w, w + 0.1, CONC)
                A.ball(D_, 0, PH + 4.93, w + 0.04, 0.13, GRAN, 6, (1, 1.2, 0.7))
            else:
                V.rail(-0.67, 0.67, PH + 0.05, 0.0, 2.2, IRON, 0.13)
    A.add(D_, [(CX - 0.3, y1, SZ[1]), (CX + 0.3, y1, SZ[1]), (CX + 0.3, y1, SZ[2]), (CX - 0.3, y1, SZ[2])], GRAN, (0, 1, 0))


# ── The precinct ─────────────────────────────────────────────────────────────
PLAZA = [(-24.6, -20.6), (23.6, -20.6), (23.6, 14.0), (13.0, 14.0), (12.4, 34.6), (-24.6, 28.0)]
POOL_W = (-22.2, -8.0, -17.6, 3.6)
POOL_E = (16.2, -10.2, 21.6, 9.6)
PIT = (-12.6, 16.8, 9.0, 29.0)


def ruin(x0, x1, z0, z1, y0, y1, r):
    """A stump of an old wall, in lengths of uneven height."""
    along = (x1 - x0) > (z1 - z0)
    L = (x1 - x0) if along else (z1 - z0)
    n = max(1, round(L / 1.2))
    for i in range(n):
        a, b = i / n, (i + 1) / n
        q = (x0 + (x1 - x0) * a, x0 + (x1 - x0) * b, z0, z1) if along else (x0, x1, z0 + (z1 - z0) * a, z0 + (z1 - z0) * b)
        A.bx(M_, q[0], q[1], y0, y0 + (y1 - y0) * r.uniform(0.6, 1.1), q[2], q[3], RUB * r.uniform(0.95, 1.08), "xXzZY")


def hole(p, y):
    x0, z0, x1, z1 = p
    A.pit(M_, x0, x1, z0, z1, y, 0.0, RUB, "suelo", EARTH)
    for a, b, c, d in ((x0 - 0.4, x1 + 0.4, z0 - 0.4, z0), (x0 - 0.4, x1 + 0.4, z1, z1 + 0.4), (x0 - 0.4, x0, z0, z1), (x1, x1 + 0.4, z0, z1)):
        A.bx(D_, a, b, -0.1, 0.13, c, d, OLD * 1.04, "xXzZY")


def precinct():
    r = np.random.default_rng(8)
    ring = ccw(PLAZA)
    holes = [rect(p[0], p[2], p[1], p[3]) for p in (POOL_W, POOL_E, PIT)] + [rect(-HX, HX, -HZ, HZ)]
    A.deck("suelo", ring, 0.0, SAND, holes)
    for a, b, L in A.sides(ring):
        with A.side(a, b):
            A.rect("hormigon", -L / 2, L / 2, -2.5, 0.0, CONC * 0.95)
    for a, b, c, d in ((-HX - 1.7, HX + 1.7, -HZ - 1.7, -HZ - 0.32), (-HX - 1.7, -HX - 0.32, -HZ - 0.32, 14.0), (HX + 0.32, HX + 1.7, -HZ - 0.32, 14.0)):
        A.bx("losas", a, b, -0.05, 0.06, c, d, OLD * 1.02, "xXzZY")
    hole(POOL_W, -1.1)
    ruin(-20.9, -20.4, -6.6, 2.2, -1.1, -0.5, r)
    ruin(-19.2, -18.7, -6.6, 2.2, -1.1, -0.5, r)
    hole(POOL_E, -1.5)
    for q in ((17.2, 20.8, -4.2, -3.6), (17.2, 20.8, 2.6, 3.2), (18.4, 19.0, -9.4, 8.8)):
        ruin(*q, -1.5, -0.6, r)
    ruin(12.2, 13.0, -3.0, 7.0, 0.0, 0.45, r)
    hole(PIT, -1.7)
    for k in range(5):                                                                 # what is left of the footing of the stair
        A.bx(M_, -5.8 + k * 0.5, 5.6 - k * 0.4, -1.7, -0.3 - 0.28 * k, 16.8, 17.3 + 0.85 * (k + 1), RUB * r.uniform(0.96, 1.04), "xXzZY")
    for q in ((-11.6, 7.6, 25.6, 26.3), (-9.4, -8.7, 18.0, 25.0), (-2.4, -1.7, 26.3, 28.6), (4.2, 4.9, 26.3, 28.6), (-11.8, -7.0, 21.8, 22.4)):
        ruin(*q, -1.7, -0.6, r)
    a, b, c, d = -6.6, 7.2, 17.9, 23.9                                                  # the platform over the stair
    A.bx("hormigon", a, b, 0.12, 0.34, c, d, CONC, "xXzZyY")
    for x in np.linspace(a + 0.4, b - 0.4, 6):
        for z in np.linspace(c + 0.4, d - 0.4, 3):
            A.bx("hierro", x - 0.07, x + 0.07, -1.7, 0.12, z - 0.07, z + 0.07, IRON, "xXzZ")
    for x0, x1, z0, z1 in ((POOL_W[0], POOL_W[2], POOL_W[1], POOL_W[3]), (POOL_E[0], POOL_E[2], POOL_E[1], POOL_E[3]), (PIT[0], PIT[2], PIT[1] + 0.2, PIT[3])):
        for p, q, L in A.sides(rect(x0 - 0.55, x1 + 0.55, z0 - 0.55, z1 + 0.55)):
            if p[1] < 17.5 and q[1] < 17.5 and z0 > 15:
                continue
            with A.side(p, q):
                V.rail(-L / 2, L / 2, 0.02, 0.0, 1.0, IRON, 1.1)
    # the raised walkway of the modern precinct on three sides, on its set-back wall
    y0, y1 = 3.9, 4.7
    for x0, x1, z0, z1, inner in ((-28.2, -24.6, -22.9, 26.8, "X"), (-24.6, 23.6, -22.9, -20.4, "Z"), (23.6, 26.6, -22.9, 13.2, "x")):
        A.bx("hormigon", x0, x1, y0, y1, z0, z1, CONC, "xXzZyY")
        w = 0.25
        if inner == "X":
            A.bx("hormigon", x0, x0 + 1.4, -2.0, y0, z0, z1, CONC * 0.95, "xXzZ")
        elif inner == "x":
            A.bx("hormigon", x1 - 1.2, x1, -2.0, y0, z0, z1, CONC * 0.95, "xXzZ")
        else:
            A.bx("hormigon", x0, x1, -2.0, y0, z0, z0 + 1.0, CONC * 0.95, "xXzZ")
    for a, b in (((-24.65, 26.8), (-24.65, -20.4)), ((-24.65, -20.45), (23.65, -20.45)), ((23.65, -20.4), (23.65, 13.2))):
        L = math.dist(a, b)
        with A.side(b, a):
            V.rail(-L / 2, L / 2, y1, 0.0, 1.05, CONC * 0.7, 1.6)


def main():
    podium()
    temple()
    palace()
    gate()
    precinct()
    A.save(QID, vary=0.08, freq=0.25)


if __name__ == "__main__":
    main()
