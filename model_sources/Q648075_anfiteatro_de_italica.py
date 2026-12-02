"""
Anfiteatro de Itálica — Roman amphitheatre of Italica, Santiponce, Sevilla (Q648075) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: built under Hadrian (c. 117–138) at the north-west edge of the Nova Urbs of Italica, for about
25,000 spectators; three levels of seats (ima, media and summa cavea) divided by praecinctiones; under the arena,
a cross-shaped service pit (fossa). Abandoned with the city, robbed of its stone for centuries, excavated from the
late 19th century. Architects unknown. The model shows the ruin as it stands today. Public domain.

Measurements (see meta.json for the sources):
- Plan from OpenStreetMap relation 2095074: an ellipse fitted to the outer way 117569719 gives 157.5 × 130.5 m,
  one fitted to the arena (inner way 95151110) 70.5 × 44.3 m, long axes at 86–87° / 266–267°. Published: 160 ×
  124 m (es) / 160 × 137 m (en). The model uses 158 × 131 m and draws every ring as an offset curve of the outer
  ellipse (the arena wall 43.5 m inside the outer face: 71 × 44 m). The origin is the centre of the arena
  (37.443852, −6.046739), 1–2 m from the centre of the outer ellipse.
- The paved square and the «puerta triunfal» are at the east end of the long axis, so that end is +Z
  (heading 86.5°); +X points north (356.5°).
- The arena (PNOA orthophoto): the podium wall (3 m), the fossa: a central basin 25 × 24 m with two rows of four
  pillars and the long arm of the cross, longer to the west (to −31 m) than to the east (to +23.7 m), about
  3.6 m deep (IGN MDT05 shows the dip, smoothed).
- The cavea: the ima (6 rows) and media (12 rows) as worn concrete tiers 0.8 m deep with a praecinctio and
  balteus between them and the second praecinctio about 18 m from the arena (ring path on the orthophoto); the
  vomitoria as dark doors in the baltei. Beyond it the ruined summa cavea and the vaulted substructures: a slope
  of broken concrete crossed by radial walls, with the fallen blocks of the vaults on the south and at the ends,
  and an earth bank on the north.
- Heights: the IGN MDT05 sampled on rings of the cavea every 10° (table MDT below, metres above the arena, which
  is at about 9.8 m a.s.l. = y = 0). The rows rise as much as the terrain model says: steeper on the north (the
  top of the media cavea about 10 m above the arena, the outer rim 15.5 m) than on the south (7 m, 11–12 m), and
  the cavea is low (1–5 m) in the sectors at the two ends of the long axis, where the amphitheatre sits in the
  valley and the upper parts are gone.
- The two axial entrance galleries (4.8 m wide, open to the sky today) with ashlar side walls and piers and the
  concrete masses of the ruined vaults beside them, as on the Commons photos of the «puerta triunfal».
Colours: ochre sand of the arena, grey opus caementicium of the cavea, yellowish ashlar of the podium and the
gates, dry grass and earth on the banks.

Axes (docs/MODEL_SPEC.md): +Y up, the east gate faces +Z = heading 86.5°, +X to the north. Origin at the centre
of the arena, y = 0 on the arena. Walls go down to −4 m (the fossa to −3.6 m).

    python model_sources/Q648075_anfiteatro_de_italica.py   -> models/Q648075/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cap, walls, fbm, noise3, write_glb  # noqa: E402

rng = np.random.default_rng(648075)

# ── Colours ──────────────────────────────────────────────────────────────────
SAND = (0.84, 0.67, 0.43)
CONC = (0.64, 0.61, 0.55)           # opus caementicium of the tiers
CONC_D = (0.53, 0.50, 0.45)
RUBBLE = (0.60, 0.56, 0.49)
ASHLAR = (0.74, 0.66, 0.52)         # podium, gates
ASHLAR_D = (0.62, 0.55, 0.44)
COPING = (0.80, 0.76, 0.68)
GRASS = (0.60, 0.57, 0.38)          # dry grass
EARTH = (0.70, 0.62, 0.48)
PIT = (0.52, 0.47, 0.36)
PAVE = (0.66, 0.60, 0.52)
DARK = (0.15, 0.13, 0.11)

A, BX = 79.0, 65.5                  # semi-axes of the outer face: along z (long axis), along x
D_ARENA = 43.5                      # arena wall face, from the outer face
Y_POD = 3.0
D_POD = D_ARENA - 1.2               # podium walk
ROW_D = 0.8
N_IMA, N_MED = 6, 12
D_IMA0 = D_POD
D_P1 = D_IMA0 - N_IMA * ROW_D       # first praecinctio
D_B1, H_B1 = D_P1 - 1.0, 0.9        # balteus between ima and media
D_MED0 = D_B1
D_P2 = D_MED0 - N_MED * ROW_D       # second praecinctio (about 18 m from the arena)
D_B2, H_B2 = D_P2 - 1.4, 0.8        # balteus of the summa
D_WALL = 2.2                        # outer wall
GAL, GWT = 2.4, 1.4                 # half width of the axial galleries, thickness of their side walls
FOUND = -4.0
FOSSA_Y = -3.6

# IGN MDT05 (8 m grid of terrain.json) minus the arena level (9.8 m), on the curves d = 0, 4 … 24 m inside the
# outer face, at t = 0°, 10° … 350° (x = BX cos t to the north, z = A sin t to the east).
MDT_D = [0, 4, 8, 12, 16, 20, 24]
MDT = [
    [15.6, 15.1, 14.1, 12.5, 11.3, 9.2, 6.5, 3.2, 0.9, 0.7, 1.4, 3.9, 5.4, 7.9, 10.0, 10.3, 10.9, 11.2, 11.2, 11.5,
     11.8, 11.7, 11.8, 10.0, 6.6, 2.2, 1.3, 1.4, 2.3, 6.1, 9.4, 12.5, 13.8, 15.2, 15.8, 15.7],
    [15.4, 14.9, 13.3, 11.8, 11.1, 9.0, 6.3, 3.2, 0.7, 0.5, 1.7, 4.6, 5.5, 8.7, 10.7, 10.9, 11.2, 11.2, 11.0, 11.6,
     12.0, 11.7, 12.0, 9.6, 6.5, 2.2, 1.2, 1.8, 3.7, 6.2, 8.3, 12.0, 13.5, 14.8, 15.4, 15.3],
    [15.2, 14.6, 12.7, 11.5, 11.1, 9.2, 6.4, 3.5, 0.5, 0.3, 1.9, 4.5, 5.3, 9.5, 11.1, 11.0, 11.0, 11.2, 10.8, 11.7,
     11.9, 11.0, 11.7, 9.5, 6.5, 2.5, 1.2, 2.1, 4.5, 6.0, 7.6, 12.1, 13.2, 14.4, 15.0, 14.8],
    [14.8, 14.0, 12.1, 11.2, 11.3, 8.9, 6.2, 3.1, 0.4, 0.3, 1.8, 4.4, 5.6, 9.1, 10.5, 10.4, 10.6, 11.0, 10.0, 10.5,
     10.5, 10.2, 11.1, 9.5, 6.1, 2.6, 1.2, 2.3, 4.5, 5.9, 8.9, 12.1, 13.0, 13.8, 14.7, 14.0],
    [14.1, 13.3, 11.2, 10.5, 11.2, 8.2, 5.7, 2.3, 0.3, 0.3, 1.8, 4.2, 5.7, 7.9, 9.7, 10.0, 9.6, 10.7, 9.0, 8.8,
     8.9, 9.3, 10.3, 9.1, 5.9, 2.3, 1.2, 2.3, 4.1, 6.2, 10.1, 11.7, 12.7, 13.1, 13.1, 13.2],
    [12.5, 12.0, 9.8, 9.5, 9.9, 7.8, 5.2, 1.5, 0.3, 0.3, 1.7, 4.0, 5.4, 6.7, 8.9, 9.1, 8.4, 9.4, 8.2, 7.9,
     8.0, 8.3, 8.9, 7.9, 5.8, 1.8, 1.1, 1.7, 3.0, 5.7, 9.2, 11.1, 12.0, 11.9, 11.0, 12.0],
    [10.5, 10.2, 8.4, 8.4, 8.4, 7.3, 4.4, 1.0, 0.3, 0.3, 1.5, 3.8, 5.1, 5.6, 7.3, 7.7, 7.8, 8.1, 7.6, 7.4,
     7.2, 7.7, 7.8, 6.3, 5.0, 1.4, 1.1, 1.2, 2.1, 4.2, 7.4, 9.4, 10.4, 10.2, 9.6, 10.7],
]


def mdt(t, d):
    """The table above, bilinear, periodic in t; d clamped to 0–24 m."""
    f = (math.degrees(t) % 360.0) / 10.0
    i0 = int(f) % 36
    a = f - int(f)
    dd = min(max(d, 0.0), 24.0) / 4.0
    j0 = min(int(dd), 5)
    b = dd - j0

    def row(j):
        return MDT[j][i0] * (1 - a) + MDT[j][(i0 + 1) % 36] * a
    return row(j0) * (1 - b) + row(j0 + 1) * b


def smooth_t(fn, t, w=math.radians(8)):
    return (fn(t - w) + 2 * fn(t) + fn(t + w)) / 4


def top_media(t):
    """Top of the media cavea (the second praecinctio) above the arena."""
    return min(max(smooth_t(lambda s: mdt(s, 24.0), t) - 0.2, 4.4), 10.4)


def rise(t):
    """Rise of one row of seats at world parameter t."""
    return max((top_media(t) - Y_POD - H_B1) / (N_IMA + N_MED), 0.03)


def ruin_h(t, d):
    """Top of the ruined summa cavea and substructures, d metres in from the outer face (t world)."""
    h = max(smooth_t(lambda s: mdt(s, d), t), 0.6)
    yb = top_media(t) + H_B2
    w = min(max((d - (D_B2 - 7.0)) / 7.0, 0.0), 1.0)
    w = w * w * (3 - 2 * w)
    return h * (1 - w) + yb * w


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def two(m):
    """The mesh and its back faces (a wall seen from both sides)."""
    b = m.copy(); b.f = b.f[:, ::-1]
    return merge([m, b])


def tint(m, amp=0.08, freq=0.35, seed=0):
    k = 1 + amp * (2 * fbm(m.v, freq, seed, 2) - 1)
    m.c = np.clip(m.c * k[:, None], 0, 1)
    return m


def obox(cx, cz, along, across, y0, y1, tx, tz, c):
    """A box centred on (cx, cz), `along` metres along the direction (tx, tz), `across` across it."""
    m = box(along, y1 - y0, across, c).T(0, y0, 0)
    m.R(0, math.atan2(-tz, tx), 0)
    return m.T(cx, 0, cz)


# ── The ellipse and its offset curves ───────────────────────────────────────
def curve(t, d):
    """Point d metres inside the outer face at parameter t (x = BX cos t, z = A sin t)."""
    nx, nz = A * math.cos(t), BX * math.sin(t)
    ln = math.hypot(nx, nz)
    return BX * math.cos(t) - d * nx / ln, A * math.sin(t) - d * nz / ln


def tangent(t):
    tx, tz = -BX * math.sin(t), A * math.cos(t)
    ln = math.hypot(tx, tz)
    return tx / ln, tz / ln


def t_edge(d, half=GAL + GWT):
    """Parameter where the curve d meets x = half (the outer face of a gallery side wall), 0 < t < π/2."""
    lo, hi = 0.0, math.pi / 2
    for _ in range(50):
        m = (lo + hi) / 2
        if curve(m, d)[0] > half:
            lo = m
        else:
            hi = m
    return lo


def tu(d, u):
    """u ∈ [0, 1] along the +x half, from the west gallery (u = 0, z < 0) to the east one (u = 1)."""
    te = t_edge(d)
    return -te + u * 2 * te


def tw(t, side):
    """World parameter of a point built in the +x half (side −1 is mirrored to −x afterwards)."""
    return t if side > 0 else math.pi - t


def _y(y, d, u):
    return y(d, u) if callable(y) else y


def strip(d0, d1, y, c, n=64, u0=0.0, u1=1.0):
    """A band between the curves d0 and d1 at height y (a number or y(d, u))."""
    us = np.linspace(u0, u1, n + 1)
    V = []
    for d in (d0, d1):
        for u in us:
            x, z = curve(tu(d, u), d)
            V.append((x, _y(y, d, u), z))
    F = []
    for i in range(n):
        F += [(i, n + 2 + i, i + 1), (i, n + 1 + i, n + 2 + i)]
    return Mesh(V, F, c)


def riser(d, y0, y1, c, n=64, u0=0.0, u1=1.0):
    """A vertical face on the curve d, facing the arena, from y0 to y1 (numbers or y(d, u))."""
    us = np.linspace(u0, u1, n + 1)
    V = []
    for y in (y0, y1):
        for u in us:
            x, z = curve(tu(d, u), d)
            V.append((x, _y(y, d, u), z))
    F = []
    for i in range(n):
        F += [(i, i + 1, n + 2 + i), (i, n + 2 + i, n + 1 + i)]
    return Mesh(V, F, c)


def door(d, t, w, y0, y1):
    """A dark doorway on the face of a riser at depth d (facing the arena)."""
    x, z = curve(t, d + 0.03)
    tx, tz = tangent(t)
    return obox(x, z, w, 0.06, y0, y1, tx, tz, DARK)


# ── Arena and fossa ──────────────────────────────────────────────────────────
FOSSA = [(-11.7, -12.4), (-4.6, -12.4), (-4.6, -31.0), (1.85, -31.0), (1.85, -12.4), (12.4, -12.4),
         (12.4, 12.6), (4.6, 12.6), (4.6, 23.7), (-0.9, 23.7), (-0.9, 12.6), (-11.7, 12.6)]


def arena():
    ms = []
    n = 120
    ring = [curve(2 * math.pi * k / n, D_ARENA - 0.3) for k in range(n)]
    ms.append(cap(ring, 0.0, SAND, holes=[FOSSA]))
    ms.append(tint(walls(FOSSA, FOSSA_Y, 0.0, ASHLAR_D, hole=True), 0.12, 0.5, 2))
    ms.append(tint(cap(FOSSA, FOSSA_Y, PIT), 0.12, 0.3, 3))
    # a low parapet of the old walls round the central basin, broken in places
    for (x0, x1, z0, z1) in ((-11.7, 12.4, -12.4, -11.8), (-11.7, 12.4, 12.0, 12.6),
                             (-11.7, -11.1, -12.4, 12.6), (11.8, 12.4, -12.4, 12.6)):
        nseg = 6
        for k in range(nseg):
            if rng.random() < 0.25:
                continue
            if x1 - x0 > z1 - z0:
                a, b = x0 + (x1 - x0) * k / nseg, x0 + (x1 - x0) * (k + 1) / nseg
                ms.append(B(a, b, 0.0, rng.uniform(0.3, 1.1), z0, z1, ASHLAR_D))
            else:
                a, b = z0 + (z1 - z0) * k / nseg, z0 + (z1 - z0) * (k + 1) / nseg
                ms.append(B(x0, x1, 0.0, rng.uniform(0.3, 1.1), a, b, ASHLAR_D))
    # the two rows of four pillars in the basin
    for x in (2.6, -2.0):
        for z in (-7.6, -3.9, 0.7, 4.8):
            ms.append(B(x - 0.7, x + 0.7, FOSSA_Y, rng.uniform(0.2, 0.9), z - 0.7, z + 0.7, ASHLAR))
    # cross walls of the long arm (stubs of the side rooms)
    for z in (-24.0, -18.0, 17.5):
        x0, x1 = (-4.6, 1.85) if z < 0 else (-0.9, 4.6)
        ms.append(B(x0, x1, FOSSA_Y, -0.6, z - 0.3, z + 0.3, ASHLAR_D))
    return merge(ms)


# ── Podium, ima and media cavea, ruined summa (one half; mirrored) ──────────
ROUGH = {1: [(0.02, 0.10), (0.88, 0.96)], -1: [(0.0, 0.12), (0.42, 0.50), (0.88, 0.97)]}


def half_cavea(side):
    """The +x half (north); side = −1 builds the south half in +x, mirrored afterwards."""
    seat, stone, light, dark, ruin = [], [], [], [], []

    def r_at(d, u):
        return rise(tw(tu(d, u), side))

    # podium wall and its walk
    stone.append(riser(D_ARENA, FOUND, Y_POD, ASHLAR, 96))
    light.append(strip(D_ARENA + 0.05, D_ARENA - 0.5, Y_POD + 0.2, COPING, 96))
    light.append(riser(D_ARENA + 0.05, Y_POD, Y_POD + 0.2, COPING, 96))
    stone.append(strip(D_ARENA - 0.5, D_POD, Y_POD, CONC_D, 96))
    for u in (0.08, 0.3, 0.5, 0.7, 0.92):                           # doors of the podium
        dark.append(door(D_ARENA, tu(D_ARENA, u), 1.6, 0.0, 2.3))
    rough = ROUGH[side]

    def tiers(d_start, base, nrows, seed):
        """Rows from depth d_start; base(d, u) = height of the first tread's foot."""
        for k in range(nrows):
            d0 = d_start - k * ROW_D
            for j in range(16):
                u0, u1 = j / 16, (j + 1) / 16
                um = (u0 + u1) / 2
                r_mid = r_at(d0, um)
                is_rough = any(a <= um <= b for a, b in rough) or r_mid < 0.15
                jit = (k * 7 + j * 3 + seed) % 5
                dy = (-0.15 * jit / 4) if not is_rough else -0.2 - 0.25 * (jit / 4)
                c = CONC if not is_rough else RUBBLE

                def ytop(d, u, k=k, dy=dy):
                    r = r_at(d, u)
                    return base(d, u) + (k + 1) * r + dy * min(1.0, r / 0.3)

                def yfoot(d, u, k=k):
                    return base(d, u) + k * r_at(d, u) - 0.2
                seat.append(riser(d0, yfoot, ytop, c, 4, u0, u1))
                seat.append(strip(d0, d0 - ROW_D, ytop, c, 4, u0, u1))

    def base_ima(d, u):
        return Y_POD

    def y_p1(d, u):
        return Y_POD + N_IMA * r_at(d, u)

    def y_b1(d, u):
        return y_p1(d, u) + H_B1

    def y_p2(d, u):
        return y_b1(d, u) + N_MED * r_at(d, u)

    def y_b2(d, u):
        return y_p2(d, u) + H_B2

    tiers(D_IMA0, base_ima, N_IMA, 1)
    seat.append(strip(D_P1, D_B1, y_p1, CONC_D, 64))
    stone.append(riser(D_B1, lambda d, u: y_p1(d, u) - 0.2, y_b1, CONC_D, 64))
    for u in (0.2, 0.4, 0.6, 0.8):                                  # vomitoria of the ima cavea
        dark.append(door(D_B1, tu(D_B1, u), 1.4, y_p1(D_B1, u), y_b1(D_B1, u) - 0.05))
    tiers(D_MED0, y_b1, N_MED, 3)
    seat.append(strip(D_P2, D_B2, y_p2, EARTH, 64))
    for j in range(16):                                             # balteus of the summa, broken top
        u0, u1 = j / 16, (j + 1) / 16
        cut = 0.0 if rng.random() < 0.6 else rng.uniform(0.2, 0.5)
        stone.append(riser(D_B2, lambda d, u: y_p2(d, u) - 0.2, lambda d, u, c=cut: y_b2(d, u) - c,
                           CONC_D, 4, u0, u1))
    for k in range(7):                                              # vomitoria of the media cavea
        u = (k + 0.5) / 7
        if r_at(D_B2, u) > 0.15:
            dark.append(door(D_B2, tu(D_B2, u), 1.6, y_p2(D_B2, u), y_b2(D_B2, u) - 0.2))

    # the ruined summa cavea and the vaulted substructures: a rubble slope
    n, nd = 96, 12
    us = np.linspace(0, 1, n + 1)
    ds = np.linspace(D_B2, 0.0, nd + 1)
    V, C = [], []
    for d in ds:
        for u in us:
            t = tu(d, u)
            x, z = curve(t, d)
            h = ruin_h(tw(t, side), d)
            bank = h > 13 and d < 9
            if d < D_B2 - 0.1:
                h += (0.25 if bank else 0.8) * (noise3(np.array([[x, 0.0, z]]), 0.16, 5 + side)[0] - 0.45)
            V.append((x, h, z))
            g = noise3(np.array([[x, 1.0, z]]), 0.10, 9 + side)[0]
            if bank:
                C.append(EARTH if g > 0.45 else GRASS)
            else:
                C.append(RUBBLE if g > 0.55 else (CONC_D if g > 0.38 else (GRASS if g > 0.28 else EARTH)))
    W, F = n + 1, []
    for j in range(nd):
        for i in range(n):
            a = j * W + i
            F += [(a, a + 1, a + W), (a + 1, a + W + 1, a + W)]
    ruin.append(Mesh(V, F, np.array(C)))

    # radial walls of the substructures (pairs flanking the passages), standing in parts
    NR = 18
    for k in range(1, NR):
        u = k / NR
        if rng.random() < 0.2:
            continue
        for o in (-1.9, 1.9):
            d_in = D_B2 - 0.3
            d_out = 0.5 if rng.random() < 0.5 else rng.uniform(4, 12)
            segs = 4
            for s in range(segs):
                if rng.random() < 0.15:
                    continue
                da = d_out + (d_in - d_out) * s / segs
                db = d_out + (d_in - d_out) * (s + 1) / segs
                dm = (da + db) / 2
                t = tu(dm, u)
                tx, tz = tangent(t)
                xa, za = curve(t, da)
                xb, zb = curve(t, db)
                cx, cz = (xa + xb) / 2 + tx * o, (za + zb) / 2 + tz * o
                rx, rz = xb - xa, zb - za
                ln = math.hypot(rx, rz)
                h = ruin_h(tw(t, side), dm)
                top = h + rng.uniform(0.2, 1.3) * (1.8 if h < 6 else 1.0)
                stone.append(obox(cx, cz, ln + 0.1, 1.1, h - 3.0, top, rx / ln, rz / ln, CONC_D))
    # ring walls of the outer ambulatories where the ruin is low (the ends of the long axis)
    for d_ring in (2.6, 9.0, 15.0):
        for j in range(40):
            u0, u1 = j / 40, (j + 1) / 40
            t = tu(d_ring, (u0 + u1) / 2)
            h = ruin_h(tw(t, side), d_ring)
            if h > 8.0 or rng.random() < 0.3:
                continue
            top = h + rng.uniform(1.0, 3.0)
            stone.append(merge([two(riser(d_ring - 0.5, h - 2.5, top, CONC_D, 2, u0, u1)),
                                two(riser(d_ring + 0.5, h - 2.5, top, CONC_D, 2, u0, u1)),
                                strip(d_ring - 0.5, d_ring + 0.5, top, CONC, 2, u0, u1)]))
    # the outer wall, standing only in parts
    for j in range(48):
        u0, u1 = j / 48, (j + 1) / 48
        t = tu(0.0, (u0 + u1) / 2)
        h = ruin_h(tw(t, side), 0.0)
        top = h + (rng.uniform(0.2, 0.7) if h > 9 else rng.uniform(0.8, 3.5))
        stone.append(two(riser(0.0, FOUND, top, ASHLAR_D, 3, u0, u1)))
        stone.append(strip(0.0, D_WALL, top, CONC, 3, u0, u1))
        stone.append(riser(D_WALL, h - 1.0, top, ASHLAR_D, 3, u0, u1))
    # fallen blocks of the vaults and the upper cavea (more on the south and at the ends)
    nb = 22 if side > 0 else 40
    for _ in range(nb):
        for _try in range(10):
            u = rng.uniform(0.03, 0.97)
            d = rng.uniform(2.0, D_B2 - 1.5)
            t = tu(d, u)
            w_end = abs(math.sin(t)) ** 2
            if rng.random() < (0.3 + 0.7 * w_end if side > 0 else 0.6 + 0.4 * w_end):
                break
        x, z = curve(t, d)
        h = ruin_h(tw(t, side), d)
        if h > 13:
            continue
        L, Wd, Hh = rng.uniform(2.0, 5.5), rng.uniform(1.8, 3.5), rng.uniform(1.2, 3.0)
        m = box(L, Hh, Wd, CONC if rng.random() < 0.5 else RUBBLE, bottom=False)
        m.R(rng.uniform(-0.35, 0.35), rng.uniform(0, math.pi), rng.uniform(-0.35, 0.35))
        m.T(x, h + Hh * 0.15, z)
        ruin.append(m)
    return merge([tint(merge(seat), 0.08, 0.35, 11 + side), tint(merge(stone), 0.1, 0.3, 12 + side),
                  merge(light), merge(dark), tint(merge(ruin), 0.07, 0.25, 13 + side)])


# ── Axial galleries ──────────────────────────────────────────────────────────
def cavea_h(d, t):
    """Height of the seats / ruin beside the galleries at depth d (t = world parameter)."""
    r = rise(t)
    if d > D_POD:
        return Y_POD + 0.2
    if d > D_P1:
        return Y_POD + (D_IMA0 - d) / ROW_D * r
    if d > D_B1:
        return Y_POD + N_IMA * r + H_B1
    if d > D_P2:
        return Y_POD + H_B1 + (N_IMA + (D_MED0 - d) / ROW_D) * r
    if d > D_B2:
        return top_media(t) + H_B2
    return ruin_h(t, d)


def gallery(end):
    """end = +1: the east gate (+z), −1: the west gate."""
    ms, ash, conc = [], [], []
    y_out = 0.8 if end > 0 else 1.4
    nd = 22
    ds = np.linspace(D_ARENA, 0.0, nd + 1)
    t_axis = end * math.pi / 2
    for i in range(nd):
        da, db = ds[i], ds[i + 1]
        dm = (da + db) / 2
        za, zb = curve(t_axis, da)[1], curve(t_axis, db)[1]
        z0, z1 = sorted((za, zb))
        for sx in (1, -1):
            tW = t_axis if sx > 0 else (math.pi - t_axis)
            h = max(cavea_h(dm, tW) + 0.5, 3.8 + 0.3 * math.sin(i * 1.3 + sx))
            x0, x1 = sorted((sx * GAL, sx * (GAL + GWT)))
            ash.append(B(x0, x1, FOUND, min(h, 4.2), z0, z1, ASHLAR))
            if h > 4.2:
                conc.append(B(x0, x1, 4.2, h, z0, z1, CONC_D))
    # paved ramp
    za, zb = curve(t_axis, D_ARENA)[1], curve(t_axis, 0.0)[1]
    V = [(-GAL, 0.0, za), (GAL, 0.0, za), (GAL, y_out, zb), (-GAL, y_out, zb)]
    f = [(0, 2, 1), (0, 3, 2)] if end > 0 else [(0, 1, 2), (0, 2, 3)]
    ms.append(Mesh(V, f, PAVE))
    # the ashlar piers of the gate and the great concrete masses of the fallen vaults beside it
    for sx in (1, -1):
        for k, dd in enumerate((1.2, 5.5, 10.0)):
            z = curve(t_axis, dd)[1]
            x0, x1 = sorted((sx * (GAL - 0.25), sx * (GAL + GWT + 0.4)))
            ash.append(B(x0, x1, y_out - 0.2, 4.4 + 0.3 * k, z - 0.8, z + 0.8, COPING))
        for dd in (4.0, 9.0, 14.0):
            z = curve(t_axis, dd)[1]
            L, Wd, Hh = rng.uniform(4, 6.5), rng.uniform(3, 4.5), rng.uniform(4.0, 6.5)
            m = box(Wd, Hh, L, CONC if rng.random() < 0.5 else RUBBLE)
            m.R(rng.uniform(-0.2, 0.2), rng.uniform(-0.4, 0.4), sx * rng.uniform(0.0, 0.25))
            m.T(sx * (GAL + GWT + Wd / 2 + 0.2), 2.5, z)
            conc.append(m)
    return merge([merge(ms), tint(merge(ash), 0.08, 0.5, 21 + end), tint(merge(conc), 0.1, 0.3, 23 + end)])


def main():
    out = ROOT / "models" / "Q648075"
    out.mkdir(parents=True, exist_ok=True)
    m = merge([arena(), half_cavea(1), mirror_x(half_cavea(-1)), gallery(1), gallery(-1)])
    tris, size = write_glb(out / "model.glb", [("anfiteatro_de_italica", m)], roughness=0.93)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
