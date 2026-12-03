"""
Angkor Thom (Q223665), Siem Reap, Cambodia — the South Gate of the city, its causeway across the moat and the city
wall on both sides, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Angkor Thom, the walled capital of King Jayavarman VII (died c. 1218), late 12th – early 13th
century, Bayon style; the face towers of the gates are a later addition of the same reign. The builders are not
known. Public domain.

The Wikidata item covers the whole city (3 × 3 km); this model is the part a pilot recognises: the South Gate.
The Bayon, 1.5 km north inside the city, is a model of its own (Q654024) and is not drawn here.

What is modelled:
- The gopura of the South Gate (OSM way 471873115): the central body with the 3.5 × 7 m passage
  under a corbelled pointed vault and its pointed door frames, the side wings with their corbelled roofs, and the
  23 m face tower: the central tower with two great faces looking south and north and the two side turrets with
  faces looking east and west (the four directions), every face built as simple geometry — diadem, brows, eyes,
  nose, lips, ears — and a stepped lotus-bud top on each tower.
- The three-headed elephants (Airavata) at both sides of the passage, on the outer and the inner face: the heads
  coming out of the wings, the trunks reaching down to the plinth like columns, Indra on top.
- The causeway across the moat (OSM way 995497132, 16 m wide, 101 m long) on its laterite retaining walls, with
  54 gods (devas, conical crowns) on the west and 54 demons (asuras, round helmets) on the east, kneeling in a row
  and holding the body of a giant naga, whose nine-headed hood rises at the outer end of each row and whose tail
  rises at the gate.
- The moat: only its banks (laterite steps); the water is drawn by the game. The berm in front of the wall and
  the lawn before the gate, and the outer bank across the moat with its grass slope.
- The laterite city wall (8 m with its parapet) for 375 m on each side of the gate, the earth embankment that
  buttresses it on the inside, the road cut through it behind the gate, and trees on the embankment.
- Not modelled: the reliefs, the carvings and the faces' features beyond a few volumes, the wooden door frame,
  the rest of the 12 km of wall, the corner shrines, the other gates, the Bayon.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap — the gate (way 471873115: central body 10.8 × 14.4 m, wings 8.8 × 6.2 m, 28.4 m in all),
  the causeway (way 995497132 and its walls 995497133/4: from z = 12.9 to 114.1, 15.4–16 m wide), the city wall
  (ways 476283317 and 476283318, laterite, height 7 m), the moat (ways 19727850 and 19835348: water from about 5 m
  in front of the wall, 13 m in front of the gate, to 114 m out).
- Heights: Wikipedia — the towers 23 m, the walls 8 m, the passages 3.5 × 7 m. From photographs scaled by the
  3.5 m passage (Commons, see meta.json): wings 6.6 m to the eaves and 9 m to the ridge, the central body 10.5 m,
  the faces about 3–3.4 m tall between 12 and 15.5 m, the side turrets 19 m, the figures of the causeway about
  2.3 m, the naga hoods 4.5 m, the moat banks 2.2 m above the water.
- Water: in the game the ground inside the footprint is levelled flat and the moat's water is drawn on it, so
  y = 0 is the water and every land surface of the model (berm, causeway, gate, outer bank) is raised by
  G = 2.2 m, about what the banks stand above the water in the photographs; the embankment, the road behind the
  gate and the outer bank slope back down to y = 0 at the edge of the model.

Axes (docs/MODEL_SPEC.md): +Y up, the outer (south) front of the gate faces +Z (heading 179.4°, from the city wall
and the causeway in OSM), +X points east. Origin at the centre of the gate (OSM way 471873115).

    python model_sources/Q223665_angkor_thom_south_gate.py   -> models/Q223665/model.glb (+ triangles, footprint)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, cap, extrude, triangulate, fbm, sstep, crumple, noise3, write_glb  # noqa: E402

rng = np.random.default_rng(223665)
HEADING = 179.4

# ── Colours ─────────────────────────────────────────────────────────────
SAND = (0.52, 0.50, 0.45)              # grey Bayon sandstone
SAND_L = (0.63, 0.60, 0.53)            # sunlit ledges
SAND_F = (0.66, 0.61, 0.52)            # the faces, a little warmer
SAND_D = (0.26, 0.25, 0.23)            # openings, eyes, shadows
ROOF = (0.47, 0.46, 0.42)
LAT = (0.58, 0.38, 0.26)               # laterite
LAT_D = (0.47, 0.31, 0.22)
LAWN = (0.43, 0.54, 0.27)
LAWN_D = (0.33, 0.42, 0.21)
EARTH = (0.60, 0.47, 0.34)             # red earth of the road and the paths
ROAD = (0.58, 0.52, 0.43)
TREES = [(0.18, 0.33, 0.15), (0.22, 0.38, 0.17), (0.16, 0.29, 0.14), (0.26, 0.41, 0.19), (0.20, 0.35, 0.13)]

G = 2.2                                 # land above the moat's water (y = 0), see the docstring
XW = 390.0                              # the wall is modelled from the gate to ±XW
XL = 415.0                              # the berm and the embankment slope down to y = 0 at ±XL
NZ, NZ_G, NX_G = 5.5, 13.0, 26.0        # north edge of the water: 5.5 m out, 13 m in front of the gate (|x| < 26)
SZ = 114.0                              # south edge of the water
CW = 8.0                                # half-width of the causeway
STEP_D = 3.3                            # depth of the stepped laterite bank


# ── Helpers ─────────────────────────────────────────────────────────────
def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    a = sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))
    return P if a > 0 else P[::-1]


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def mirror_z(m):
    n = m.copy(); n.v[:, 2] *= -1; n.f = n.f[:, ::-1]; return n


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def frustum(ax, az, y0, bx, bz, y1, c):
    lo = [(-ax, y0, -az), (ax, y0, -az), (ax, y0, az), (-ax, y0, az)]
    hi = [(-bx, y1, -bz), (bx, y1, -bz), (bx, y1, bz), (-bx, y1, bz)]
    F = []
    for i in range(4):
        j = (i + 1) % 4
        F += [(i, 4 + j, j), (i, 4 + i, 4 + j)]
    if bx > 0 and bz > 0:
        F += [(4, 6, 5), (4, 7, 6)]
    return Mesh(lo + hi, F, c)


def cross_ring(cx, cz, lx, lz, wx, wz):
    P = [(wx, lz), (-wx, lz), (-wx, wz), (-lx, wz), (-lx, -wz), (-wx, -wz), (-wx, -lz), (wx, -lz), (wx, -wz),
         (lx, -wz), (lx, wz), (wx, wz)]
    return ccw([(cx + x, cz + z) for x, z in P])


def redent(cx, cz, hx, r, hz=None):
    hz = hx if hz is None else hz
    return cross_ring(cx, cz, hx, hz, hx - r, hz - r)


def loft(r0, y0, r1, y1, c, top=False):
    r0, r1 = ccw(r0), ccw(r1)
    n = len(r0)
    v, f = [], []
    for i in range(n):
        j = (i + 1) % n
        o = len(v)
        v += [(r0[i][0], y0, r0[i][1]), (r0[j][0], y0, r0[j][1]), (r1[j][0], y1, r1[j][1]), (r1[i][0], y1, r1[i][1])]
        f += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    ms = [Mesh(v, f, c)]
    if top:
        ms.append(cap(r1, y1, c))
    return merge(ms)


def run(p0, p1, prof, c, seg=8.0, caps=True):
    """A prism along p0 → p1 (x, z) with the closed profile prof = [(u, y)] (u to the left of the direction), cut
    every `seg` metres; faces turned outwards (the same helper as Q43473 Angkor Wat)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    t = (p1 - p0) / L
    nrm = np.array([-t[1], t[0]])
    prof = [tuple(map(float, q)) for q in prof]
    m = len(prof)
    k = max(1, int(math.ceil(L / seg)))
    uc = sum(q[0] for q in prof) / m; yc = sum(q[1] for q in prof) / m
    v, f = [], []
    for s in range(k + 1):
        base = p0 + t * (L * s / k)
        for u, y in prof:
            p = base + nrm * u
            v.append((p[0], y, p[1]))
    for s in range(k):
        for i in range(m):
            j = (i + 1) % m
            a, b, c2, d = s * m + i, s * m + j, (s + 1) * m + j, (s + 1) * m + i
            f += [(a, b, c2), (a, c2, d)]
    V = np.array(v); F = np.array(f)
    A, Bv, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(Bv - A, C - A)
    cen = (A + Bv + C) / 3
    sc = (cen[:, [0, 2]] - p0) @ t
    ref = np.stack([p0[0] + t[0] * sc + nrm[0] * uc, np.full(len(sc), yc), p0[1] + t[1] * sc + nrm[1] * uc], 1)
    flip = np.einsum("ij,ij->i", fn, cen - ref) < 0
    F[flip] = F[flip][:, ::-1]
    ms = [Mesh(V, F, c)]
    if caps:
        pts, tr = triangulate(prof)
        for s, sgn in ((0, -1), (k, 1)):
            base = p0 + t * (L * s / k)
            P = np.array([(base[0] + nrm[0] * u, y, base[1] + nrm[1] * u) for u, y in pts])
            tr2 = tr.copy()
            a, b, c2 = P[tr2[:, 0]], P[tr2[:, 1]], P[tr2[:, 2]]
            n2 = np.cross(b - a, c2 - a)
            fl = (n2[:, [0, 2]] @ t) * sgn < 0
            tr2[fl] = tr2[fl][:, ::-1]
            ms.append(Mesh(P, tr2, c))
    return merge(ms)


def roof_prof(w, eave, ridge, over=0.45):
    h = ridge - eave
    a = w / 2 + over
    return [(-a, eave), (a, eave), (a, eave + 0.22), (a * 0.72, eave + 0.55 * h), (a * 0.40, eave + 0.86 * h),
            (0.0, ridge), (-a * 0.40, eave + 0.86 * h), (-a * 0.72, eave + 0.55 * h), (-a, eave + 0.22)]


def bud(t):
    t = np.clip(t, 0, 1)
    return (1 - t ** 2.1) ** 0.6 * (1 + 0.10 * np.sin(math.pi * t))


def prasat(cx, cz, y0, y1, w0, ntier=6, c=SAND, finial=True):
    """A Khmer tower top (the builder of Q43473 Angkor Wat): tiers of a redented plan along a lotus-bud profile,
    antefixes on every ledge, a lotus finial."""
    ms = []
    H = y1 - y0
    body = 0.9 * H
    for i in range(ntier):
        t0, t1 = i / ntier, (i + 0.72) / ntier
        wa, wb = w0 * bud(t0), w0 * bud(t1) * 0.96
        ya, yb = y0 + body * t0, y0 + body * t1
        yc = y0 + body * (i + 1) / ntier
        ms.append(loft(redent(cx, cz, wa, wa * 0.24), ya, redent(cx, cz, wb, wb * 0.24), yb, c))
        wl = wb * 1.04
        ms.append(loft(redent(cx, cz, wl, wl * 0.24), yb, redent(cx, cz, wl, wl * 0.24), yc, SAND_L if i % 2 else c,
                       top=True))
        a = wl * 0.92
        hh = (yc - yb) * 1.9 + 0.25
        for px, pz in ((a, a), (-a, a), (a, -a), (-a, -a), (0, wl), (0, -wl), (wl, 0), (-wl, 0)):
            r = max(0.15, wl * 0.11)
            ms.append(cyl(r, 0.0, hh, c, seg=4, caps=False).R(0, math.pi / 4, 0).T(cx + px, yc, cz + pz))
    if finial:
        wt = w0 * bud(0.97)
        ms.append(lathe([(wt * 0.9, y0 + body), (wt * 1.05, y0 + body + 0.3 * (H - body)),
                         (wt * 0.5, y0 + body + 0.7 * (H - body)), (0.05, y1)], SAND_L, seg=8).T(cx, 0, cz))
    return ms


def oriented(ms, nrm, cx, cy, cz):
    """Pieces built facing +z (a = x along the face, y up, z out of it) turned to face nrm and moved to (cx, cy, cz)."""
    ry = {"+z": 0.0, "-z": math.pi, "+x": math.pi / 2, "-x": -math.pi / 2}[nrm]
    return [m.R(0, ry, 0).T(cx, cy, cz) for m in ms]


# ── The gate ────────────────────────────────────────────────────────────
def face(W, H, c=SAND_F):
    """A great face of the Bayon kind, facing +z, its foot (chin) at y = 0 and its back on z = 0: a slightly
    rounded mass, the diadem, brows, half-closed eyes, a broad nose, full lips, long ears."""
    ms = []
    ms.append(frustum(W * 0.40, 0.30, 0.0, W * 0.50, 0.30, H * 0.45, c).T(0, 0, 0.30))       # chin and cheeks
    ms.append(B(-W * 0.50, W * 0.50, H * 0.45, H * 0.92, 0.0, 0.62, c))                     # forehead and eyes
    ms.append(B(-W * 0.42, W * 0.42, H * 0.92, H * 1.0, 0.0, 0.50, c))
    for s in (-1, 1):
        ms.append(B(s * W * 0.40 - 0.24 * s - 0.12, s * W * 0.40 - 0.24 * s + 0.12, H * 0.66, H * 0.71, 0.55, 0.78, SAND_L)
                  .R(0, 0, s * 0.10).T(0, 0, 0))                                             # brows (slightly raised)
        ms.append(B(s * W * 0.22 - W * 0.10, s * W * 0.22 + W * 0.10, H * 0.58, H * 0.625, 0.60, 0.66, SAND_D))   # eyes
        ms.append(B(s * W * 0.22 - W * 0.11, s * W * 0.22 + W * 0.11, H * 0.625, H * 0.66, 0.60, 0.72, c))        # lids
        ms.append(B(s * (W * 0.50 + 0.18) - 0.18, s * (W * 0.50 + 0.18) + 0.18, H * 0.22, H * 0.74, 0.05, 0.40, c))  # ears
    ms.append(frustum(0.30, 0.22, 0.0, 0.11, 0.06, H * 0.27, c).T(0, H * 0.36, 0.78))          # nose
    ms.append(B(-0.33, 0.33, H * 0.34, H * 0.40, 0.62, 0.95, c))                               # nostrils
    ms.append(B(-W * 0.17, W * 0.17, H * 0.18, H * 0.30, 0.55, 0.80, c))                       # lips
    ms.append(B(-W * 0.15, W * 0.15, H * 0.235, H * 0.25, 0.80, 0.83, SAND_D))                 # the smile
    # the diadem: a band and its pointed flowers
    ms.append(B(-W * 0.54, W * 0.54, H * 1.0, H * 1.0 + 0.40, 0.0, 0.62, SAND_L))
    for k in range(5):
        x = (k - 2) * W * 0.24
        ms.append(cyl(0.22, 0.0, 0.55, SAND_L, seg=4, caps=False).R(0, math.pi / 4, 0).T(x, H * 1.0 + 0.40, 0.42))
    return ms


def elephant(cx, sz):
    """The three-headed elephant on the face of a wing (outer face sz = +1, inner -1), centred at x = cx."""
    ms = []
    zf = 3.1
    ms.append(B(cx - 2.1, cx + 2.1, 3.9, 6.5, zf - 0.2, zf + 1.9, SAND))                    # the mass of the heads
    for dx in (-1.4, 0.0, 1.4):
        ms.append(frustum(0.50, 0.42, 0.0, 0.62, 0.55, 1.55, SAND).T(cx + dx, 4.55, zf + 2.05))      # the heads
        ms.append(B(cx + dx - 0.55, cx + dx + 0.55, 5.85, 6.25, zf + 1.4, zf + 2.55, SAND_L))       # their caps
        ms.append(tube([(cx + dx, 4.9, zf + 2.45), (cx + dx, 3.4, zf + 2.75), (cx + dx, 1.7, zf + 2.85),
                        (cx + dx, 1.0, zf + 2.85)], 0.30, SAND, seg=6))                     # the trunks, like columns
        ms.append(B(cx + dx - 0.42, cx + dx + 0.42, 1.0, 1.9, zf + 2.4, zf + 3.25, SAND_L))  # lotus at their foot
    for s in (-1, 1):
        ms.append(B(cx + s * 2.1 - 0.25, cx + s * 2.1 + 0.25, 4.3, 6.3, zf - 0.1, zf + 1.6, SAND))   # ears
    ms.append(B(cx - 0.45, cx + 0.45, 6.5, 7.7, zf + 0.4, zf + 1.3, SAND))                    # Indra on top
    ms.append(sphere(0.32, SAND, 6, 4).T(cx, 7.95, zf + 0.85))
    if sz < 0:
        ms = [mirror_z(m) for m in ms]
    return ms


def gate():
    """The gopura, built with y = 0 on the lawn before it (lifted by G at the end)."""
    ms, lining = [], []
    hz, pw = 7.2, 1.75                                  # half-depth of the central body, half-width of the passage
    # the moulded plinth, round both halves (foundations below the water)
    half = [(-pw, -hz - 0.4), (-5.8, -hz - 0.4), (-5.8, -3.5), (-14.2, -3.5), (-14.2, 3.5), (-5.8, 3.5),
            (-5.8, hz + 0.4), (-pw, hz + 0.4)]
    for P in (half, [(-x, z) for x, z in half]):
        ms.append(extrude(ccw(P), -5.2, 0.55, SAND, top_c=SAND_L))
        ms.append(extrude(ccw([(x * 0.985 if abs(x) > pw + 0.01 else x, z * 0.985) for x, z in P]), 0.55, 1.0, SAND_L))
    # central body: two piers, the corbelled vault over the passage, the cornice
    for s in (-1, 1):
        x0, x1 = sorted((s * pw, s * 5.4))
        ms.append(B(x0, x1, 1.0, 10.0, -hz, hz, SAND))
    for y0, y1, w in ((7.0, 7.6, 1.40), (7.6, 8.1, 1.0), (8.1, 8.6, 0.55)):
        for s in (-1, 1):
            x0, x1 = sorted((s * w, s * pw))
            ms.append(B(x0, x1, y0, y1, -hz, hz, SAND))
    ms.append(B(-pw, pw, 8.6, 10.0, -hz, hz, SAND))
    ms.append(B(-5.7, 5.7, 10.0, 10.5, -hz - 0.3, hz + 0.3, SAND_L))
    # the dark lining of the passage (its walls and vault in shadow)
    for s in (-1, 1):
        lining.append(B(s * pw - 0.03, s * pw + 0.03, 0.1, 7.0, -hz + 0.05, hz - 0.05, SAND_D).T(-s * 0.03, 0, 0))
    lining.append(B(-pw + 0.1, pw - 0.1, 8.55, 8.6, -hz + 0.05, hz - 0.05, SAND_D))
    # door frames on both fronts: pilasters and a pointed pediment
    for sz in (-1, 1):
        fr = [B(-2.6, -pw, 1.0, 7.0, hz - 0.05, hz + 0.35, SAND_L), B(pw, 2.6, 1.0, 7.0, hz - 0.05, hz + 0.35, SAND_L)]
        fr.append(run((0.0, hz - 0.05), (0.0, hz + 0.40), [(-2.9, 6.9), (2.9, 6.9), (2.9, 7.6), (0.0, 9.9), (-2.9, 7.6)],
                      SAND_L))
        fr.append(B(-1.0, 1.0, 7.0, 7.3, hz + 0.3, hz + 0.45, SAND_D))
        ms += fr if sz > 0 else [mirror_z(m) for m in fr]
    # the wings with their corbelled roofs, to the wall
    for s in (-1, 1):
        x0, x1 = sorted((s * 5.4, s * 14.2))
        ms.append(B(x0, x1, 1.0, 6.4, -3.1, 3.1, SAND))
        ms.append(B(x0, x1, 6.4, 6.8, -3.4, 3.4, SAND_L))
        ms.append(run((x0, 0.0), (x1, 0.0), roof_prof(6.2, 6.8, 9.0), ROOF))
        ms.append(run((x0, 0.0), (x1, 0.0), roof_prof(5.0, 8.7, 9.6, 0.1), ROOF))
        for sz in (-1, 1):
            ms += elephant(s * 7.7, sz)
    # the tower: a stepped base, the central face tower (faces south and north) and the side turrets (east, west)
    ms.append(B(-5.2, 5.2, 10.5, 11.0, -5.0, 5.0, SAND))
    ms.append(B(-4.6, 4.6, 11.0, 11.8, -4.2, 4.2, SAND_L))
    ms.append(extrude(redent(0, 0, 2.4, 0.4, 3.6), 11.8, 16.9, SAND))
    for s in (-1, 1):
        ms.append(extrude(redent(s * 3.9, 0, 1.6, 0.3, 1.8), 11.8, 15.9, SAND))
    ms.append(B(-5.0, 5.0, 11.8, 12.4, -1.6, 1.6, SAND))
    for nrm, (cx, cz), W, H, y0 in (("+z", (0, 3.6), 3.2, 3.6, 12.0), ("-z", (0, -3.6), 3.2, 3.6, 12.0),
                                    ("+x", (5.5, 0), 2.7, 3.1, 12.2), ("-x", (-5.5, 0), 2.7, 3.1, 12.2)):
        ms += oriented(face(W, H), nrm, cx, y0, cz)
    ms.append(loft(redent(0, 0, 2.6, 0.45, 3.4), 16.9, redent(0, 0, 2.3, 0.4, 2.6), 17.4, SAND_L, top=True))
    ms += prasat(0.0, 0.0, 17.4, 23.0, 2.05, ntier=6)
    for s in (-1, 1):
        ms.append(loft(redent(s * 3.9, 0, 1.7, 0.3, 1.9), 15.9, redent(s * 3.9, 0, 1.5, 0.3, 1.6), 16.3, SAND_L, top=True))
        ms += prasat(s * 3.9, 0.0, 16.3, 19.2, 1.25, ntier=4)
    # the road through the passage
    lining.append(B(-pw + 0.05, pw - 0.05, 0.0, 0.12, -hz - 0.4, hz + 0.4, ROAD))
    return ms, lining


# ── The wall and the land ───────────────────────────────────────────────
def city_wall():
    ms = []
    for x0, x1 in ((-XW, -14.0), (14.0, XW)):
        ms.append(run((x0, 0.0), (x1, 0.0), [(-4.2, -3.0), (-0.6, -3.0), (-1.0, G + 7.2), (-4.2, G + 7.2)], LAT, seg=10.0))
        ms.append(run((x0, 0.0), (x1, 0.0), [(-1.9, G + 7.2), (-0.9, G + 7.2), (-0.9, G + 8.0), (-1.9, G + 8.0)], LAT_D,
                      seg=10.0))
        ms.append(run((x0, 0.0), (x1, 0.0), [(-0.62, G - 0.3), (-0.45, G - 0.3), (-0.45, G + 0.5), (-0.62, G + 0.5)], LAT_D,
                      seg=20.0))                                                                 # footing course
    return ms


def stepped(p0, p1, c=LAT, seg=10.0):
    """A stepped laterite bank along p0 → p1, the water on the left: four steps from the water (y = 0) to G."""
    prof = [(-STEP_D, -1.5), (0.0, -1.5), (0.0, 0.55), (-0.7, 0.55), (-0.7, 1.1), (-1.4, 1.1), (-1.4, 1.65),
            (-2.1, 1.65), (-2.1, G), (-STEP_D, G)]
    return run(p0, p1, prof, c, seg=seg)


def banks():
    ms = []
    for s in (1, -1):
        part = [stepped((CW, NZ_G), (NX_G, NZ_G)),                              # before the gate, facing the moat
                stepped((NX_G, NZ_G + 0.0), (NX_G, NZ)),                          # the side of the lawn before the gate
                stepped((NX_G - 0.1, NZ), (XW + 2.0, NZ)),                        # along the wall
                stepped((XW + 2.0, SZ), (CW, SZ))]                                # the outer bank
        ms += part if s > 0 else [mirror_x(m) for m in part]
    return ms


def hfield(xs, zs, hfn, cfn):
    X, Z = np.meshgrid(np.asarray(xs, float), np.asarray(zs, float))
    Y = hfn(X, Z)
    v = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    W = len(xs)
    f = []
    for j in range(len(zs) - 1):
        for i in range(W - 1):
            a = j * W + i
            f += [(a, a + W, a + 1), (a + 1, a + W, a + W + 1)]
    m = Mesh(v, f, LAWN)
    F = m.f
    nrm = np.cross(m.v[F[:, 1]] - m.v[F[:, 0]], m.v[F[:, 2]] - m.v[F[:, 0]])
    F[nrm[:, 1] < 0] = F[nrm[:, 1] < 0][:, ::-1]
    m.c = cfn(m.v)
    return m


def h_north(X, Z):
    """The land north of the moat: the lawn before the gate, the berm, the embankment behind the wall, the road."""
    ax = np.abs(X)
    H = np.full_like(X, G)
    # water side: under the steps the field drops below the water
    notch = (ax <= NX_G - STEP_D + 0.4) & (Z <= NZ_G - STEP_D + 0.4)
    wet = (Z > NZ - STEP_D + 0.4) & ~notch
    # the embankment: top at G + 7 for 12 m behind the wall, then down to the forest floor (y = 0) at z = -40
    bank = np.where(Z >= -16.0, G + 7.0, G + 7.0 - (-16.0 - Z) * (G + 7.0) / 24.0)
    bank = np.where(Z > -4.2, G, bank)
    road = np.where(Z >= -16.0, G, np.maximum(0.0, G - (-16.0 - Z) * G / 24.0))
    side = road + np.maximum(0.0, ax - 7.5) * 0.65
    bank = np.where(Z <= -4.2, np.minimum(bank, side), bank)
    H = np.where(Z <= -0.6, bank, H)
    H = np.where(Z <= -0.6, np.maximum(H, np.where(Z >= -16.0, G, road)), H)
    H = H * np.clip((XL - ax) / (XL - XW - 2.0), 0, 1)
    H = np.where(wet & (Z > -0.6), -1.0, H)
    return H


def c_north(v):
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    n = fbm(v, 0.05, 31, 3)
    col = np.array(LAWN)[None, :] * (1 - n[:, None] * 0.4) + np.array(LAWN_D)[None, :] * (n[:, None] * 0.4)
    wood = (z < -4.0) & (np.abs(x) > 9.0)
    col[wood] = col[wood] * 0.45 + np.array(LAWN_D) * 0.35 + np.array(EARTH) * 0.2
    path = (np.abs(x) < 6.0) & (z < -0.5)
    col[path] = np.array(ROAD) * (0.95 + 0.1 * n[path, None])
    walk = (z < -5.0) & (z > -12.0) & (np.abs(x) > 14.0)
    col[walk] = col[walk] * 0.5 + np.array(EARTH) * 0.5
    return col


def h_south(X, Z):
    ax = np.abs(X)
    H = np.where(Z >= SZ + STEP_D - 0.4, G, -1.0)
    H = np.where(Z > 120.0, np.maximum(0.0, G - (Z - 120.0) * G / 12.0), H)
    road = np.where(Z > 120.0, np.maximum(0.05, G + 0.12 - (Z - 120.0) * (G + 0.07) / 14.0), G + 0.12)
    H = np.where((ax < CW) & (Z >= SZ + STEP_D - 0.4), road, H)
    H = np.where((ax >= CW) & (ax < CW + 4.0) & (Z > 120.0), np.maximum(H, road - (ax - CW) * 0.5), H)
    t = np.clip((XL - ax) / (XL - XW - 2.0), 0, 1)
    return np.where(H < 0, H, H * t)


def c_south(v):
    x, z = v[:, 0], v[:, 2]
    n = fbm(v, 0.05, 37, 3)
    col = np.array(LAWN)[None, :] * (1 - n[:, None] * 0.4) + np.array(LAWN_D)[None, :] * (n[:, None] * 0.4)
    road = np.abs(x) < 6.3
    col[road] = np.array(ROAD) * (0.95 + 0.1 * n[road, None])
    return col


def land():
    xs = sorted(set([round(float(x), 2) for x in np.arange(-XL, XL + 0.1, 6.0)] +
                    [s * v for s in (-1, 1) for v in (6.0, 7.5, 9.0, 12.0, 14.2, NX_G - STEP_D + 0.4, NX_G - STEP_D + 0.9,
                                                       NX_G, XW, XW + 2.0)]))
    zn = [-42.0, -40.0, -36.0, -32.0, -28.0, -24.0, -20.0, -16.0, -12.0, -8.0, -4.2, -0.6,
          NZ - STEP_D + 0.4, NZ - STEP_D + 0.9, NZ, 8.0, NZ_G - STEP_D + 0.4, NZ_G - STEP_D + 0.9, NZ_G]
    zs = [SZ, SZ + STEP_D - 0.9, SZ + STEP_D - 0.4, 120.0, 123.0, 126.0, 129.0, 132.0, 134.0]
    return [hfield(xs, zn, h_north, c_north), hfield(xs, zs, h_south, c_south)]


# ── The causeway, the gods and the demons ──────────────────────────────
def figure(x, y, z, deva, k):
    """A god (deva: a calm face and a tall conical crown) or a demon (asura: a big round head, a flat helmet),
    kneeling, facing +z (outwards along the causeway), the naga's body held at his chest."""
    c = tuple(np.clip(np.asarray(SAND) * (0.92 + 0.16 * rng.random()), 0, 1))
    ms = [B(x - 0.48, x + 0.48, y, y + 0.55, z - 0.55, z + 0.45, c),              # folded legs
          B(x - 0.38, x + 0.38, y + 0.5, y + 1.45, z - 0.35, z + 0.10, c),         # torso
          B(x - 0.48, x + 0.48, y + 1.32, y + 1.56, z - 0.32, z + 0.08, c),        # shoulders
          B(x - 0.12, x + 0.12, y + 1.50, y + 1.66, z - 0.20, z + 0.0, c),         # neck
          B(x - 0.50, x - 0.30, y + 0.95, y + 1.40, z - 0.25, z + 0.35, c),        # arms round the naga
          B(x + 0.30, x + 0.50, y + 0.95, y + 1.40, z - 0.25, z + 0.35, c)]
    if deva:
        ms.append(sphere(0.27, c, 7, 4).S(1, 1.12, 1).T(x, y + 1.78, z - 0.08))
        ms.append(cyl(0.25, 0.02, 0.62, c, seg=6, caps=False).T(x, y + 1.95, z - 0.10))
    else:
        ms.append(sphere(0.34, c, 7, 4).T(x, y + 1.82, z - 0.06))
        ms.append(cyl(0.36, 0.30, 0.20, c, seg=7).T(x, y + 2.02, z - 0.08))
        ms.append(B(x - 0.28, x + 0.28, y + 1.86, y + 1.93, z + 0.20, z + 0.30, SAND_D))   # the scowling brow
    return ms


def naga_hood(x, y, z):
    """The nine-headed hood of the naga at the outer end of a row, facing +z, standing on its pedestal."""
    ms = [B(x - 1.0, x + 1.0, y - 0.05, y + 0.6, z - 1.2, z + 0.9, SAND_L)]
    yc = y + 2.4
    prof = [(0.0, yc - 0.3)] + [(2.0 * math.sin(math.pi * (k / 10 - 0.5)), yc + 2.0 * math.cos(math.pi * (k / 10 - 0.5)))
                                for k in range(11)]
    ms.append(run((x, z - 0.15), (x, z + 0.25), prof, SAND))
    for k in range(9):
        a = math.pi * (k / 8 - 0.5) * 0.92
        ms.append(sphere(0.30, SAND, 6, 4).S(1, 0.9, 1.3).T(x + 1.85 * math.sin(a), yc + 1.85 * math.cos(a), z + 0.35))
    ms.append(tube([(x, y + 1.15, z - 2.0), (x, y + 1.0, z - 1.0), (x, y + 1.6, z - 0.2), (x, yc - 0.2, z)], 0.42, SAND, seg=7))
    ms.append(B(x - 0.45, x + 0.45, y + 0.6, yc, z - 0.35, z + 0.15, SAND))     # the neck behind the hood
    return ms


def causeway():
    ms = []
    z0, z1 = 6.0, SZ + STEP_D
    ms.append(run((0.0, z0), (0.0, z1), [(-CW, -1.5), (CW, -1.5), (CW, G), (-CW, G)], LAT, seg=6.0))
    ms.append(run((0.0, z0), (0.0, z1), [(-CW + 1.7, G), (CW - 1.7, G), (CW - 1.7, G + 0.12), (-CW + 1.7, G + 0.12)], ROAD,
                  seg=12.0))
    yl = G + 0.45
    for s in (-1, 1):
        ms.append(run((s * (CW - 0.85), 9.5), (s * (CW - 0.85), z1 - 1.5),
                      [(-0.85, G - 0.1), (0.85, G - 0.1), (0.85, yl), (-0.85, yl)], SAND, seg=6.0))
        ms.append(run((s * (CW - 0.85), 9.5), (s * (CW - 0.85), z1 - 1.5),
                      [(-0.95, yl - 0.18), (0.95, yl - 0.18), (0.95, yl), (-0.95, yl)], SAND_L, seg=12.0, caps=True))
    # 54 gods on the west (x < 0), 54 demons on the east, from the gate to the naga's hood
    xf = CW - 0.85
    zs = np.linspace(12.6, 108.6, 54)
    for s, deva in ((-1, True), (1, False)):
        for k, z in enumerate(zs):
            ms += figure(s * xf, yl, float(z), deva, k)
        yn = yl + 1.15
        body = [(s * xf, yn + 1.3, 9.6), (s * xf, yn + 0.5, 10.6)] +                [(s * xf, yn + 0.06 * math.sin(z * 0.7), float(z)) for z in np.arange(11.8, 110.1, 1.4)]
        ms.append(tube(body, 0.30, SAND_L, seg=7))                                          # the naga's body and tail
        ms += naga_hood(s * xf, yl, 112.6)
    return ms


# ── Trees ───────────────────────────────────────────────────────────────
def blob(cx, cy, cz, r, flat, col, seed, seg=8, rings=5):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.30, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def tropical(x, z, y, h, seed):
    """A tall tree of the Angkor forest (dipterocarp, silk-cotton): a pale straight trunk, a few boughs and a broad
    crown of clumps high up (the reuse of the blob/limb trees of Q953919)."""
    rr = np.random.default_rng(seed)
    bark = tuple(np.clip(np.array((0.52, 0.49, 0.44)) * (0.85 + 0.2 * rr.random()), 0, 1))
    ms = [tube([(x, y - 0.5, z), (x, y + h * 0.35, z), (x + rr.uniform(-0.5, 0.5), y + h * 0.66, z + rr.uniform(-0.5, 0.5))],
               max(0.35, h * 0.022), bark, seg=6)]
    col = TREES[rr.integers(len(TREES))]
    R = h * rr.uniform(0.30, 0.38)
    for k in range(4):
        a = 2 * math.pi * k / 4 + rr.uniform(0, 1)
        d = R * rr.uniform(0.45, 0.65)
        px, pz = x + d * math.cos(a), z + d * math.sin(a)
        ym = y + h * rr.uniform(0.66, 0.76)
        ms.append(tube([(x, y + h * 0.5, z), (px, ym, pz)], max(0.2, h * 0.012), bark, seg=5))
        ms.append(blob(px, ym + R * 0.2, pz, R * rr.uniform(0.55, 0.72), 0.6, col, seed * 7 + k, seg=8, rings=4))
    ms.append(blob(x, y + h * 0.84, z, R * 0.62, 0.6, col, seed * 7 + 5, seg=8, rings=4))
    return ms


def trees():
    ms = []
    k = 0
    for row_z, p, sp in ((-9.0, 0.8, 17.0), (-22.0, 0.8, 17.0), (-34.0, 0.7, 19.0), (1.5, 0.15, 24.0), (125.0, 0.4, 24.0)):
        for x in np.arange(-XW + 8, XW - 7, sp):
            px, pz = x + rng.uniform(-5, 5), row_z + rng.uniform(-3, 3)
            if row_z > 100:
                pz = row_z + rng.uniform(-2.5, 4)
            if abs(px) < (24 if row_z < 0 else 40) or abs(px) > XW - 6:
                continue
            if rng.random() > p:
                continue
            k += 1
            if row_z > 100:
                y = float(h_south(np.array([px]), np.array([pz]))[0])
            else:
                y = float(h_north(np.array([px]), np.array([pz]))[0])
            h = rng.uniform(17, 33) if row_z < 0 else rng.uniform(12, 22)
            ms += tropical(px, pz, y, h, 1000 + k)
    return ms


# ── Build ────────────────────────────────────────────────────────────────
def weather(m, seed, amount=0.5):
    """Grey sandstone with patches, dark lichen streaks running down (as for Q43473)."""
    p = m.v
    k = 0.88 + 0.22 * fbm(p, 0.11, seed, 3)
    st = sstep(0.50, 0.74, fbm(p, (0.30, 0.035, 0.30), seed + 5, 3))
    pa = sstep(0.55, 0.80, fbm(p, 0.045, seed + 9, 2))
    a = np.clip(amount * (0.65 * st + 0.45 * pa), 0, 0.75)[:, None]
    dark = np.array([0.22, 0.23, 0.20])
    m.c = np.clip(m.c * k[:, None] * (1 - a) + dark * a, 0, 1)
    return m


def subdiv(m, L=40.0):
    """Split long triangles by their longest edge until every edge is shorter than L (as in Q43473), so that the
    weathering colours can vary along them."""
    V, F, C = [*m.v], m.f.tolist(), [*m.c]
    out = []
    while F:
        nxt = []
        for a, b, c in F:
            pa, pb, pc = V[a], V[b], V[c]
            e = [np.linalg.norm(pb - pa), np.linalg.norm(pc - pb), np.linalg.norm(pa - pc)]
            k = int(np.argmax(e))
            if e[k] <= L:
                out.append((a, b, c)); continue
            i, j, o = ((a, b, c), (b, c, a), (c, a, b))[k]
            V.append((V[i] + V[j]) / 2); C.append((C[i] + C[j]) / 2)
            n = len(V) - 1
            nxt += [(i, n, o), (n, j, o)]
        F = nxt
    return Mesh(np.array(V), np.array(out), np.array(C))


def build():
    g, lining = gate()
    m_gate = weather(subdiv(merge([m.T(0, G, 0) for m in g]), 2.2), 7, 1.15)
    m_lin = merge([m.T(0, G, 0) for m in lining])
    m_wall = weather(merge(city_wall()), 3, 0.55)
    m_banks = weather(merge(banks()), 13, 0.4)
    m_cw = weather(merge(causeway()), 5, 0.7)
    m_land = merge(land())
    m_trees = merge(trees())
    return [("gate", merge([m_gate, m_lin])), ("causeway", m_cw), ("city_wall", m_wall), ("moat_banks", m_banks),
            ("land", m_land), ("trees", m_trees)]


FOOTPRINT = [(-XL, -43.0), (XL, -43.0), (XL, 135.0), (-XL, 135.0)]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q223665"
    out_dir.mkdir(parents=True, exist_ok=True)
    named = []
    for p in parts:
        m = p[1]
        used = np.unique(m.f)
        remap = np.full(len(m.v), -1); remap[used] = np.arange(len(used))
        named.append((p[0], Mesh(m.v[used], remap[m.f], m.c[used])) + tuple(p[2:]))
    tris, size = write_glb(out_dir / "model.glb", named, roughness=0.9)
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = [[round(x, 1), round(z, 1)] for x, z in FOOTPRINT]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    for p in named:
        print(f"  {p[0]:24s} {len(p[1].f):7d}")
    allv = np.vstack([p[1].v for p in named])
    print("extent", allv.min(0).round(1), allv.max(0).round(1))
    print(f"{tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
