"""
Banteay Srei (Q790099), near Phnom Dei, Siem Reap, Cambodia — the pink sandstone temple of Shiva, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: consecrated on 22 April 967, built for the courtiers Yajnavaraha and Vishnukumara, counsellors of
King Rajendravarman II (died 968); enlarged in the 11th century; the architects are not known. Public domain.

What is modelled:
- The outer gopura (gopura IV, the only remaining gate of the town of Ishvarapura) with its pillared porches
  and the pediment of Indra on Airavata (as a relief panel), the 67 m processional causeway lined with
  sandstone boundary posts, the remains of the corridors along it and the ruined laterite galleries north and
  south of it (north–south orientation).
- The third enclosure (95 × 110 m): its laterite wall (2 m) with the east gopura III (cruciform hall with
  pillared porches; its pediments are not in place, so its gables are plain) and the small west gopura; the
  lawns inside and the moat round the second enclosure, cut in two by the east and west causeways. The water
  is drawn by Offlined from the map: only the stepped laterite banks and the bed are modelled.
- The second enclosure (38 × 42 m): its laterite wall with the east and west gopuras II (pediments as relief
  panels) and the ruined laterite long galleries (one each to north and south, two each to east and west).
- The first enclosure (24 × 24 m): the collapsed brick wall, its east gopura I and the brick shrine on the west;
  the two libraries (NE and SE) with their corbelled roofs, false upper storeys and the tiered, richly carved
  pediments on the east and west (relief panels); the T-shaped platform (0.9 m) with the three sanctuary
  towers (the central one 9.8 m, the others 8.8 m: redented bodies, false doors with pediments, four receding
  tiers with antefixes, lotus finial), the mandapa in front of the central tower with its pediment, the steps
  and the kneeling animal-headed guardian statues (simple figures) on them.
- Trees on the lawns round the enclosure (the forest beyond is drawn by Offlined: surround).
- Not modelled: the carvings themselves (only their panels), the devatas, lintels and colonnettes, interiors,
  the visitor centre and its paths.

Measurements (see meta.json for the sources):
- Plan: Wikipedia (en, fr): third enclosure 95 × 110 m and 2 m high, second enclosure 38 × 42 m, first
  enclosure 24 × 24 m, causeway 67 m, T platform 0.9 m. Positions and proportions from OpenStreetMap — ways
  461139311/461139312 (the wall of the second enclosure), 227968457 (the sanctuary area), 40667927/40667928
  (the two halves of the moat), 40667929 and 40667925 (the paths round the moat and the third enclosure),
  227968458 (the temple), 14622226 (the causeway) and node 2686167137 (the main entrance) — and from the plan
  File:Sreiplan01.png on Wikimedia Commons (moat, galleries, libraries, towers, outer galleries). The OSM
  outlines are traced roughly from imagery; the published sizes were used, centred on the OSM features.
- Heights estimated on photographs (±15–25 %): the towers, the mandapa (roof 5.6 m), the libraries (pediments
  to 6.8 m), the gopuras (5–7 m), the walls of the second enclosure (2.2 m), the ruined galleries (1.5–2.8 m).
- Ground: the site is flat. Inside the third enclosure the lawns and the island are set 0.6 m above the plain so
  that the moat's laterite steps show above the water the game draws at the level of the ground.
Pink sandstone (the temple, the pediments, the posts), laterite (red-brown: walls, galleries, banks), brick
(the first enclosure), with dark weathering.

Axes (docs/MODEL_SPEC.md): +Y up, the main (east) front faces +Z (heading 89.6°, from the OSM wall of the second
enclosure, the moat and the causeway), +X points north. Origin at the centre of the central sanctuary tower.

    python model_sources/Q790099_banteay_srei.py   -> models/Q790099/model.glb (+ triangles and footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, cap, walls, extrude, triangulate, offset, fbm, sstep, write_glb  # noqa: E402

rng = np.random.default_rng(967)
HEADING = 89.6

# ── Colours ─────────────────────────────────────────────────────────────
SAND = (0.68, 0.43, 0.35)              # pink sandstone
SAND_L = (0.76, 0.52, 0.42)            # sunlit pink sandstone, mouldings
SAND_O = (0.64, 0.39, 0.31)            # deeper red sandstone of the bodies
SAND_D = (0.33, 0.21, 0.17)            # doors, shadowed openings
RELIEF = (0.56, 0.33, 0.26)            # carved panels
ROOF = (0.58, 0.38, 0.31)              # corbelled sandstone roofs
LAT = (0.55, 0.36, 0.26)               # laterite
LAT_D = (0.44, 0.29, 0.21)
BRICK = (0.62, 0.32, 0.23)
LAWN = (0.42, 0.55, 0.27)
DRY = (0.60, 0.57, 0.38)
EARTH = (0.62, 0.50, 0.37)
MUD = (0.33, 0.33, 0.24)
TREES = [(0.18, 0.33, 0.15), (0.22, 0.38, 0.17), (0.16, 0.29, 0.14), (0.26, 0.41, 0.19), (0.20, 0.35, 0.13)]

G = 0.6                                 # lawns inside the third enclosure above the plain (see the docstring)
# plan (model axes: x north, z east; symmetric about x = 0)
E3X, E3Z0, E3Z1 = 47.5, -43.5, 66.5     # third enclosure wall (centre line): 95 × 110 m
MOX, MOZ0, MOZ1 = 40.0, -37.5, 59.5     # outer edge of the moat
ISX, ISZ0, ISZ1 = 25.0, -22.0, 33.5     # island (inner edge of the moat)
CWX = 4.25                              # half-width of the causeways across the moat
E2X, E2Z0, E2Z1 = 19.0, -14.5, 27.5     # second enclosure wall: 38 × 42 m
E1X, E1Z0, E1Z1 = 12.0, -8.0, 16.0      # first enclosure (brick): 24 × 24 m
G4Z = 137.0                             # gopura IV (67 m of causeway from gopura III)
PLAT = 0.9                              # T platform


# ── Helpers (after Q43473 Angkor Wat) ────────────────────────────────────
def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    a = sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))
    return P if a > 0 else P[::-1]


def cross_ring(cx, cz, lx, lz, wx, wz):
    """A cross: a bar along x (half-length lx, half-width wz) and a bar along z (half-length lz, half-width wx)."""
    P = [(wx, lz), (-wx, lz), (-wx, wz), (-lx, wz), (-lx, -wz), (-wx, -wz), (-wx, -lz), (wx, -lz), (wx, -wz),
         (lx, -wz), (lx, wz), (wx, wz)]
    return ccw([(cx + x, cz + z) for x, z in P])


def redent(cx, cz, h, r):
    return cross_ring(cx, cz, h, h, h - r, h - r)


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
    """A prism along p0 → p1 (x, z) with the closed profile prof = [(u, y)] (u to the left of the direction)."""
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


def roof_prof(w, eave, ridge, over=0.25):
    """Corbelled stone roof: two convex slopes from the eaves to the ridge."""
    h = ridge - eave
    a = w / 2 + over
    return [(-a, eave), (a, eave), (a, eave + 0.15), (a * 0.72, eave + 0.55 * h), (a * 0.40, eave + 0.86 * h),
            (0.0, ridge), (-a * 0.40, eave + 0.86 * h), (-a * 0.72, eave + 0.55 * h), (-a, eave + 0.15)]


def bud(t):
    t = np.clip(t, 0, 1)
    return (1 - t ** 2.1) ** 0.6 * (1 + 0.10 * np.sin(math.pi * t))


def prasat(cx, cz, y0, y1, w0, ntier=4, c=SAND):
    """A Khmer tower (Q43473), scaled down: tiers of a redented plan following a lotus-bud profile, antefixes —
    here the little replicas of the shrine — on every ledge, a lotus finial."""
    ms = []
    H = y1 - y0
    body = 0.86 * H
    for i in range(ntier):
        t0, t1 = i / ntier, (i + 0.72) / ntier
        wa, wb = w0 * bud(t0), w0 * bud(t1) * 0.96
        ya, yb = y0 + body * t0, y0 + body * t1
        yc = y0 + body * (i + 1) / ntier
        ms.append(loft(redent(cx, cz, wa, wa * 0.26), ya, redent(cx, cz, wb, wb * 0.26), yb, c))
        wl = wb * 1.06
        ms.append(loft(redent(cx, cz, wl, wl * 0.26), yb, redent(cx, cz, wl, wl * 0.26), yc, SAND_L if i % 2 else c,
                       top=True))
        a = wl * 0.92
        hh = (yc - yb) * 1.6 + 0.25
        for px, pz in ((a, a), (-a, a), (a, -a), (-a, -a), (0, wl), (0, -wl), (wl, 0), (-wl, 0)):
            r = max(0.10, wl * 0.13)
            ms.append(cyl(r, 0.0, hh, c, seg=4, caps=False).R(0, math.pi / 4, 0).T(cx + px, yc, cz + pz))
    wt = w0 * bud(0.97)
    ms.append(lathe([(max(wt, 0.25) * 0.9, y0 + body), (max(wt, 0.25) * 1.1, y0 + body + 0.3 * (H - body)),
                     (max(wt, 0.25) * 0.5, y0 + body + 0.7 * (H - body)), (0.03, y1)], SAND_L, seg=8).T(cx, 0, cz))
    return ms


def stairs(cx, cz, ax, length, width, y0, y1, n=None, c=SAND):
    """A flight of steps going up from (cx, cz) along ax ('+z', '-z', '+x', '-x') over `length` metres."""
    n = n or max(2, int(abs(y1 - y0) / 0.3))
    ms = []
    for i in range(n):
        d0 = length * i / n
        yt = y0 + (y1 - y0) * (i + 1) / n
        if ax in ("+z", "-z"):
            s = 1 if ax == "+z" else -1
            za, zb = sorted((cz + s * d0, cz + s * length))
            ms.append(B(cx - width / 2, cx + width / 2, y0, yt, za, zb, c))
        else:
            s = 1 if ax == "+x" else -1
            xa, xb = sorted((cx + s * d0, cx + s * length))
            ms.append(B(xa, xb, y0, yt, cz - width / 2, cz + width / 2, c))
    return ms


def subdiv(m, L=40.0):
    """Split triangles by their longest edge until every edge is shorter than L (so colours can vary)."""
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


def weather(m, seed, amount=0.5):
    """Pink stone with patches, dark lichen streaks running down."""
    p = m.v
    k = 0.88 + 0.22 * fbm(p, 0.13, seed, 3)
    st = sstep(0.50, 0.74, fbm(p, (0.35, 0.04, 0.35), seed + 5, 3))
    pa = sstep(0.55, 0.80, fbm(p, 0.06, seed + 9, 2))
    a = np.clip(amount * (0.65 * st + 0.45 * pa), 0, 0.7)[:, None]
    dark = np.array([0.27, 0.20, 0.17])
    m.c = np.clip(m.c * k[:, None] * (1 - a) + dark * a, 0, 1)
    return m


def facing(m, cx, y, cz, d):
    """Turn a piece built facing +z (u along +x) to face the direction d = (dx, dz), and place it."""
    return m.R(0, math.atan2(d[0], d[1]), 0).T(cx, y, cz)


# ── Pediments ───────────────────────────────────────────────────────────
def ped_outline(a, h, n=7):
    """The sweeping gable of Banteay Srei: a rounded shoulder going up to a pointed flame top."""
    right = []
    for k in range(n + 1):
        s = k / n
        right.append((a * (1 - s) + 0.0, h * (0.72 * (1 - (1 - s) ** 2) + 0.28 * s ** 3)))
    right[-1] = (0.0, h)
    left = [(-u, y) for u, y in right[-2::-1]]
    return [(a, 0.0)] + right[1:] + left[:-1] + [(-a, 0.0)]


def vpanel(poly, c, z=0.0, L=0.32, seed=0):
    """A flat vertical panel (u, y) facing +z, finely cut and painted with noise: carving seen from afar."""
    pts, tr = triangulate(poly)
    v = np.stack([pts[:, 0], pts[:, 1], np.full(len(pts), z)], 1)
    m = Mesh(v, tr, c)
    nrm = np.cross(m.v[m.f[:, 1]] - m.v[m.f[:, 0]], m.v[m.f[:, 2]] - m.v[m.f[:, 0]])
    fl = nrm[:, 2] < 0
    m.f[fl] = m.f[fl][:, ::-1]
    m = subdiv(m, L)
    n = fbm(m.v * np.array([1, 1, 0]) + seed, 1.6, seed, 3)
    m.c = np.clip(np.array(c)[None, :] * (0.62 + 0.75 * n[:, None]), 0, 1)
    return m


def pediment(a, h, t=0.35, layers=1, seed=1):
    """A pediment built facing +z, standing on y = 0, centred on u = 0: the gable slab, its moulded frame, the
    relief panel and the curling ends; `layers` > 1 adds the smaller pediments set back above it."""
    ms = []
    for k in range(layers):
        ak, hk = a * (1 - 0.22 * k), h * (1 - 0.12 * k)
        yk, zk = 0.55 * k * h * 0.55, -0.55 * k
        out = ped_outline(ak, hk)
        slab = extrude(out, 0.0, t, SAND, top=True, bottom=True).R(-math.pi / 2, 0, 0).T(0, yk, zk + t)
        ms.append(slab)
        inner = ped_outline(ak - 0.32, hk - 0.42)
        ms.append(vpanel(inner, RELIEF, z=zk + t + 0.03, seed=seed + k).T(0, yk + 0.12, 0))
        for s in (-1, 1):                                        # the curling ends (makara / naga heads)
            ms.append(tube([(s * ak, yk + 0.05, zk + t / 2), (s * (ak + 0.35), yk + 0.30, zk + t / 2),
                            (s * (ak + 0.30), yk + 0.62, zk + t / 2), (s * (ak + 0.05), yk + 0.66, zk + t / 2)],
                           0.13, SAND_L, seg=6))
        ms.append(cyl(0.12, 0.02, 0.5, SAND_L, seg=5).T(0, yk + hk, zk + t / 2))   # finial of the flame
    return merge(ms)


def ped_at(cx, y, cz, d, a, h, t=0.35, layers=1, seed=1):
    return facing(pediment(a, h, t, layers, seed), cx, y, cz, d)


# ── Small buildings ─────────────────────────────────────────────────────
def gable_roof_cross(cx, cz, lx, lz, wx, wz, eave, ridge, c=ROOF):
    return [run((cx - lx - 0.2, cz), (cx + lx + 0.2, cz), roof_prof(2 * wz, eave, ridge), c),
            run((cx, cz - lz - 0.2), (cx, cz + lz + 0.2), roof_prof(2 * wx, eave, ridge + 0.04), c)]


def gopura(cx, cz, fl, lx, lz, wx, wz, eave, base=0.0, peds=True, ped_h=None, porch_pillars=False, c=SAND_O,
           seed=1, side_peds=False):
    """A cruciform gopura: a base, the body, doors at the ends of the passage (z), crossing corbelled roofs and the
    pediments over the ends of the passage (as relief panels), optionally pillared porches."""
    ms = []
    ms.append(extrude(cross_ring(cx, cz, lx + 0.4, lz + 0.4, wx + 0.4, wz + 0.4), base, fl, LAT, top_c=SAND_L))
    if porch_pillars:
        # the body is the central hall; the porches on the passage axis stand on pillars
        lz_b = lz - 1.6
        ms.append(extrude(cross_ring(cx, cz, lx, lz_b, wx, wz), fl, eave, c, top=False))
        for sz in (-1, 1):
            for sx in (-1, 1):
                ms.append(B(cx + sx * (wx - 0.25) - 0.2, cx + sx * (wx - 0.25) + 0.2, fl, eave,
                            cz + sz * (lz - 0.25) - 0.2, cz + sz * (lz - 0.25) + 0.2, SAND_L))
            ms.append(B(cx - wx, cx + wx, eave - 0.35, eave, *sorted((cz + sz * lz_b, cz + sz * lz)), SAND_L))
    else:
        ms.append(extrude(cross_ring(cx, cz, lx, lz, wx, wz), fl, eave, c, top=False))
    for sz in (-1, 1):                                                   # doors of the passage
        zz = cz + sz * ((lz - 1.6) if porch_pillars else lz)
        ms.append(B(cx - 0.6, cx + 0.6, fl, fl + min(2.4, eave - fl - 0.4), zz - 0.06, zz + 0.06, SAND_D))
    for sx in (-1, 1):                                                   # false doors / windows on the wings
        xx = cx + sx * lx
        ms.append(B(xx - 0.06, xx + 0.06, fl + 0.6, fl + min(2.2, eave - fl - 0.4), cz - 0.5, cz + 0.5, SAND_D))
    rr = eave + 0.55 * (wx + wz) * 0.9
    ms += gable_roof_cross(cx, cz, lx, lz, wx, wz, eave, rr)
    ph = ped_h if ped_h else (rr - eave) + 1.2
    if peds:
        for sz in (-1, 1):
            ms.append(ped_at(cx, eave - 0.05, cz + sz * (lz + 0.1), (0, sz), wx + 0.45, ph, seed=seed + sz))
        if side_peds:
            for sx in (-1, 1):
                ms.append(ped_at(cx + sx * (lx + 0.1), eave - 0.05, cz, (sx, 0), wz + 0.3, ph * 0.85, seed=seed + 3 + sx))
    else:
        # plain gable ends (the pediments of gopura III are no longer in place)
        for sz in (-1, 1):
            ms.append(B(cx - wx - 0.1, cx + wx + 0.1, eave - 0.3, eave, cz + sz * lz - 0.15, cz + sz * lz + 0.15, SAND_L))
    return ms


def guardian(cx, cy, cz, d, kind=0):
    """A kneeling guardian with an animal head (monkey, lion, garuda: simple figures) on its pedestal, facing d."""
    ms = []
    ms.append(B(-0.32, 0.32, 0.0, 0.55, -0.32, 0.32, SAND))
    ms.append(B(-0.36, 0.36, 0.55, 0.62, -0.36, 0.36, SAND_L))
    y = 0.62
    ms.append(B(-0.22, 0.22, y, y + 0.22, -0.20, 0.24, SAND_O))                       # folded legs
    ms.append(cyl(0.15, 0.11, 0.42, SAND_O, seg=6).T(0, y + 0.18, -0.04))              # torso
    ms.append(lathe([(0.0, 0.0), (0.11, 0.04), (0.12, 0.15), (0.07, 0.24), (0.0, 0.27)], SAND_O, seg=6)
              .T(0, y + 0.58, -0.02))                                                  # head
    if kind % 3 == 0:                                                                  # lion: mane
        ms.append(cyl(0.15, 0.10, 0.18, SAND_O, seg=6).T(0, y + 0.56, -0.05))
    elif kind % 3 == 1:                                                                # garuda: beak
        ms.append(cyl(0.05, 0.0, 0.14, SAND_O, seg=4).R(math.pi / 2, 0, 0).T(0, y + 0.70, 0.08))
    else:                                                                              # monkey: muzzle
        ms.append(B(-0.06, 0.06, y + 0.62, y + 0.70, 0.06, 0.13, SAND_O))
    ms.append(cyl(0.06, 0.0, 0.16, SAND_L, seg=5).T(0, y + 0.83, -0.02))               # crown
    for s in (-1, 1):                                                                  # arms / club
        ms.append(tube([(s * 0.15, y + 0.52, -0.02), (s * 0.18, y + 0.32, 0.10), (s * 0.06, y + 0.30, 0.16)], 0.045, SAND_O, seg=4))
    return facing(merge(ms), cx, cy, cz, d)


def tower(cx, cz, y0, top, w, seed=0):
    """A sanctuary tower: moulded base, redented cella, false doors with pediments on the N, S and W, the east door
    (opening on the vestibule or on a step), cornice, and four receding tiers."""
    ms = []
    ms.append(extrude(redent(cx, cz, w + 0.45, 0.55), y0, y0 + 0.35, SAND, top_c=SAND_L))
    ms.append(loft(redent(cx, cz, w + 0.45, 0.55), y0 + 0.35, redent(cx, cz, w + 0.25, 0.5), y0 + 0.7, SAND_L, top=True))
    yb = y0 + 0.7
    yc = y0 + 3.4
    ms.append(extrude(redent(cx, cz, w, 0.45), yb, yc, SAND_O, top=False))
    ms.append(loft(redent(cx, cz, w, 0.45), yc, redent(cx, cz, w + 0.25, 0.5), yc + 0.35, SAND_L, top=True))
    for d in ((1, 0), (-1, 0), (0, -1), (0, 1)):
        px, pz = cx + d[0] * (w + 0.25), cz + d[1] * (w + 0.25)
        # projecting door frame with colonnettes and a small pediment over it
        if d[0]:
            ms.append(B(px - 0.25, px + 0.25, yb, yb + 2.3, pz - 0.75, pz + 0.75, SAND))
            ms.append(B(px + d[0] * 0.26 - 0.03, px + d[0] * 0.26 + 0.03, yb + 0.1, yb + 1.8, pz - 0.42, pz + 0.42,
                        SAND_D if d == (0, 1) else RELIEF))
        else:
            ms.append(B(px - 0.75, px + 0.75, yb, yb + 2.3, pz - 0.25, pz + 0.25, SAND))
            ms.append(B(px - 0.42, px + 0.42, yb + 0.1, yb + 1.8, pz + d[1] * 0.26 - 0.03, pz + d[1] * 0.26 + 0.03,
                        SAND_D if d == (0, 1) else RELIEF))
        ms.append(ped_at(px + d[0] * 0.1, yb + 2.3, pz + d[1] * 0.1, d, 0.85, 1.1, t=0.22, seed=seed + 7 * d[0] + 3 * d[1]))
    ms += prasat(cx, cz, yc + 0.35, top, w * 0.92, ntier=4)
    return ms


# ── The first enclosure: the T platform, the towers, the mandapa, libraries ─
def sanctuary():
    ms = []
    # T platform: the bar N-S under the three towers, the stem to the east under the mandapa
    T = ccw([(-9.0, -4.0), (9.0, -4.0), (9.0, 4.0), (4.5, 4.0), (4.5, 12.8), (-4.5, 12.8), (-4.5, 4.0), (-9.0, 4.0)])
    ms.append(extrude(T, -0.3, PLAT - 0.15, SAND, top=False))
    ms.append(loft(T, PLAT - 0.15, offset(T, 0.12), PLAT, SAND_L, top=True))
    ms.append(walls(offset(T, 0.06), 0.15, 0.35, SAND_L))                              # base moulding
    # towers
    ms += tower(0.0, 0.0, PLAT, 9.8, 1.85, seed=11)
    for s in (-1, 1):
        ms += tower(s * 6.0, 0.0, PLAT, 8.8, 1.6, seed=13 + s)
    # vestibule and mandapa east of the central tower
    ms.append(B(-1.15, 1.15, PLAT, 3.3, 2.0, 3.4, SAND_O))
    ms.append(run((0.0, 2.0), (0.0, 3.4), roof_prof(2.3, 3.3, 4.3), ROOF))
    ms.append(extrude(rect(-1.9, 1.9, 3.4, 9.4), PLAT, PLAT + 0.45, SAND, top=False))
    ms.append(B(-1.7, 1.7, PLAT + 0.45, 3.9, 3.4, 9.4, SAND_O))
    for s in (-1, 1):                                                                  # windows with balusters
        for zz in (5.0, 7.6):
            ms.append(B(s * 1.71 - 0.03, s * 1.71 + 0.03, PLAT + 1.3, PLAT + 2.5, zz - 0.45, zz + 0.45, SAND_D))
    ms.append(B(-1.95, 1.95, 3.9, 4.15, 3.3, 9.55, SAND_L))
    ms.append(run((0.0, 3.3), (0.0, 9.6), roof_prof(3.6, 4.15, 5.6), ROOF))
    ms.append(B(-1.0, 1.0, 4.9, 6.0, 3.6, 4.4, ROOF))                                  # false storey at the tower
    ms.append(ped_at(0.0, 3.95, 9.55, (0, 1), 2.1, 2.6, layers=2, seed=21))
    ms.append(B(-0.55, 0.55, PLAT, PLAT + 2.2, 9.42, 9.5, SAND_D))                     # east door
    for s in (-1, 1):
        ms.append(ped_at(s * 1.75, 3.9, 6.4, (s, 0), 1.2, 1.5, t=0.25, seed=23 + s))
    # steps and guardians
    ms += stairs(0.0, 14.2, "-z", 1.4, 2.2, 0.0, PLAT, 3)
    for s in (-1, 1):
        ms += stairs(s * 6.0, 5.4, "-z", 1.4, 1.8, 0.0, PLAT, 3)                       # to the side towers
        ms += stairs(s * 10.4, 0.0, "-x" if s > 0 else "+x", 1.4, 1.8, 0.0, PLAT, 3)
        ms += stairs(s * 6.0, -5.4, "+z", 1.4, 1.6, 0.0, PLAT, 3)
    k = 0
    for gx, gz in ((-1.45, 13.4), (1.45, 13.4), (-7.25, 4.6), (-4.75, 4.6), (4.75, 4.6), (7.25, 4.6)):
        ms.append(guardian(gx, 0.0, gz, (0, 1), k)); k += 1
    for s in (-1, 1):
        for dz in (-1.25, 1.25):
            ms.append(guardian(s * 9.6, 0.0, dz, (s, 0), k)); k += 1
    return ms


def library(cx, cz, seed):
    """A library: laterite and sandstone, opening to the west; corbelled roof, a false upper storey and the
    tiered pediments east and west, richly carved."""
    ms = []
    hx, hz = 2.2, 3.4
    ms.append(extrude(rect(cx - hx - 0.35, cx + hx + 0.35, cz - hz - 0.35, cz + hz + 0.35), -0.2, 0.6, SAND, top_c=SAND_L))
    ms.append(B(cx - hx, cx + hx, 0.6, 3.5, cz - hz, cz + hz, SAND_O))
    ms.append(B(cx - hx - 0.12, cx + hx + 0.12, 3.5, 3.75, cz - hz - 0.12, cz + hz + 0.12, SAND_L))
    ms.append(run((cx, cz - hz - 0.1), (cx, cz + hz + 0.1), roof_prof(2 * hx, 3.75, 4.9), ROOF))
    ms.append(B(cx - 1.25, cx + 1.25, 4.4, 5.5, cz - hz + 0.6, cz + hz - 0.6, SAND_O))   # false upper storey
    ms.append(run((cx, cz - hz + 0.5), (cx, cz + hz - 0.5), roof_prof(2.5, 5.5, 6.3), ROOF))
    for s in (-1, 1):                                                                    # side windows (false)
        for zz in (cz - 1.4, cz + 1.4):
            ms.append(B(cx + s * hx - 0.04, cx + s * hx + 0.04, 1.4, 2.8, zz - 0.4, zz + 0.4, SAND_D))
    # the west porch with its door
    ms.append(B(cx - 1.1, cx + 1.1, 0.6, 3.2, cz - hz - 1.0, cz - hz, SAND_O))
    ms.append(B(cx - 0.5, cx + 0.5, 0.6, 2.4, cz - hz - 1.06, cz - hz - 0.98, SAND_D))
    ms += stairs(cx, cz - hz - 2.3, "+z", 0.9, 1.4, 0.0, 0.6, 2)
    ms.append(ped_at(cx, 3.15, cz - hz - 1.05, (0, -1), 1.5, 1.9, t=0.25, seed=seed))
    # the great pediments: east and west ends, three tiers
    for s in (-1, 1):
        ms.append(ped_at(cx, 3.6, cz + s * (hz + 0.15), (0, s), hx + 0.35, 2.4, layers=3, seed=seed + 2 + s))
    return ms


def first_enclosure():
    ms = []
    # the collapsed brick wall: stretches of uneven height, gaps at the gopuras
    def brick_run(p0, p1):
        L = math.dist(p0, p1)
        n = max(1, int(L // 2.5))
        for i in range(n):
            a = np.add(p0, np.subtract(p1, p0) * i / n); b = np.add(p0, np.subtract(p1, p0) * (i + 1) / n)
            h = rng.uniform(0.5, 1.6)
            ms.append(run(tuple(a), tuple(b), [(-0.4, -0.3), (0.4, -0.3), (0.4, h), (-0.4, h)], BRICK, seg=10.0))
    brick_run((-E1X, E1Z0), (-E1X, E1Z1)); brick_run((E1X, E1Z0), (E1X, E1Z1))
    brick_run((-E1X + 0.4, E1Z1), (-1.8, E1Z1)); brick_run((1.8, E1Z1), (E1X - 0.4, E1Z1))
    brick_run((-E1X + 0.4, E1Z0), (-2.2, E1Z0)); brick_run((2.2, E1Z0), (E1X - 0.4, E1Z0))
    # east gopura I (pediment: Shiva Nataraja)
    ms += gopura(0.0, E1Z1, 0.35, 2.2, 2.0, 1.5, 1.2, 3.3, base=-0.2, seed=31)
    ms += stairs(0.0, E1Z1 + 2.4 + 0.8, "-z", 0.8, 1.4, 0.0, 0.35, 2)
    # the brick shrine on the west
    ms.append(B(-2.0, 2.0, -0.2, 0.4, E1Z0 - 1.6, E1Z0 + 1.6, LAT))
    ms.append(B(-1.6, 1.6, 0.4, 3.0, E1Z0 - 1.3, E1Z0 + 1.3, BRICK))
    ms.append(B(-0.5, 0.5, 0.4, 2.2, E1Z0 + 1.28, E1Z0 + 1.34, SAND_D))
    ms.append(B(-0.5, 0.5, 0.4, 2.2, E1Z0 - 1.34, E1Z0 - 1.28, SAND_D))
    for i, (w, y0, y1) in enumerate(((1.45, 3.0, 3.7), (1.15, 3.7, 4.3), (0.8, 4.3, 4.8))):
        ms.append(extrude(redent(0.0, E1Z0, w, 0.3), y0, y1, BRICK, top=(i == 2)))
    # libraries in the NE and SE
    for s in (-1, 1):
        ms += library(s * 8.4, 10.0, seed=41 + 5 * s)
    return ms


def ruin_gallery(p0, p1, w, h=2.4, seed=0, c=LAT):
    """A long laterite gallery, roof fallen: a plinth, the two long walls (stretches of uneven height with
    window gaps), the end walls and sandstone door frames."""
    ms = []
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0)); t = (p1 - p0) / L; nrm = np.array([-t[1], t[0]])
    ms.append(run(tuple(p0 - t * 0.3), tuple(p1 + t * 0.3), [(-w / 2 - 0.3, -0.3), (w / 2 + 0.3, -0.3),
                                                          (w / 2 + 0.3, 0.45), (-w / 2 - 0.3, 0.45)], c, seg=6.0))
    r = np.random.default_rng(seed)
    for s in (-1, 1):
        n = max(2, int(L // 2.2))
        for i in range(n):
            if r.random() < 0.22:
                continue                                     # a window gap or a fallen stretch
            a = p0 + t * (L * i / n) + nrm * s * (w / 2 - 0.25)
            b = p0 + t * (L * (i + 1) / n - 0.3) + nrm * s * (w / 2 - 0.25)
            hh = h * r.uniform(0.6, 1.0)
            ms.append(run(tuple(a), tuple(b), [(-0.25, 0.45), (0.25, 0.45), (0.25, hh), (-0.25, hh)], c, seg=10.0))
    for q in (p0, p1):
        ms.append(run(tuple(q - nrm * (w / 2)), tuple(q + nrm * (w / 2)), [(-0.25, 0.45), (0.25, 0.45), (0.25, h), (-0.25, h)], c))
    for s in (-1, 1):                                        # sandstone door frames in the middle
        q = (p0 + p1) / 2 + nrm * s * (w / 2 - 0.25)
        ms.append(run(tuple(q - t * 0.75), tuple(q + t * 0.75), [(-0.32, 0.45), (0.32, 0.45), (0.32, 2.3), (-0.32, 2.3)], SAND))
        ms.append(run(tuple(q - t * 0.45), tuple(q + t * 0.45), [(-0.34, 0.5), (0.34, 0.5), (0.34, 2.0), (-0.34, 2.0)], SAND_D))
    return ms


def second_enclosure():
    ms = []
    t = 0.4
    prof = [(-t, -0.4), (t, -0.4), (t, 2.0), (-t, 2.0)]
    cop = [(-t - 0.1, 2.0), (t + 0.1, 2.0), (t + 0.1, 2.25), (0.0, 2.45), (-t - 0.1, 2.25)]
    segs = [((-E2X, E2Z0), (-E2X, E2Z1)), ((E2X, E2Z0), (E2X, E2Z1)),
            ((-E2X + t, E2Z1), (-3.0, E2Z1)), ((3.0, E2Z1), (E2X - t, E2Z1)),
            ((-E2X + t, E2Z0), (-3.0, E2Z0)), ((3.0, E2Z0), (E2X - t, E2Z0))]
    for a, b in segs:
        ms.append(run(a, b, prof, LAT, seg=6.0))
        ms.append(run(a, b, cop, LAT_D, seg=6.0))
    # gopuras II, east (the way in) and west (Vali and Sugriva)
    for zc, sd in ((E2Z1, 1), (E2Z0, -1)):
        ms += gopura(0.0, zc, 0.45, 3.4, 2.9, 1.8, 1.5, 3.4, base=-0.3, seed=51 + sd, side_peds=True)
        ms += stairs(0.0, zc + sd * (2.9 + 0.4 + 1.0), "-z" if sd > 0 else "+z", 1.0, 1.6, 0.0, 0.45, 2)
        ms += stairs(0.0, zc - sd * (2.9 + 0.4 + 1.0), "+z" if sd > 0 else "-z", 1.0, 1.6, 0.0, 0.45, 2)
    # the long galleries: one each to north and south, two each to east and west
    for s in (-1, 1):
        ms += ruin_gallery((s * 15.6, -7.5), (s * 15.6, 15.5), 3.4, seed=61 + s)
        ms += ruin_gallery((s * 2.8, 23.3), (s * 16.4, 23.3), 3.2, h=2.2, seed=63 + s)
        ms += ruin_gallery((s * 2.8, -11.2), (s * 16.4, -11.2), 3.0, h=2.2, seed=65 + s)
    return ms


# ── The moat, the lawns and the third enclosure ─────────────────────────
def moat_halves():
    out = []
    for s in (-1, 1):
        P = [(s * CWX, MOZ0), (s * MOX, MOZ0), (s * MOX, MOZ1), (s * CWX, MOZ1), (s * CWX, ISZ1), (s * ISX, ISZ1),
             (s * ISX, ISZ0), (s * CWX, ISZ0)]
        out.append(ccw(P))
    return out


def moat_and_lawns():
    """The lawns of the third enclosure and the island at y = G, and the moat: three laterite steps down from
    the lawn to its bed (the water itself is drawn by the game)."""
    banks, lawn = [], []
    halves = moat_halves()
    inner = rect(-E3X + 0.45, E3X - 0.45, E3Z0 + 0.45, E3Z1 - 0.45)
    lawn.append(subdiv(cap(inner, G, LAWN, holes=halves), 8.0))
    levels = [G, 0.15, -0.30, -0.75]
    for P in halves:
        rings = [P, offset(P, -0.9), offset(P, -1.8), offset(P, -2.7)]
        for i in range(3):
            banks.append(walls(rings[i], levels[i + 1] - 0.05, levels[i], LAT if i else SAND, hole=True))
            banks.append(cap(rings[i], levels[i + 1], LAT_D, holes=[rings[i + 1]]))
        banks.append(walls(rings[3], -1.2, levels[3], LAT, hole=True))
        banks.append(subdiv(cap(rings[3], -1.2, MUD), 6.0))
    lawn = merge(lawn)
    p = lawn.v
    n = fbm(p, 0.05, 31, 3)
    col = np.array(LAWN)[None, :] * (1 - n[:, None] * 0.4) + np.array(DRY)[None, :] * (n[:, None] * 0.4)
    path = (np.abs(p[:, 0]) < 2.2) | ((np.abs(p[:, 0]) < 22) & (p[:, 2] > -18) & (p[:, 2] < 31))
    col[path] = col[path] * 0.35 + np.array(EARTH) * 0.65
    lawn.c = col
    return banks, lawn


def third_enclosure():
    ms = []
    t = 0.5
    prof = [(-t, -0.8), (t, -0.8), (t, 2.0), (-t, 2.0)]
    cop = [(-t - 0.08, 2.0), (t + 0.08, 2.0), (t + 0.08, 2.15), (0.0, 2.3), (-t - 0.08, 2.15)]
    segs = [((-E3X, E3Z0), (-E3X, E3Z1)), ((E3X, E3Z0), (E3X, E3Z1)),
            ((-E3X + t, E3Z1), (-7.0, E3Z1)), ((7.0, E3Z1), (E3X - t, E3Z1)),
            ((-E3X + t, E3Z0), (-4.0, E3Z0)), ((4.0, E3Z0), (E3X - t, E3Z0))]
    for a, b in segs:
        ms.append(run(a, b, prof, LAT, seg=8.0))
        ms.append(run(a, b, cop, LAT_D, seg=8.0))
    # gopura III east: cruciform hall, pillared porches, vestibule-passages north and south against the wall
    ms += gopura(0.0, E3Z1, 0.9, 6.8, 4.6, 2.2, 1.9, 3.9, base=-0.6, peds=False, porch_pillars=True, seed=71)
    ms += stairs(0.0, E3Z1 + 5.0 + 1.6, "-z", 1.6, 3.0, 0.0, 0.9, 3)
    ms += stairs(0.0, E3Z1 - 5.0 - 0.8, "+z", 0.8, 3.0, G, 0.9, 2)
    # gopura III west, small
    ms += gopura(0.0, E3Z0, 0.8, 3.8, 3.0, 1.6, 1.4, 3.2, base=-0.6, peds=False, seed=73)
    ms += stairs(0.0, E3Z0 - 3.4 - 1.0, "+z", 1.0, 1.8, 0.0, 0.8, 3)
    ms += stairs(0.0, E3Z0 + 3.4 + 0.6, "-z", 0.6, 1.8, G, 0.8, 2)
    return ms


# ── The causeway, gopura IV and the outer galleries ─────────────────────
def causeway():
    ms = []
    z0, z1 = E3Z1 + 5.0, G4Z - 4.4
    ms.append(run((0.0, z0), (0.0, z1), [(-3.2, -0.3), (3.2, -0.3), (3.2, 0.22), (-3.2, 0.22)], LAT, seg=6.0))
    ms.append(run((0.0, z0), (0.0, z1), [(-2.6, 0.22), (2.6, 0.22), (2.6, 0.25), (-2.6, 0.25)], SAND_L, seg=6.0))
    # the boundary posts on both sides
    n = int((z1 - z0) // 2.8)
    for s in (-1, 1):
        for i in range(n + 1):
            zz = z0 + 0.6 + (z1 - z0 - 1.2) * i / n
            ms.append(B(s * 3.55 - 0.17, s * 3.55 + 0.17, -0.2, 0.95, zz - 0.17, zz + 0.17, SAND))
            ms.append(cyl(0.2, 0.02, 0.38, SAND_L, seg=4).R(0, math.pi / 4, 0).T(s * 3.55, 0.95, zz))
    # remains of the corridors along the causeway, near gopura IV: low laterite bases with pillar stumps
    for s in (-1, 1):
        ms.append(run((s * 6.0, 108.0), (s * 6.0, 130.0), [(-1.4, -0.2), (1.4, -0.2), (1.4, 0.5), (-1.4, 0.5)], LAT, seg=6.0))
        for zz in np.arange(109.0, 130.0, 2.4):
            hh = rng.uniform(0.6, 1.9)
            ms.append(B(s * 6.0 + s * 0.9 - 0.2, s * 6.0 + s * 0.9 + 0.2, 0.5, 0.5 + hh, zz - 0.2, zz + 0.2, SAND))
        ms.append(run((s * 7.2, 108.0), (s * 7.2, 130.0), [(-0.25, 0.5), (0.25, 0.5), (0.25, 1.4), (-0.25, 1.4)], LAT_D, seg=4.0))
    # the galleries north and south of the causeway (north–south orientation)
    ms += ruin_gallery((5.0, 73.7), (17.8, 73.7), 3.6, h=2.2, seed=81)
    ms += ruin_gallery((-5.0, 73.7), (-17.6, 73.7), 3.6, h=2.2, seed=82)
    ms += ruin_gallery((11.5, 103.5), (31.0, 103.5), 4.6, seed=83)
    ms += ruin_gallery((-12.0, 103.0), (-38.5, 103.0), 5.6, seed=84)
    ms += ruin_gallery((-16.4, 91.0), (-35.0, 91.0), 3.8, h=2.0, seed=85)
    ms += ruin_gallery((-16.4, 117.0), (-35.0, 117.0), 3.8, h=2.0, seed=86)
    # gopura IV: cruciform, pillared porches east and west, the pediment of Indra on Airavata to the east
    ms += gopura(0.0, G4Z, 0.6, 5.2, 4.2, 2.1, 1.9, 4.0, base=-0.4, porch_pillars=True, seed=91, side_peds=True)
    ms += stairs(0.0, G4Z + 4.6 + 1.2, "-z", 1.2, 2.6, 0.0, 0.6, 2)
    ms += stairs(0.0, G4Z - 4.6 - 0.2, "+z", 0.2, 2.6, 0.25, 0.6, 1)
    for s in (-1, 1):                                                  # short stretches of the town wall
        ms.append(run((s * 5.6, G4Z), (s * 14.0, G4Z), [(-0.45, -0.4), (0.45, -0.4), (0.45, 1.3), (-0.45, 1.3)], LAT_D, seg=3.0))
    return ms


def trees():
    """Big trees on the cleared lawns round the third enclosure and along the causeway (the forest beyond is the
    game's surround)."""
    ms = []
    spots = []
    for _ in range(400):
        x, z = rng.uniform(-49, 49), rng.uniform(-47, 145)
        if abs(x) < E3X + 4 and z < E3Z1 + 6:
            continue
        if abs(x) < 10 and z > E3Z1:
            continue                                           # the causeway
        if z > G4Z - 9 and abs(x) < 16:
            continue
        if z > 68 and ((3 < x < 34 and 69 < z < 108) or (-41 < x < -3 and 69 < z < 121)):
            continue                                           # the galleries
        if any((x - a) ** 2 + (z - b) ** 2 < 12 ** 2 for a, b in spots):
            continue
        spots.append((x, z))
    for x, z in spots[:34]:
        h = rng.uniform(16, 30); r = rng.uniform(5.5, 9.0)
        c = TREES[rng.integers(len(TREES))]
        ms.append(cyl(0.45, 0.3, h * 0.45, (0.52, 0.47, 0.40), seg=4, caps=False).T(x, 0, z))
        ms.append(lathe([(0.0, h * 0.35), (r * 0.8, h * 0.45), (r, h * 0.65), (r * 0.7, h * 0.9), (0.0, h)], c, seg=7)
                  .R(0, rng.uniform(0, 1), 0).S(1, 1, rng.uniform(0.8, 1.2)).T(x, 0, z))
    return ms


# ── Build ────────────────────────────────────────────────────────────────
def build():
    banks, lawn = moat_and_lawns()

    def lift(ms):
        return merge([m.copy().T(0, G, 0) for m in ms])

    m_temple = weather(lift(sanctuary() + first_enclosure()), 7, 0.55)
    m_encl2 = weather(lift(second_enclosure()), 9, 0.6)
    m_encl3 = weather(merge(third_enclosure()), 11, 0.6)
    m_way = weather(merge(causeway()), 13, 0.55)
    m_banks = weather(merge(banks), 15, 0.4)
    return [("temple", m_temple), ("second_enclosure", m_encl2), ("third_enclosure", m_encl3),
            ("causeway_gopura_iv", m_way), ("moat_banks", m_banks), ("lawns", lawn), ("trees", merge(trees()))]


FOOTPRINT = [(-E3X - 2, E3Z0 - 2), (E3X + 2, E3Z0 - 2), (E3X + 2, 66.0), (40.0, 66.0), (40.0, G4Z + 7.5),
             (-40.0, G4Z + 7.5), (-40.0, 66.0), (-E3X - 2, 66.0)]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q790099"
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
    print(f"{tris} triangles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
