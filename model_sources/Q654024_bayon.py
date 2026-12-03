"""
Bayon (Q654024), Angkor Thom, Siem Reap, Cambodia — the state temple of Jayavarman VII, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: late 12th – early 13th century, for the Khmer king Jayavarman VII (died c. 1218), altered under
Jayavarman VIII and later; the architects are not known. Public domain.

What is modelled:
- The cleared ground round the temple (the low platform of OSM way 579869569) with its kerb.
- The outer gallery (the third enclosure) on its plinth, as it stands today: the inner wall with its long
  bas-relief panels (as plain, darker panels on its outer face, towards the gallery), the outer row of square
  pillars with broken architraves, a few stretches of the corbelled roof left next to the pavilions, the four
  cruciform corner pavilions (their towers ruined) and the four axial gopuras with face towers broken above the
  faces; steps on the axes.
- The two libraries of the outer court, east of the inner gallery.
- The inner gallery (second enclosure) on its raised base, with its roofed galleries, the doubled corners, the
  axial gopuras and the towers along it (corners, entrances and between them), all face towers.
- The upper terrace (first enclosure), cruciform, with its face towers round the centre and along the east arm,
  the short galleries joining them, and the central round sanctuary with its eight radiating chapels and its
  tower to 43 m, with four large faces on its upper part.
- Every face tower: a redented shrine body with doors, a tier with the four calm, smiling faces (diadem, brows,
  closed downcast eyes, nose, smiling lips, long ear-lobes), then receding tiers with antefixes up to a lotus
  bud. 38 towers in all: 37 standing with faces (counting the central one) and the ruined corner towers of the
  outer gallery without them.
- The entrance terrace on the east (OSM relation 10925106) with its steps, its naga balustrades and its lions,
  and a lower causeway joining it to the east gopura.
- Not modelled: the carvings themselves, the interiors, the 16 demolished chapels of the outer court, the
  basins either side of the east approach (Offlined draws the water from the map), the roads.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap — way 598533978 (the outer gallery with its redents: body about 123 × 130 m, 150 × 152 m
  with the gopuras and corner pavilions; the French Wikipedia gives 160 × 140 m, the English 156 × 141 m),
  205585419 (the inner line of the outer gallery), 377980718 (the inner gallery, 66 × 74 m; fr: 80 × 57 m),
  relation 10925107 (ways 572387384, 785466158/61/62: the cruciform upper terrace), 572387375 (the central
  tower, 20 m across), 572387376–383 (seven face towers with their sizes), 503318833 and 576746168 (libraries),
  579869569 (platform), 785466154/5 and 579869571 (east terrace). Turned by 0.6° to the axes of the temple.
- Heights: the central tower 43 m above the ground (Wikipedia). Estimated on photographs (±15–25 %): the outer
  gallery plinth 1.0 m, wall 5.2 m, pillars 3.4 m; the inner gallery floor 3.2 m and roof ridges 8.8 m; the upper
  terrace 7.5 m; the face towers 20–27 m (faces 3.5–4.5 m high, the central ones 5.5 m); the libraries; the east
  terrace 1.8 m.
Grey sandstone with dark lichen weathering.

Axes (docs/MODEL_SPEC.md): +Y up, the main (east) front faces +Z (heading 89.4°, from the outlines of the
galleries in OSM), +X points north. Origin at the centre of the central tower (OSM way 572387375).

    python model_sources/Q654024_bayon.py   -> models/Q654024/model.glb (+ triangles and footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, cap, walls, extrude, triangulate, grid, fbm, sstep, write_glb  # noqa: E402

rng = np.random.default_rng(654024)

# ── Colours ─────────────────────────────────────────────────────────────
SAND = (0.50, 0.49, 0.45)              # grey sandstone
SAND_L = (0.58, 0.56, 0.51)            # sunlit sandstone, ledges, paving
SAND_O = (0.53, 0.51, 0.46)            # wall bodies
SAND_D = (0.22, 0.21, 0.19)            # doors, eye slits, shadowed openings
RELIEF = (0.41, 0.40, 0.36)            # the bas-relief panels
FACE = (0.57, 0.55, 0.50)
ROOF = (0.45, 0.44, 0.40)
LAT = (0.50, 0.36, 0.27)               # laterite of the platform kerb
EARTH = (0.58, 0.50, 0.38)
GRASS = (0.42, 0.52, 0.27)

# levels
F_O = 1.0                              # outer gallery floor (plinth)
F_I = 3.2                              # inner gallery floor
F_U = 7.5                              # upper terrace
TOP_C = 43.0                           # central tower
# outer gallery: inner line (wall) and outer line (pillars), model axes (x north, z east)
RI = (-55.5, 57.5, -53.5, 68.5)
RO = (-60.0, 62.0, -58.0, 71.0)
# inner gallery: outer line
GI = (-32.0, 34.0, -30.3, 43.5)


# ── Helpers (after model_sources/Q43473_angkor_wat.py) ──────────────────
def B(x0, x1, y0, y1, z0, z1, c):
    x0, x1 = sorted((x0, x1)); z0, z1 = sorted((z0, z1))
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def ccw(P):
    P = [tuple(map(float, p)) for p in P]
    a = sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))
    return P if a > 0 else P[::-1]


def cross_ring(cx, cz, lx, lz, wx, wz):
    P = [(wx, lz), (-wx, lz), (-wx, wz), (-lx, wz), (-lx, -wz), (-wx, -wz), (-wx, -lz), (wx, -lz), (wx, -wz),
         (lx, -wz), (lx, wz), (wx, wz)]
    return ccw([(cx + x, cz + z) for x, z in P])


def redent(cx, cz, h, r):
    return cross_ring(cx, cz, h, h, h - r, h - r)


def round_ring(cx, cz, r, n=16):
    return ccw([(cx + r * math.cos(2 * math.pi * (i + 0.5) / n), cz + r * math.sin(2 * math.pi * (i + 0.5) / n))
                for i in range(n)])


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
    """A prism along p0 → p1 (x, z) with the closed profile prof = [(u, y)]; faces turned outwards."""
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


def gallery(p0, p1, fl, w, eave, ridge, plinth=None, win=True):
    """A roofed gallery along p0 → p1: plinth, body, window bands (balustered windows), corbelled roof."""
    ms = []
    if plinth is not None:
        ms.append(run(p0, p1, [(-w / 2 - 0.6, plinth), (w / 2 + 0.6, plinth), (w / 2 + 0.6, fl), (-w / 2 - 0.6, fl)], SAND))
    ms.append(run(p0, p1, [(-w / 2, fl), (w / 2, fl), (w / 2, eave), (-w / 2, eave)], SAND_O))
    ms.append(run(p0, p1, [(-w / 2 - 0.25, eave - 0.45), (w / 2 + 0.25, eave - 0.45), (w / 2 + 0.25, eave + 0.05),
                           (-w / 2 - 0.25, eave + 0.05)], SAND_L, caps=False))
    if win:
        for s in (-1, 1):
            u = s * (w / 2 + 0.04)
            ms.append(run(p0, p1, [(u - 0.03, fl + 1.0), (u + 0.03, fl + 1.0), (u + 0.03, eave - 0.8), (u - 0.03, eave - 0.8)],
                          SAND_D, seg=40.0, caps=False))
    ms.append(run(p0, p1, roof_prof(w, eave, ridge), ROOF))
    return ms


def bud(t):
    t = np.clip(t, 0, 1)
    return (1 - t ** 2.1) ** 0.6 * (1 + 0.10 * np.sin(math.pi * t))


def prasat(cx, cz, y0, y1, w0, ntier=4, c=SAND, finial=True, trunc=1.0):
    """Khmer tower top (Q43473): tiers of a redented plan along a lotus-bud profile, antefixes, a lotus finial."""
    ms = []
    H = y1 - y0
    body = 0.88 * H
    for i in range(ntier):
        t0, t1 = i / ntier, (i + 0.72) / ntier
        if t0 >= trunc:
            break
        wa, wb = w0 * bud(t0), w0 * bud(t1) * 0.96
        ya, yb = y0 + body * t0, y0 + body * t1
        yc = y0 + body * (i + 1) / ntier
        ms.append(loft(redent(cx, cz, wa, wa * 0.24), ya, redent(cx, cz, wb, wb * 0.24), yb, c))
        wl = wb * 1.05
        ms.append(loft(redent(cx, cz, wl, wl * 0.24), yb, redent(cx, cz, wl, wl * 0.24), yc, SAND_L if i % 2 else c,
                       top=True))
        a = wl * 0.92
        hh = (yc - yb) * 1.8 + 0.3
        for px, pz in ((a, a), (-a, a), (a, -a), (-a, -a), (0, wl), (0, -wl), (wl, 0), (-wl, 0)):
            r = max(0.18, wl * 0.11)
            ms.append(cyl(r, 0.0, hh, c, seg=4, caps=False).R(0, math.pi / 4, 0).T(cx + px, yc, cz + pz))
    if finial and trunc >= 1.0:
        wt = w0 * bud(0.97)
        ms.append(lathe([(wt * 0.9, y0 + body), (wt * 1.05, y0 + body + 0.3 * (H - body)), (wt * 0.5, y0 + body + 0.7 * (H - body)),
                         (0.05, y1)], SAND_L, seg=8).T(cx, 0, cz))
    elif trunc < 1.0:
        k = min(ntier, int(math.ceil(trunc * ntier)))
        wl = w0 * bud((k - 1 + 0.72) / ntier) * 0.96 * 1.05
        ms.append(cap(redent(cx, cz, wl * 0.8, wl * 0.2), y0 + body * k / ntier + 0.01, SAND_D))
    return ms


def gable_roof_cross(cx, cz, lx, lz, wx, wz, eave, ridge, c=ROOF):
    return [run((cx - lx - 0.4, cz), (cx + lx + 0.4, cz), roof_prof(2 * wz, eave, ridge), c),
            run((cx, cz - lz - 0.4), (cx, cz + lz + 0.4), roof_prof(2 * wx, eave, ridge + 0.05), c)]


def pavilion(cx, cz, fl, lx, lz, wx, wz, eave, base=None, c=SAND_O, doors=True):
    """A cruciform pavilion or gopura: body, doors at the four ends, crossing roofs. Returns (meshes, ridge)."""
    ms = []
    if base is not None:
        ms.append(extrude(cross_ring(cx, cz, lx + 0.8, lz + 0.8, wx + 0.8, wz + 0.8), base, fl, SAND, top_c=SAND_L))
    ms.append(extrude(cross_ring(cx, cz, lx, lz, wx, wz), fl, eave, c, top=False))
    if doors:
        dh = fl + min(3.0, eave - fl - 0.6)
        ms += [B(cx + lx - 0.05, cx + lx + 0.06, fl, dh, cz - 0.9, cz + 0.9, SAND_D),
               B(cx - lx - 0.06, cx - lx + 0.05, fl, dh, cz - 0.9, cz + 0.9, SAND_D),
               B(cx - 0.9, cx + 0.9, fl, dh, cz + lz - 0.05, cz + lz + 0.06, SAND_D),
               B(cx - 0.9, cx + 0.9, fl, dh, cz - lz - 0.06, cz - lz + 0.05, SAND_D)]
    rr = eave + 0.55 * (wx + wz)
    ms += gable_roof_cross(cx, cz, lx, lz, wx, wz, eave, rr)
    return ms, rr


def stairs(cx, cz, ax, length, width, y0, y1, n=None, c=SAND):
    """A flight of steps going up from (cx, cz) along ax ('+z', '-z', '+x', '-x') over `length` metres."""
    n = n or max(3, int(abs(y1 - y0) / 0.4))
    ms = []
    for i in range(n):
        d0 = length * i / n
        yt = y0 + (y1 - y0) * (i + 1) / n
        if ax in ("+z", "-z"):
            s = 1 if ax == "+z" else -1
            ms.append(B(cx - width / 2, cx + width / 2, y0, yt, cz + s * d0, cz + s * length, c))
        else:
            s = 1 if ax == "+x" else -1
            ms.append(B(cx + s * d0, cx + s * length, y0, yt, cz - width / 2, cz + width / 2, c))
    return ms


def solid(V, F, c):
    """A small closed mesh with its faces turned away from its centre."""
    V = np.asarray(V, float); F = np.asarray(F, np.int64)
    cen = V.mean(0)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum("ij,ij->i", n, V[F].mean(1) - cen) < 0
    F[flip] = F[flip][:, ::-1]
    return Mesh(V, F, c)


# ── The faces ────────────────────────────────────────────────────────────
def face(H, W):
    """One face of Lokesvara, built facing +z on the plane z = 0, from y = 0 to H, W wide: the face slab, the
    diadem, arched brows, heavy closed lids over downcast eyes, the nose, the smiling lips, the ear-lobes."""
    ms = [B(-W / 2, W / 2, 0.06 * H, 0.86 * H, -0.3, 0.10, FACE),                         # face slab
          B(-W * 0.36, W * 0.36, 0.0, 0.10 * H, -0.3, 0.06, FACE),                        # chin
          B(-W / 2 - 0.15, W / 2 + 0.15, 0.84 * H, H, -0.3, 0.26, SAND_L),                # diadem
          B(-W * 0.18, W * 0.18, 0.90 * H, 1.06 * H, -0.3, 0.30, SAND_L)]                 # its central jewel
    r = 0.035 * H
    for s in (-1, 1):
        ms.append(tube([(s * 0.42 * W, 0.66 * H, 0.14), (s * 0.26 * W, 0.725 * H, 0.20), (s * 0.06 * W, 0.69 * H, 0.18)],
                       r * 1.3, FACE, seg=4))                                               # brow
        ms.append(tube([(s * 0.38 * W, 0.60 * H, 0.14), (s * 0.23 * W, 0.575 * H, 0.21), (s * 0.08 * W, 0.60 * H, 0.15)],
                       r * 1.2, FACE, seg=4))                                               # lid
        ms.append(tube([(s * 0.36 * W, 0.575 * H, 0.17), (s * 0.23 * W, 0.548 * H, 0.235), (s * 0.10 * W, 0.575 * H, 0.18)],
                       r * 0.45, SAND_D, seg=4))                                            # closed eye
        ms.append(B(s * 0.50 * W, s * 0.62 * W, 0.18 * H, 0.66 * H, -0.3, 0.05, FACE))    # ear
        ms.append(B(s * 0.52 * W, s * 0.60 * W, 0.08 * H, 0.20 * H, -0.3, 0.02, FACE))    # long lobe
    ms.append(solid([(0, 0.64 * H, 0.10), (0, 0.38 * H, 0.52), (-0.11 * W, 0.35 * H, 0.16), (0.11 * W, 0.35 * H, 0.16),
                     (0, 0.35 * H, 0.10)], [(0, 2, 1), (0, 1, 3), (2, 4, 1), (1, 4, 3), (0, 3, 4), (0, 4, 2)], FACE))  # nose
    ms.append(tube([(-0.20 * W, 0.275 * H, 0.15), (-0.09 * W, 0.245 * H, 0.22), (0, 0.255 * H, 0.24),
                    (0.09 * W, 0.245 * H, 0.22), (0.20 * W, 0.275 * H, 0.15)], r * 1.1, FACE, seg=4))   # upper lip
    ms.append(tube([(-0.18 * W, 0.262 * H, 0.17), (-0.08 * W, 0.230 * H, 0.235), (0.08 * W, 0.230 * H, 0.235),
                    (0.18 * W, 0.262 * H, 0.17)], r * 0.4, SAND_D, seg=4))                  # the smile
    ms.append(tube([(-0.13 * W, 0.205 * H, 0.15), (0, 0.19 * H, 0.22), (0.13 * W, 0.205 * H, 0.15)], r * 1.2, FACE, seg=4))  # lower lip
    return merge(ms)


def faces_on(cx, cz, y, half, H, W, dirs=(0, 1, 2, 3)):
    """Faces on the sides of a square tower tier of half-width `half`, looking +z, +x, -z, -x (dirs 0..3)."""
    base = face(H, W)
    out = []
    for d in dirs:
        ang = d * math.pi / 2
        out.append(base.copy().T(0, 0, half).R(0, ang, 0).T(cx, y, cz))
    return out


def face_tower(cx, cz, y0, top, w0, faces=True, trunc=1.0, body_k=0.30, porch=True):
    """A Bayon face tower of half-width w0 from y0 to top: the redented shrine body with its doors, a cornice,
    the tier with the four faces, then the receding tiers (prasat) to the lotus bud. trunc < 1: ruined above
    the faces (or, without faces, a broken stump)."""
    ms = []
    H = top - y0
    hb = body_k * H
    y1 = y0 + hb
    ms.append(extrude(redent(cx, cz, w0, w0 * 0.24), y0, y1, SAND_O, top=False))
    if porch:
        dh = min(2.6, hb - 0.8)
        for d in range(4):
            ang = d * math.pi / 2
            ms.append(B(-0.7, 0.7, 0.0, dh, w0 - 0.05, w0 + 0.06, SAND_D).R(0, ang, 0).T(cx, y0, cz))
    ms.append(loft(redent(cx, cz, w0 * 1.07, w0 * 0.26), y1, redent(cx, cz, w0 * 1.07, w0 * 0.26), y1 + 0.45, SAND_L, top=True))
    y1 += 0.45
    wt = w0 * 0.94
    hf = min(1.45 * wt, 0.34 * H)
    if faces:
        y2 = y1 + hf
        ms.append(extrude(redent(cx, cz, wt, wt * 0.22), y1, y2, SAND, top=False))
        ms += faces_on(cx, cz, y1 + 0.04 * hf, wt, 0.88 * hf, 1.22 * wt)
        ms.append(loft(redent(cx, cz, wt * 1.06, wt * 0.24), y2, redent(cx, cz, wt * 1.06, wt * 0.24), y2 + 0.4, SAND_L, top=True))
        y2 += 0.4
        if trunc < 1.0:
            ms.append(extrude(redent(cx, cz, wt * 0.85, wt * 0.2), y2, y2 + 1.2, SAND, top_c=SAND_D))
            return ms
        ms += prasat(cx, cz, y2, top, wt * 0.80, ntier=4)
    else:
        ms += prasat(cx, cz, y1, top, wt, ntier=5, trunc=trunc)
    return ms


# ── The ground and the outer gallery ─────────────────────────────────────
PLAT = (-76.7, 81.6, -76.8, 91.9)


def ground():
    """The cleared ground of the platform (OSM 579869569), worn grass and earth, and its low laterite kerb."""
    x0, x1, z0, z1 = PLAT
    m = grid(x0, x1, z0, z1, 32, 34, lambda X, Z: np.full_like(X, 0.06), GRASS)
    p = m.v
    n = fbm(p, 0.035, 41, 3)
    col = np.array(GRASS)[None, :] * (1 - n[:, None] * 0.7) + np.array(EARTH)[None, :] * (n[:, None] * 0.7)
    near = (p[:, 0] > RO[0] - 6) & (p[:, 0] < RO[1] + 6) & (p[:, 2] > RO[2] - 6) & (p[:, 2] < RO[3] + 6)
    col[near] = col[near] * 0.45 + np.array(EARTH) * 0.55
    m.c = col
    kerb = [walls(rect(x0, x1, z0, z1), -0.8, 0.35, LAT), walls(rect(x0 + 0.8, x1 - 0.8, z0 + 0.8, z1 - 0.8), 0.06, 0.35, LAT, hole=True),
            cap(rect(x0, x1, z0, z1), 0.35, LAT, holes=[rect(x0 + 0.8, x1 - 0.8, z0 + 0.8, z1 - 0.8)])]
    return [m] + kerb


def outer_gallery():
    ms = []
    xi0, xi1, zi0, zi1 = RI
    xo0, xo1, zo0, zo1 = RO
    # the plinth: a frame from the wall to beyond the pillars
    ms.append(extrude(rect(xo0 - 0.7, xo1 + 0.7, zo0 - 0.7, zo1 + 0.7), -1.5, F_O, SAND, holes=[rect(xi0, xi1, zi0, zi1)], top_c=SAND_L))
    ms.append(walls(rect(xo0 - 0.9, xo1 + 0.9, zo0 - 0.9, zo1 + 0.9), -0.2, 0.45, SAND_L))
    # the wall with the bas-reliefs on its outer face (towards the gallery)
    t = 1.1
    WH = 5.2
    ms.append(extrude(rect(xi0 - t, xi1 + t, zi0 - t, zi1 + t), F_O, WH, SAND_O, holes=[rect(xi0, xi1, zi0, zi1)], top_c=SAND))
    ms.append(walls(rect(xi0 - t - 0.2, xi1 + t + 0.2, zi0 - t - 0.2, zi1 + t + 0.2), WH - 0.35, WH, SAND_L))
    ms.append(walls(rect(xi0 - t - 0.05, xi1 + t + 0.05, zi0 - t - 0.05, zi1 + t + 0.05), F_O + 0.35, F_O + 3.3, RELIEF))
    ms.append(walls(rect(xi0, xi1, zi0, zi1), -1.5, F_O, SAND, hole=True))
    # pillars on the outer line with broken architraves
    def pillars(p0, p1):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = float(np.linalg.norm(p1 - p0)); tt = (p1 - p0) / L
        n = int(L // 3.1)
        tops = []
        for i in range(n + 1):
            q = p0 + tt * (L * i / n)
            if rng.random() < 0.06:
                ms.append(B(q[0] - 0.3, q[0] + 0.3, F_O, F_O + rng.uniform(0.6, 1.8), q[1] - 0.3, q[1] + 0.3, SAND))
                tops.append(None); continue
            ms.append(B(q[0] - 0.32, q[0] + 0.32, F_O, F_O + 3.4, q[1] - 0.32, q[1] + 0.32, SAND_L))
            ms.append(B(q[0] - 0.42, q[0] + 0.42, F_O + 3.4, F_O + 3.6, q[1] - 0.42, q[1] + 0.42, SAND))
            tops.append(q)
        for a, b in zip(tops[:-1], tops[1:]):
            if a is None or b is None or rng.random() < 0.3:
                continue
            ms.append(B(min(a[0], b[0]) - 0.35, max(a[0], b[0]) + 0.35, F_O + 3.6, F_O + 4.25,
                        min(a[1], b[1]) - 0.35, max(a[1], b[1]) + 0.35, SAND_O))
    xp0, xp1, zp0, zp1 = xo0 + 0.4, xo1 - 0.4, zo0 + 0.4, zo1 - 0.4
    for (a, b) in (((xp0, zp0 + 8), (xp0, -6.0)), ((xp0, 10.0), (xp0, zp1 - 8)),
                   ((xp1, zp0 + 8), (xp1, -6.0)), ((xp1, 8.0), (xp1, zp1 - 8)),
                   ((xp0 + 8, zp0), (-9.0, zp0)), ((6.0, zp0), (xp1 - 8, zp0)),
                   ((xp0 + 8, zp1), (-6.0, zp1)), ((12.0, zp1), (xp1 - 8, zp1))):
        pillars(a, b)
    # what is left of the roof: stretches next to the pavilions and gopuras
    w = (xi0 - xo0) + t * 0.0
    def roof(p0, p1, u):
        return run(p0, p1, roof_prof(4.6, F_O + 4.25, F_O + 6.6), ROOF)
    mx = (xi0 - t + xo0) / 2, (xi1 + t + xo1) / 2
    mz = (zi0 - t + zo0) / 2, (zi1 + t + zo1) / 2
    for x in mx:
        ms += [roof((x, zo0 + 7), (x, zo0 + 15), 0), roof((x, zo1 - 15), (x, zo1 - 7), 0), roof((x, 6.5), (x, 13.0), 0)]
    for z in mz:
        ms += [roof((xo0 + 7, z), (xo0 + 14, z), 0), roof((xo1 - 14, z), (xo1 - 7, z), 0), roof((-12.0, z), (-6.0, z), 0)]
    return ms


def outer_pavilions():
    ms = []
    mx = ((RI[0] - 1.1 + RO[0]) / 2, (RI[1] + 1.1 + RO[1]) / 2)
    mz = ((RI[2] - 1.1 + RO[2]) / 2, (RI[3] + 1.1 + RO[3]) / 2)
    # corner pavilions, their towers broken (no faces left)
    for x in mx:
        for z in mz:
            m, rr = pavilion(x, z, F_O, 7.5, 7.5, 3.4, 3.4, F_O + 5.0, base=-1.5)
            ms += m
            ms += face_tower(x, z, rr - 0.6, rr + 10.0, 2.9, faces=False, trunc=0.45, porch=False)
    # gopuras (OSM: east x -1.3…7.1 to z 81.6, west to z -67.3, north to x 80 with its steps, south to x -70.4)
    gop = [((2.9, mz[1]), 10.0, 11.8, 4.2, 3.6, "+z", 81.6),
           ((-1.4, mz[0]), 10.0, 11.0, 5.0, 3.6, "-z", -67.3),
           ((mx[1], 0.8), 12.6, 9.5, 3.6, 5.0, "+x", 73.0),
           ((mx[0], 2.1), 12.6, 9.5, 3.6, 5.0, "-x", -70.4)]
    for (cx, cz), lx_or_lz, l2, wa, wb, ax, end in gop:
        if ax in ("+z", "-z"):
            m, rr = pavilion(cx, cz, F_O, l2, lx_or_lz, wa, wb, F_O + 5.6, base=-1.5)
        else:
            m, rr = pavilion(cx, cz, F_O, lx_or_lz, l2, wb, wa, F_O + 5.6, base=-1.5)
        ms += m
        ms += face_tower(cx, cz, rr - 0.8, rr + 12.0, 3.1, trunc=0.5, porch=False)
        s = 1 if ax[0] == "+" else -1
        if ax[1] == "z":
            ms += stairs(cx, end + s * 2.4, "-z" if s > 0 else "+z", 2.4, 4.0, 0.0, F_O, 3)
        else:
            ms += stairs(end + s * 2.4, cz, "-x" if s > 0 else "+x", 2.4, 4.0, 0.0, F_O, 3)
    # the north porch with its steps out to x = 80 (OSM)
    ms.append(B(73.0, 79.0, -1.5, F_O - 0.1, -4.0, 5.5, SAND))
    ms += stairs(80.0, 0.8, "-x", 1.0, 5.0, 0.0, F_O - 0.1, 2)
    return ms


def libraries():
    """The two libraries of the outer court (OSM ways 503318833, 576746168): on a base, gabled, with a porch."""
    ms = []
    for cx, cz, hx, hz in ((-35.0, 56.3, 4.7, 7.1), (46.2, 53.2, 4.8, 7.4)):
        ms.append(extrude(rect(cx - hx, cx + hx, cz - hz, cz + hz), -1.0, 1.5, SAND, top_c=SAND_L))
        ms.append(extrude(rect(cx - hx + 0.9, cx + hx - 0.9, cz - hz + 0.9, cz + hz - 0.9), 1.5, 5.4, SAND_O, top=False))
        ms.append(run((cx, cz - hz + 0.5), (cx, cz + hz - 0.5), roof_prof(2 * hx - 1.8, 5.4, 8.2), ROOF))
        ms.append(B(cx - 1.6, cx + 1.6, 1.5, 6.2, cz - hz - 1.4, cz - hz + 1.0, SAND_O))           # west porch
        ms.append(B(cx - 0.6, cx + 0.6, 1.5, 4.0, cz - hz - 1.45, cz - hz - 1.35, SAND_D))
        ms += stairs(cx, cz - hz - 1.4 - 2.0, "+z", 2.0, 2.6, 0.0, 1.5, 4)
        for s in (-1, 1):                                                               # side windows
            for k in (-1, 0, 1):
                ms.append(B(cx + s * (hx - 0.9) - 0.05, cx + s * (hx - 0.9) + 0.05, 2.4, 4.4, cz + k * 3.6 - 0.6,
                            cz + k * 3.6 + 0.6, SAND_D))
    return ms


# ── The inner gallery ────────────────────────────────────────────────────
def inner_gallery():
    ms = []
    x0, x1, z0, z1 = GI
    # the raised base with its mouldings; the courts inside at the gallery floor
    ms.append(extrude(rect(x0 - 1.4, x1 + 1.4, z0 - 1.4, z1 + 1.4), -1.5, 1.2, SAND, top_c=SAND_L))
    ms.append(loft(rect(x0 - 1.0, x1 + 1.0, z0 - 1.0, z1 + 1.0), 1.2, rect(x0 - 0.4, x1 + 0.4, z0 - 0.4, z1 + 0.4), 1.9, SAND_L))
    ms.append(extrude(rect(x0 - 0.4, x1 + 0.4, z0 - 0.4, z1 + 0.4), 1.9, F_I, SAND, top_c=SAND_D))
    w = 4.6
    gx0, gx1, gz0, gz1 = x0 + w / 2, x1 - w / 2, z0 + w / 2, z1 - w / 2
    E, R = F_I + 3.6, F_I + 5.6
    for p0, p1 in (((gx0, gz0 - w / 2), (gx0, gz1 + w / 2)), ((gx1, gz0 - w / 2), (gx1, gz1 + w / 2)),
                   ((gx0 + w / 2, gz0), (gx1 - w / 2, gz0)), ((gx0 + w / 2, gz1), (gx1 - w / 2, gz1))):
        ms += gallery(p0, p1, F_I, w, E, R)
    towers = []
    # the doubled corners: a cruciform pavilion with a face tower
    for x in (gx0, gx1):
        for z in (gz0, gz1):
            m, rr = pavilion(x, z, F_I, 5.4, 5.4, 3.0, 3.0, E + 0.4)
            ms += m
            towers.append((x, z, rr - 0.5, 21.5, 2.9))
    # the axial gopuras (OSM: north arm z 1.85, south 4.55, west x -1.1, east 0) with their outer steps
    for (cx, cz), ax in (((gx1, 1.85), "+x"), ((gx0, 4.55), "-x"), ((-1.1, gz0), "-z"), ((0.0, gz1), "+z")):
        if ax[1] == "x":
            m, rr = pavilion(cx, cz, F_I, 4.6, 6.4, 3.4, 3.0, E + 0.8)
        else:
            m, rr = pavilion(cx, cz, F_I, 6.4, 4.6, 3.0, 3.4, E + 0.8)
        ms += m
        towers.append((cx, cz, rr - 0.5, 23.0, 3.1))
        s = 1 if ax[0] == "+" else -1
        if ax[1] == "x":
            ms += stairs(cx + s * (4.6 + 3.6), cz, "-x" if s > 0 else "+x", 3.6, 3.6, 0.0, F_I, 8)
        else:
            ms += stairs(cx, cz + s * (4.6 + 3.6), "-z" if s > 0 else "+z", 3.6, 3.6, 0.0, F_I, 8)
    # towers between the corners and the gopuras
    for x in (gx0, gx1):
        for z in (-13.0, 22.5):
            m, rr = pavilion(x, z, F_I, 3.4, 3.6, 2.8, 2.8, E + 0.5, doors=False)
            ms += m
            towers.append((x, z, rr - 0.5, 20.5, 2.7))
    for z in (gz0, gz1):
        for x in (-15.0, 16.5):
            m, rr = pavilion(x, z, F_I, 3.6, 3.4, 2.8, 2.8, E + 0.5, doors=False)
            ms += m
            towers.append((x, z, rr - 0.5, 20.5, 2.7))
    for cx, cz, y0, top, w0 in towers:
        ms += face_tower(cx, cz, y0, top + rng.uniform(-0.8, 0.8), w0, porch=False, body_k=0.12)
    return ms


# ── The upper terrace and the central sanctuary ──────────────────────────
UPPER = [(23.1, 13.7), (16.4, 13.9), (16.4, 25.9), (9.7, 25.9), (9.8, 38.5), (-9.7, 38.5), (-9.8, 26.2),
         (-15.4, 26.2), (-15.5, 15.5), (-27.0, 15.4), (-27.0, -6.2), (-15.8, -6.3), (-15.9, -14.8), (-9.0, -14.9),
         (-9.1, -25.3), (6.9, -25.3), (7.0, -15.4), (13.5, -15.4), (13.5, -10.1), (29.0, -10.1), (29.0, 13.8)]


def upper_terrace():
    ms = []
    P = ccw(UPPER)
    ms.append(extrude(P, F_I - 0.2, F_U - 0.5, SAND, top=False))
    from meshkit import offset
    ms.append(loft(P, F_U - 0.5, offset(P, 0.35), F_U - 0.15, SAND_L))
    ms.append(extrude(offset(P, 0.35), F_U - 0.15, F_U, SAND_L, top_c=SAND))
    # stairs from the courts up to the terrace, on the four corners of the core
    for (cx, cz, ax) in ((16.4, 20.0, "+x"), (-15.5, 21.0, "-x"), (13.5, -12.8, "+x"), (-15.9, -10.5, "-x")):
        s = 1 if ax[0] == "+" else -1
        ms += stairs(cx + s * 3.4, cz, "-x" if s > 0 else "+x", 3.4, 2.2, F_I, F_U, 10)
    # towers of the terrace (OSM building:parts and the plan), half-widths, tops
    T = [((17.3, 1.0), 3.5, 26.0), ((-18.7, 0.0), 3.6, 26.0), ((0.5, -18.6), 3.5, 26.0), ((0.1, 17.8), 3.7, 26.5),
         ((0.4, 28.7), 3.4, 25.0), ((10.2, 17.0), 2.5, 22.5), ((-9.9, 19.1), 2.5, 22.5),
         ((12.5, -11.5), 2.6, 23.0), ((-12.5, -11.0), 2.6, 23.0), ((12.6, 9.2), 2.5, 22.0), ((-12.6, 9.4), 2.5, 22.0),
         ((7.0, 34.5), 2.4, 21.0), ((-7.0, 34.5), 2.4, 21.0)]
    # galleries joining them: the cross galleries to the axial towers and on to the inner gopuras
    gal = [((9.0, 0.5), (14.2, 0.9)), ((20.7, 1.2), (29.2, 1.8)), ((-9.0, 0.3), (-15.2, 0.1)), ((-22.2, 0.5), (-27.4, 4.5)),
           ((0.3, -9.0), (0.4, -15.2)), ((0.6, -22.0), (-1.0, -25.6)), ((0.0, 9.0), (0.1, 14.2)), ((0.2, 21.4), (0.3, 25.4)),
           ((0.4, 32.0), (0.1, 38.6)), ((10.2, 13.3), (10.2, 3.6)), ((-9.9, 15.4), (-9.9, 3.6)), ((7.0, 28.8), (3.6, 28.8)),
           ((-7.0, 28.8), (-3.6, 28.8))]
    for p0, p1 in gal:
        ms += gallery(p0, p1, F_U, 3.8, F_U + 3.0, F_U + 4.8, win=False)
    for (cx, cz), w0, top in T:
        ms += face_tower(cx, cz, F_U, top, w0, body_k=0.22)
    return ms


def central_tower():
    """The round central sanctuary (OSM 572387375, 20 m across) with eight radiating chapels, the round tiers,
    a tier with four large faces and the stepped top to 43 m."""
    ms = []
    y0 = F_U
    ms.append(extrude(round_ring(0, 0, 10.4, 16), y0 - 0.5, y0 + 0.5, SAND, top_c=SAND_L))
    ms.append(extrude(round_ring(0, 0, 9.6, 16), y0 + 0.5, y0 + 9.0, SAND_O, top=False))
    ms.append(loft(round_ring(0, 0, 10.0, 16), y0 + 9.0, round_ring(0, 0, 10.0, 16), y0 + 9.6, SAND_L, top=True))
    # radiating chapels: little shrines with gabled porches all round
    for k in range(8):
        ang = k * math.pi / 4
        ch = merge([B(-2.4, 2.4, 0.0, 6.4, 6.0, 12.6, SAND_O),
                    B(-1.0, 1.0, 0.0, 3.0, 12.6, 12.7, SAND_D),
                    run((0.0, 6.0), (0.0, 13.0), roof_prof(4.8, 6.4, 8.6), ROOF)])
        ms.append(ch.R(0, ang, 0).T(0, y0, 0))
    # round tiers
    rs = [(y0 + 9.6, 8.8), (y0 + 12.2, 7.9), (y0 + 14.6, 7.1), (y0 + 16.8, 6.4)]
    for (ya, ra), (yb, rb) in zip(rs[:-1], rs[1:]):
        ms.append(loft(round_ring(0, 0, ra, 16), ya, round_ring(0, 0, rb * 1.02, 16), yb - 0.4, SAND))
        ms.append(loft(round_ring(0, 0, rb * 1.08, 16), yb - 0.4, round_ring(0, 0, rb * 1.08, 16), yb, SAND_L, top=True))
        for k in range(16):                                                        # antefixes
            a = 2 * math.pi * k / 16
            ms.append(cyl(0.35, 0.0, 1.4, SAND, seg=4, caps=False).T(rb * 1.02 * math.cos(a), yb, rb * 1.02 * math.sin(a)))
    # the face tier (the round mass is carved into four faces towards the cardinal points)
    yf = y0 + 16.8
    hf = 6.0
    wt = 5.7
    ms.append(extrude(redent(0, 0, wt, wt * 0.22), yf, yf + hf, SAND, top=False))
    ms += faces_on(0, 0, yf + 0.2, wt, 0.9 * hf, 1.25 * wt)
    ms.append(loft(redent(0, 0, wt * 1.06, wt * 0.24), yf + hf, redent(0, 0, wt * 1.06, wt * 0.24), yf + hf + 0.5, SAND_L, top=True))
    ms += prasat(0, 0, yf + hf + 0.5, TOP_C, wt * 0.82, ntier=6)
    return ms


# ── The east terrace ─────────────────────────────────────────────────────
def naga_rail(p0, p1, y, heads=(True, True)):
    ms = [tube([(p0[0], y + 0.85, p0[1]), (p1[0], y + 0.85, p1[1])], 0.3, SAND, seg=6)]
    d = math.dist(p0, p1)
    n = max(2, int(d // 2.6))
    for i in range(n + 1):
        x = p0[0] + (p1[0] - p0[0]) * i / n; z = p0[1] + (p1[1] - p0[1]) * i / n
        ms.append(B(x - 0.2, x + 0.2, y, y + 0.7, z - 0.2, z + 0.2, SAND_L))
    for end, (q, o) in enumerate(((p0, p1), (p1, p0))):
        if not heads[end]:
            continue
        dz = np.subtract(q, o); dz = dz / np.linalg.norm(dz)
        ang = math.atan2(dz[0], dz[1])
        hood = [tube([(0, y + 0.85, -0.6), (0, y + 1.6, 0.3), (0, y + 2.3, 0.5)], 0.36, SAND, seg=6)]
        prof = [(0.0, y + 1.5)] + [(1.2 * math.sin(math.pi * (k / 8 - 0.5)), y + 1.5 + 1.5 * math.cos(math.pi * (k / 8 - 0.5)))
                                   for k in range(9)]
        hood.append(run((0.0, 0.35), (0.0, 0.65), prof, SAND))
        for h in hood:
            ms.append(h.R(0, ang, 0).T(q[0], 0, q[1]))
    return ms


def lion(x, z, y, ang):
    m = merge([B(-0.6, 0.6, 0.0, 0.9, -0.9, 0.9, SAND), B(-0.5, 0.5, 0.9, 2.0, 0.1, 0.95, SAND),
               B(-0.45, 0.45, 1.7, 2.3, 0.7, 1.25, SAND_L)])
    return m.R(0, ang, 0).T(x, y, z)


def east_terrace():
    """The entrance terrace (OSM relation 10925106, z 98–151) and a lower causeway to the east gopura."""
    ms = []
    h = 1.8
    xc = 4.0
    parts = [(xc - 7.5, xc + 7.5, 98.3, 128.2), (xc - 12.0, xc + 12.0, 128.0, 144.0), (xc - 4.2, xc + 4.2, 143.8, 151.2)]
    for x0, x1, z0, z1 in parts:
        ms.append(extrude(rect(x0, x1, z0, z1), -1.0, h - 0.35, SAND))
        ms.append(loft(rect(x0, x1, z0, z1), h - 0.35, rect(x0 - 0.3, x1 + 0.3, z0 - 0.3, z1 + 0.3), h - 0.1, SAND_L))
        ms.append(extrude(rect(x0 - 0.3, x1 + 0.3, z0 - 0.3, z1 + 0.3), h - 0.1, h, SAND_L, top_c=SAND_L))
    # the lower causeway from the gopura steps to the terrace (not in OSM: estimated)
    ms.append(extrude(rect(xc - 4.5, xc + 4.5, 83.8, 98.4), -1.0, 0.9, SAND, top_c=SAND_L))
    ms += stairs(xc, 98.3 - 0.01, "-z", 0.01, 6.0, 0.9, 0.9, 1)
    ms += stairs(xc, 98.4 - 2.2, "+z", 2.2, 6.0, 0.9, h, 3)
    # steps down at the east end and on the sides of the cross
    ms += stairs(xc, 151.2 + 3.0, "-z", 3.0, 6.0, 0.0, h, 5)
    for s in (-1, 1):
        ms += stairs(xc + s * 12.0 + s * 3.0, 136.0, "-x" if s > 0 else "+x", 3.0, 5.0, 0.0, h, 5)
        ms += naga_rail((xc + s * 7.0, 100.0), (xc + s * 7.0, 127.5), h, heads=(True, True))
        ms.append(lion(xc + s * 3.6, 150.3, h, 0.0))
        ms.append(lion(xc + s * 3.0, 97.6, h, math.pi))
    return ms


# ── Build ────────────────────────────────────────────────────────────────
def weather(m, seed, amount=0.5):
    """Grey sandstone with patches, dark lichen streaks running down, darker low down."""
    p = m.v
    k = 0.86 + 0.24 * fbm(p, 0.11, seed, 3)
    st = sstep(0.40, 0.66, fbm(p, (0.30, 0.035, 0.30), seed + 5, 3))
    pa = sstep(0.42, 0.72, fbm(p, 0.045, seed + 9, 2))
    low = sstep(3.0, 0.0, p[:, 1]) * 0.25
    a = np.clip(amount * (0.85 * st + 0.65 * pa) + low, 0, 0.85)[:, None]
    dark = np.array([0.16, 0.17, 0.14])
    m.c = np.clip(m.c * k[:, None] * (1 - a) + dark * a, 0, 1)
    return m


def build():
    m_ground = merge(ground())
    m_outer = weather(merge(outer_gallery() + outer_pavilions()), 3, 0.8)
    m_lib = weather(merge(libraries()), 5, 0.8)
    m_inner = weather(merge(inner_gallery()), 7, 0.85)
    m_upper = weather(merge(upper_terrace() + central_tower()), 9, 0.9)
    m_east = weather(merge(east_terrace()), 11, 0.7)
    return [("temple_upper", m_upper), ("inner_gallery", m_inner), ("outer_gallery", m_outer), ("libraries", m_lib),
            ("east_terrace", m_east), ("ground", m_ground)]


FOOTPRINT = [(PLAT[0] - 1, PLAT[2] - 1), (PLAT[1] + 1, PLAT[2] - 1), (PLAT[1] + 1, PLAT[3] + 1),
             (19.0, PLAT[3] + 1), (19.0, 155.5), (-11.0, 155.5), (-11.0, PLAT[3] + 1), (PLAT[0] - 1, PLAT[3] + 1)]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q654024"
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
