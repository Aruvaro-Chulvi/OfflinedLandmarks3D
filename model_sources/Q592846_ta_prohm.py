"""
Ta Prohm (Q592846), Angkor, Siem Reap, Cambodia — the royal monastery of Jayavarman VII, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: founded in 1186 (stele) by the Khmer king Jayavarman VII (died c. 1218) as the Buddhist monastery
Rajavihara, enlarged until the late 13th century; the architects are not known. Public domain.

What is modelled (a flat temple of five enclosures, left by the EFEO as it was found, under the forest):
- The temple proper, after OpenStreetMap: the third enclosure (relation 3047908: a galleried rectangle about
  102 × 112 m with a pillared outer aisle, corner pavilions with broken towers, the east and west gopuras with
  towers and the north and south gopuras), the second enclosure (galleries with corner towers and four gopuras),
  the first enclosure with its four corner towers in quincunx round the central sanctuary, the cross galleries
  on the axes, the long east hall with its transept and towers, the west corridors with their pavilions out to
  the fourth enclosure, the north and south satellite temples, the library (south-east), the small shrines and
  halls of the courts.
- Many galleries partly or wholly collapsed (roofless stretches, broken walls), and piles of fallen blocks in
  the courts and along the galleries.
- The Hall of Dancers between the third and fourth eastern gopuras (OSM way 228147013).
- The fourth enclosure (relation 3047907): its laterite wall, the row of small laterite cells along its inner
  side (OSM buildings, about 4 × 7 m; their nature is uncertain), the east and west gopuras with ruined towers,
  and the moats and swamps inside and outside it (OSM ways 228147014–228147019) as wet hollows, with the
  causeways on the axis.
- The outer (fifth) laterite wall, about 1000 × 650 m and 3 m high (OSM ways 205583457, 447853604, 447853828,
  651418495, 651418496: the north-east corner ruined), with the west and east gopuras crowned by face towers
  (OSM way 785451840, node 9818976823) and the ruined north and south gates.
- The trees that made Ta Prohm famous: giant silk-cotton / thitpok trees (Tetrameles nudiflora) 30–40 m high,
  with pale smooth trunks and buttress roots that run over the walls and roofs, and strangler figs wrapping the
  stones with their roots — at the trees mapped in OSM plus a few more where the photographs show them —, and
  many smaller trees of the forest in the courts, the moats and on the banks; saplings on the roofs.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap, turned by 2.5° to the axes of the temple (long axes of ways 228146902, 228147026: 87.4–87.5°).
- Heights estimated on Commons photographs (±20–30 %): galleries 3.5–4 m to the eaves and 5–5.8 m to the ridge;
  the central sanctuary 14 m; the towers of the gopuras 11–13 m; the face towers of the outer gopuras 13 m;
  corner towers 9–11 m; the outer wall 3 m (OSM height); the wall of the fourth enclosure 3.2 m.
Grey sandstone weathered with dark lichen and green moss; laterite walls, reddish brown.

Axes (docs/MODEL_SPEC.md): +Y up, the main (east) front faces +Z (heading 87.5°), +X points north (2.5° west of
north). Origin at the central sanctuary.

    python model_sources/Q592846_ta_prohm.py   -> models/Q592846/model.glb (+ triangles and footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, cap, walls, extrude, triangulate, grid, fbm, noise3, sstep, crumple, write_glb  # noqa: E402

rng = np.random.default_rng(592846)

# ── Colours ─────────────────────────────────────────────────────────────
SAND = (0.56, 0.54, 0.48)              # grey sandstone
SAND_L = (0.64, 0.62, 0.55)            # sunlit sandstone, ledges
SAND_O = (0.60, 0.57, 0.50)            # wall bodies
SAND_D = (0.20, 0.19, 0.17)            # doors and openings
FACE = (0.57, 0.55, 0.50)
ROOF = (0.50, 0.48, 0.43)
LAT = (0.50, 0.34, 0.25)               # laterite
LAT_D = (0.38, 0.27, 0.20)
EARTH = (0.42, 0.35, 0.25)             # leaf litter
GRASS = (0.36, 0.44, 0.22)
SWAMP = (0.24, 0.30, 0.16)
WATER = (0.17, 0.21, 0.14)
BARK_PALE = (0.80, 0.78, 0.71)         # Tetrameles: pale, smooth, silvery
BARK_FIG = (0.56, 0.53, 0.46)
FOL_T = (0.30, 0.42, 0.20)             # light, open crowns of Tetrameles
FOL_F = (0.17, 0.29, 0.13)             # dense dark figs
FOL_W = [(0.20, 0.33, 0.15), (0.24, 0.37, 0.17), (0.17, 0.30, 0.14), (0.27, 0.38, 0.19)]


# ── Helpers (from model_sources/Q654024_bayon.py, after Q43473_angkor_wat.py) ──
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


# ── Tree parts (from model_sources/Q953919_casita_del_infante.py) ─────────
def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def blob(cx, cy, cz, r, flat, col, seed, seg=9, rings=5):
    m = sphere(r, col, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.32, 1.3 / r, seed)
    m.T(cx, cy, cz)
    c = np.asarray(col, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, c), 0, 1)
    return m.paint(tint)


def limb(p0, p1, r0, r1, col, seg=6, bend=0.0, n=3):
    """A bough or trunk from p0 to p1, tapering from r0 to r1, with a slight bend upwards."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    out = []
    pts = [p0 + (p1 - p0) * t + np.array([0, bend * math.sin(math.pi * t), 0]) for t in np.linspace(0, 1, n + 1)]
    for k in range(n):
        r = r0 + (r1 - r0) * (k + 0.5) / n
        out.append(tube([pts[k], pts[k + 1]], r, col, seg))
    return out


def bark(col, seed):
    rr = np.random.default_rng(seed)
    return tuple(np.clip(np.asarray(col) * (0.92 + 0.16 * rr.random()), 0, 1))



# ── Ruins ────────────────────────────────────────────────────────────────
def rubble(cx, cz, y, spread, n, seed, c=SAND, heap=1.4):
    """A pile of fallen blocks: tilted ashlars heaped higher in the middle."""
    rr = np.random.default_rng(seed)
    ms = []
    for k in range(n):
        a = rr.uniform(0, 2 * math.pi)
        d = spread * math.sqrt(rr.random())
        sx, sy, sz = rr.uniform(0.6, 1.5), rr.uniform(0.35, 0.7), rr.uniform(0.45, 0.9)
        yy = y + heap * (1 - d / (spread + 1e-6)) * rr.random() - 0.15
        col = tuple(np.clip(np.asarray(c) * rr.uniform(0.8, 1.1), 0, 1))
        b = box(sx, sy, sz, col).R(rr.normal(0, 0.25), rr.uniform(0, math.pi), rr.normal(0, 0.25))
        ms.append(b.T(cx + d * math.cos(a), yy, cz + d * math.sin(a)))
    return ms


def ruined_gallery(p0, p1, fl, w, eave, ridge, seed, intact=0.6, piece=6.0, center=None, aisle=0.0):
    """A gallery along p0 → p1 on its plinth, cut into pieces: whole (body, windows, corbelled roof), roofless
    with broken walls, or fallen into a heap of blocks. aisle > 0: a pillared half-gallery on the outer side
    (away from `center`) with its lean-to roof."""
    rr = np.random.default_rng(seed)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    t = (p1 - p0) / L
    nrm = np.array([-t[1], t[0]])
    so = 1.0
    if center is not None and float(np.dot(nrm, (p0 + p1) / 2 - np.asarray(center, float))) < 0:
        so = -1.0
    wo = w / 2 + (aisle if aisle > 0 else 0.0)
    ms = [run(p0, p1, [(-w / 2 - 0.5 - (aisle if so < 0 else 0), -0.8), (w / 2 + 0.5 + (aisle if so > 0 else 0), -0.8),
                       (w / 2 + 0.5 + (aisle if so > 0 else 0), fl), (-w / 2 - 0.5 - (aisle if so < 0 else 0), fl)],
              SAND, seg=40.0)]
    n = max(1, int(round(L / piece)))
    for i in range(n):
        a = p0 + (p1 - p0) * i / n
        b = p0 + (p1 - p0) * (i + 1) / n
        mid = (a + b) / 2
        r = rr.random()
        if r < intact:
            ms += gallery(a, b, fl, w, eave, ridge)
            if aisle > 0:
                u = so * (w / 2 + aisle - 0.35)
                for q in (a + (b - a) * 0.25, a + (b - a) * 0.75):
                    pc = q + nrm * u
                    ms.append(B(pc[0] - 0.3, pc[0] + 0.3, fl, eave - 0.9, pc[1] - 0.3, pc[1] + 0.3, SAND_L))
                if rr.random() < 0.75:
                    ms.append(run(a, b, [(so * (w / 2), eave - 0.4), (so * (w / 2 + aisle + 0.2), eave - 0.95),
                                         (so * (w / 2 + aisle + 0.2), eave - 0.65), (so * (w / 2), eave + 0.1)], ROOF))
        elif r < intact + 0.22:
            for s in (-1, 1):
                top = fl + rr.uniform(1.0, eave - fl)
                ms.append(run(a, b, [(s * w / 2 - 0.35, fl), (s * w / 2 + 0.35, fl), (s * w / 2 + 0.35, top),
                                     (s * w / 2 - 0.35, top)], SAND_O))
            ms += rubble(mid[0], mid[1], fl, w * 0.5, 5, seed * 31 + i, SAND, 0.8)
        else:
            ms += rubble(mid[0], mid[1], fl - 0.4, w * 0.7 + 1.0, 9, seed * 31 + i, SAND, 1.6)
    return ms


def tower(cx, cz, y0, top, w0, trunc=1.0, body_k=0.36):
    """A Khmer tower without faces (body, cornice, receding tiers and lotus bud); trunc < 1: broken."""
    return face_tower(cx, cz, y0, top, w0, faces=False, trunc=trunc, body_k=body_k, porch=False)


def ring_galleries(x0, x1, z0, z1, fl, w, eave, ridge, seed, intact, aisle=0.0, gaps=()):
    """Four galleries along the centre lines of a rectangle; gaps = [(axis, value, half)] left for gopuras."""
    ms = []
    sides = [((x0, z0), (x0, z1)), ((x1, z0), (x1, z1)), ((x0, z0), (x1, z0)), ((x0, z1), (x1, z1))]
    for k, (p, q) in enumerate(sides):
        cuts = [(p, q)]
        for g in gaps:
            nc = []
            for a, b in cuts:
                if k < 2 and g[0] == "z" and abs(a[0] - g[3]) < 1e-6 and min(a[1], b[1]) < g[1] < max(a[1], b[1]):
                    nc += [(a, (a[0], g[1] - g[2])), ((a[0], g[1] + g[2]), b)]
                elif k >= 2 and g[0] == "x" and abs(a[1] - g[3]) < 1e-6 and min(a[0], b[0]) < g[1] < max(a[0], b[0]):
                    nc += [(a, (g[1] - g[2], a[1])), ((g[1] + g[2], a[1]), b)]
                else:
                    nc.append((a, b))
            cuts = nc
        for j, (a, b) in enumerate(cuts):
            if math.dist(a, b) > 1.0:
                ms += ruined_gallery(a, b, fl, w, eave, ridge, seed + 7 * k + j, intact,
                                     center=((x0 + x1) / 2, (z0 + z1) / 2), aisle=aisle)
    return ms


# ── The ground: forest floor, swamps and moats (OSM ways 228147014–19, 228146902) ──
GX0, GX1, GZ0, GZ1 = -158.6, 157.8, -161.0, 172.2


def inr(X, Z, x0, x1, z0, z1):
    return (X > x0) & (X < x1) & (Z > z0) & (Z < z1)


def wet(X, Z):
    """0 dry, 1 inner swamps and basins, 2 outer moat."""
    out = np.zeros_like(X)
    moat = inr(X, Z, -150.5, 149.7, -153.0, 164.1) & ~inr(X, Z, -117.4, 116.6, -119.5, 130.8)
    moat &= ~inr(X, Z, -4.2, 4.0, -160, -119) & ~inr(X, Z, -24.0, 23.3, 129, 170)
    inner = (inr(X, Z, -96.9, -27.6, -96.9, -75.8) | inr(X, Z, -96.9, -75.8, -96.9, 106.4) | inr(X, Z, -96.9, -71.2, 85.3, 106.4)
             | inr(X, Z, 29.3, 95.9, -97.0, -75.9) | inr(X, Z, 74.8, 95.9, -97.0, 106.1) | inr(X, Z, 53.8, 95.9, 85.1, 106.2)
             | inr(X, Z, -64.6, -45.3, 85.2, 106.3) | inr(X, Z, 29.0, 48.3, 85.1, 106.2))
    out[inner] = 1
    out[moat] = 2
    return out


def ground():
    def h(X, Z):
        wv = wet(X, Z)
        return np.where(wv == 2, 0.04, np.where(wv == 1, 0.08, 0.3))
    m = grid(GX0, GX1, GZ0, GZ1, 60, 64, h, EARTH)
    p = m.v
    n = fbm(p, 0.03, 41, 3)
    wv = wet(p[:, 0], p[:, 2])
    col = np.array(EARTH)[None, :] * (1 - n[:, None] * 0.8) + np.array(GRASS)[None, :] * (n[:, None] * 0.8)
    col[wv == 1] = np.array(SWAMP) * (0.85 + 0.3 * n[wv == 1, None])
    col[wv == 2] = np.array(WATER) * (0.8 + 0.4 * n[wv == 2, None]) + np.array(SWAMP) * 0.25 * n[wv == 2, None]
    m.c = np.clip(col, 0, 1)
    # the causeways' laterite kerbs and the bank of the outer moat
    ms = [m]
    for z0, z1, hw in ((-160.0, -119.0, 4.0), (130.0, 170.0, 6.0)):
        ms.append(extrude(rect(-hw, hw, z0, z1), -0.5, 0.45, LAT, top_c=EARTH))
    return ms


# ── Enclosure IV: laterite wall, inner cells, gopuras (relation 3047907) ──
CELLS = [  # (x, z, size along x, size along z) — OSM buildings 228146911…228147012
    (-108.1, -108.0, 4.0, 6.9), (-107.9, 117.8, 4.0, 6.9), (106.7, -108.2, 4.0, 6.9), (106.9, 117.5, 4.0, 6.9)]
CELLS += [(-106.6, -95.8 + 8.458 * k, 6.9, 4.0) for k in range(25)]
CELLS += [(105.3, -96.0 + 8.454 * k, 6.9, 4.0) for k in range(25)]
CELLS += [(-99.8 + 8.25 * k, -108.0, 4.0, 6.9) for k in range(10)] + [(24.1 + 8.27 * k, -108.2, 4.0, 6.9) for k in range(10)]
CELLS += [(-99.7 + 8.27 * k, 117.7, 4.0, 6.9) for k in range(10)] + [(32.5 + 8.29 * k, 117.5, 4.0, 6.9) for k in range(9)]


def enclosure_iv():
    ms = []
    X0, X1, Z0, Z1 = -113.6, 113.7, -115.5, 124.3
    t = 2.2
    # the wall in four runs, open at the gopuras
    prof = [(-t / 2, -1.0), (t / 2, -1.0), (t / 2, 2.9), (t / 2 - 0.25, 3.2), (-t / 2 + 0.25, 3.2), (-t / 2, 2.9)]
    xm, xM, zm, zM = X0 + t / 2, X1 - t / 2, Z0 + t / 2, Z1 - t / 2
    for a, b in (((xm, zm), (xm, zM)), ((xM, zm), (xM, zM)), ((xm, zm), (-17.4, zm)), ((17.4, zm), (xM, zm)),
                 ((xm, zM), (-16.8, zM)), ((16.8, zM), (xM, zM))):
        ms.append(run(a, b, prof, LAT, seg=60.0))
    # breaches with fallen laterite
    for k, (x, z) in enumerate(((-113.0, -60.0), (112.6, 40.0), (60.0, 123.5), (-70.0, -114.6))):
        ms += rubble(x, z, 0.0, 3.0, 7, 400 + k, LAT, 1.2)
    # the cells along its inner side (low laterite chambers, mostly ruined)
    for k, (x, z, dx, dz) in enumerate(CELLS):
        hh = 2.4 if rng.random() < 0.55 else rng.uniform(0.8, 1.8)
        ms.append(B(x - dx / 2, x + dx / 2, -0.6, hh, z - dz / 2, z + dz / 2, LAT_D if k % 3 else LAT))
        if hh > 2.0:
            ms.append(B(x - dx / 2 - 0.15, x + dx / 2 + 0.15, hh, hh + 0.3, z - dz / 2 - 0.15, z + dz / 2 + 0.15, LAT))
    # east gopura (OSM: x ±16.8 wings, centre ±3.6 out to z 137.9; inner porch to z 108.6) and west gopura
    for cz, lx, lz, wx, wz, top, tr in ((123.0, 15.0, 12.0, 3.6, 2.9, 12.5, 0.65), (-116.0, 16.0, 9.5, 2.4, 2.6, 12.0, 0.55)):
        m, rr = pavilion(0.0, cz, 0.6, lx, lz, wx, wz, 4.3, base=-1.0)
        ms += m
        ms += tower(0.0, cz, rr - 0.6, top, 2.7, trunc=tr)
        ms += rubble(2.0, cz + (lz + 3.0) * (1 if cz > 0 else -1), 0.0, 2.5, 8, int(abs(cz)), SAND, 1.2)
    ms += stairs(0.0, 135.0 + 2.6, "-z", 2.6, 3.4, 0.0, 0.6, 3)
    ms += stairs(0.0, -125.5 - 2.4, "+z", 2.4, 3.4, 0.0, 0.6, 3)
    return ms


# ── Enclosure III and what is inside (relation 3047908) ──────────────────
def enclosure_iii():
    ms = []
    FL, E, R = 0.7, 3.6, 5.2
    # gallery centre lines: inner face of OSM's outline + 1.7 m; outer pillared aisle
    xg, zw, ze = 47.1, -47.4, 56.4
    ms += ring_galleries(-xg, xg, zw, ze, FL, 3.2, E, R, 300, 0.55, aisle=1.9,
                         gaps=(("x", 0.0, 15.5, zw), ("x", 0.0, 15.5, ze), ("z", 0.8, 7.0, xg), ("z", 0.8, 7.0, -xg)))
    # corner pavilions with broken towers
    for x in (-48.5, 48.5):
        for z in (-48.6, 57.4):
            m, rr = pavilion(x, z, FL, 5.2, 5.2, 2.6, 2.6, E + 0.3, base=-0.8)
            ms += m
            ms += tower(x, z, rr - 0.5, 10.0, 2.2, trunc=rng.uniform(0.35, 0.7))
    # east and west gopuras, three passages, the main tower
    for cz, top, tr in ((57.6, 13.0, 0.85), (-52.0, 12.5, 0.7)):
        m, rr = pavilion(0.0, cz, FL, 15.4, 5.0, 3.4, 2.8, E + 0.6, base=-0.8)
        ms += m
        ms += tower(0.0, cz, rr - 0.6, top, 2.9, trunc=tr)
        for x in (-12.5, 12.5):
            ms += tower(x, cz, E + 0.2, 8.5, 1.7, trunc=0.5)
    ms += stairs(0.0, 63.0 + 2.0, "-z", 2.0, 3.0, 0.0, FL, 2)
    # north and south gopuras (OSM: x 51–66, z -5.7…7.3)
    for s in (-1, 1):
        m, rr = pavilion(s * 58.8, 0.8, FL, 7.6, 6.5, 2.2, 2.2, E + 0.4, base=-0.8)
        ms += m
        ms += tower(s * 58.8, 0.8, rr - 0.5, 10.5, 2.2, trunc=0.6)
    return ms


def enclosure_ii_i():
    ms = []
    # second enclosure: OSM block x ±25, z ±24
    FL, E, R = 0.9, 3.8, 5.5
    ms.append(extrude(rect(-25.0, 25.0, -24.0, 24.0), -0.8, FL - 0.25, SAND, top_c=SAND_L))
    ms += ring_galleries(-22.9, 22.9, -21.9, 21.9, FL, 3.6, E, R, 500, 0.6,
                         gaps=(("x", 0.0, 4.0, -21.9), ("x", 0.0, 4.0, 21.9), ("z", 0.0, 4.0, 22.9), ("z", 0.0, 4.0, -22.9)))
    for x in (-22.9, 22.9):
        for z in (-21.9, 21.9):
            m, rr = pavilion(x, z, FL, 3.6, 3.6, 2.4, 2.4, E + 0.3)
            ms += m
            ms += tower(x, z, rr - 0.5, rng.uniform(9.0, 10.5), 2.0, trunc=1.0 if rng.random() < 0.5 else 0.55)
    for (cx, cz) in ((0.0, 21.9), (0.0, -21.9), (22.9, 0.0), (-22.9, 0.0)):
        along_z = abs(cz) > 1
        m, rr = pavilion(cx, cz, FL, 4.2 if along_z else 4.6, 4.6 if along_z else 4.2, 2.6, 2.6, E + 0.5)
        ms += m
        ms += tower(cx, cz, rr - 0.5, 11.0, 2.3, trunc=1.0 if cz > 1 else 0.7)
    # first enclosure, its corner towers in quincunx with the sanctuary
    F1, E1, R1 = 1.2, 4.0, 5.8
    ms += ring_galleries(-12.4, 12.4, -12.0, 12.0, F1, 3.0, E1, R1, 600, 0.75,
                         gaps=(("x", 0.0, 3.0, -12.0), ("x", 0.0, 3.0, 12.0), ("z", 0.0, 3.0, 12.4), ("z", 0.0, 3.0, -12.4)))
    for x in (-12.4, 12.4):
        for z in (-12.0, 12.0):
            m, rr = pavilion(x, z, F1, 3.0, 3.0, 2.0, 2.0, E1 + 0.3)
            ms += m
            ms += tower(x, z, rr - 0.5, 11.0, 1.9, trunc=1.0 if (x > 0 or z > 0) else 0.6)
    for (cx, cz) in ((0.0, 12.0), (0.0, -12.0), (12.4, 0.0), (-12.4, 0.0)):
        along_z = abs(cz) > 1
        m, rr = pavilion(cx, cz, F1, 3.4 if along_z else 3.6, 3.6 if along_z else 3.4, 2.2, 2.2, E1 + 0.3)
        ms += m
    # cross galleries between the gopuras of I and II
    for a, b in (((0.0, 15.2), (0.0, 17.5)), ((0.0, -15.2), (0.0, -17.5)), ((15.6, 0.0), (18.3, 0.0)), ((-15.6, 0.0), (-18.3, 0.0))):
        ms += gallery(a, b, F1, 3.0, E1, R1)
    # the central sanctuary (cruciform, the image of Prajnaparamita), 14 m
    m, rr = pavilion(0.0, 0.0, F1, 6.0, 6.0, 2.9, 2.9, 5.6, base=0.0)
    ms += m
    ms += tower(0.0, 0.0, rr - 0.6, 14.0, 3.0, body_k=0.3)
    # fallen blocks in the narrow courts
    for k, (x, z) in enumerate(((7.0, -17.5), (-17.0, 8.0), (17.5, -9.0), (-8.0, 17.0), (17.0, 17.0), (-17.0, -16.0))):
        ms += rubble(x, z, FL, 2.2, 8, 700 + k, SAND, 1.2)
    return ms


def axis_buildings():
    ms = []
    # the long east hall from the second to the third enclosure, its transept and towers
    ms += ruined_gallery((0.0, 24.6), (0.0, 52.0), 0.8, 6.0, 4.0, 6.4, 801, 0.7)
    ms += ruined_gallery((-15.0, 32.0), (-3.2, 32.0), 0.8, 3.4, 3.6, 5.2, 802, 0.7)
    ms += ruined_gallery((3.2, 32.0), (15.0, 32.0), 0.8, 3.4, 3.6, 5.2, 803, 0.7)
    for x in (-13.3, 13.3):
        m, rr = pavilion(x, 31.9, 0.8, 2.6, 3.2, 2.0, 2.0, 4.0)
        ms += m
        ms += tower(x, 31.9, rr - 0.5, 9.0, 1.8, trunc=0.6 if x < 0 else 1.0)
    m, rr = pavilion(0.0, 32.0, 0.8, 5.0, 4.0, 3.2, 3.2, 4.4)
    ms += m
    # west corridors: II → III (pavilion at z -34.7) and III → IV (pavilion at z -80)
    ms += ruined_gallery((0.0, -24.6), (0.0, -46.5), 0.8, 4.4, 3.6, 5.2, 811, 0.6)
    m, rr = pavilion(0.0, -34.7, 0.8, 5.0, 3.3, 2.4, 2.4, 4.0)
    ms += m
    ms += tower(0.0, -34.7, rr - 0.5, 9.5, 1.9, trunc=0.6)
    ms += ruined_gallery((0.0, -57.5), (0.0, -100.8), 0.6, 4.4, 3.4, 5.0, 812, 0.55)
    m, rr = pavilion(0.0, -80.2, 0.6, 8.3, 1.9, 2.3, 2.3, 3.8)
    ms += m
    ms += stairs(0.0, -101.0 - 2.0, "+z", 2.0, 3.6, 0.0, 0.6, 2)
    # the north and south satellite temples (OSM: x 27–45, z -12.3…18.4)
    for s in (-1, 1):
        xa, xb = s * 28.5, s * 44.0
        ms += ring_galleries(min(xa, xb), max(xa, xb), -11.0, 17.2, 0.7, 2.6, 3.3, 4.8, 820 + s, 0.5,
                             gaps=(("x", s * 38.2, 2.8, -11.0), ("x", s * 38.2, 2.8, 17.2)))
        for cz in (-12.2, 18.3):
            m, rr = pavilion(s * 38.2, cz, 0.7, 2.8, 2.6, 1.8, 1.8, 3.6)
            ms += m
        m, rr = pavilion(s * 36.2, 3.0, 0.7, 4.0, 4.0, 2.2, 2.2, 4.2, base=-0.5)
        ms += m
        ms += tower(s * 36.2, 3.0, rr - 0.5, 11.0, 2.3, trunc=0.75 if s > 0 else 1.0)
        ms += ruined_gallery((s * 25.2, 1.0), (s * 28.5, 1.0), 0.7, 2.4, 3.3, 4.8, 830 + s, 1.0)
    # the library in the south-east (OSM: x -26.7…-38.4, z 24.4…53.6)
    cx, cz, hx, hz = -32.5, 39.0, 5.6, 14.4
    ms.append(extrude(rect(cx - hx, cx + hx, cz - hz, cz + hz), -0.8, 1.2, SAND, top_c=SAND_L))
    ms.append(extrude(rect(cx - hx + 0.9, cx + hx - 0.9, cz - hz + 0.9, cz + hz - 0.9), 1.2, 5.0, SAND_O, top=False))
    ms.append(run((cx, cz - hz + 0.4), (cx, cz + hz - 0.4), roof_prof(2 * hx - 1.8, 5.0, 8.0), ROOF))
    ms.append(B(cx - 1.6, cx + 1.6, 1.2, 6.4, cz - hz - 1.4, cz - hz + 1.0, SAND_O))
    ms.append(B(cx - 0.6, cx + 0.6, 1.2, 3.8, cz - hz - 1.45, cz - hz - 1.35, SAND_D))
    # small shrines of the east court and the two towers flanking the west entry (OSM 228146903–10)
    for (x, z, top) in ((-22.6, 44.8, 7.0), (22.9, 44.8, 7.0), (13.5, 44.8, 7.0), (-13.2, 44.8, 6.5), (21.8, 30.1, 6.5)):
        ms.append(extrude(redent(x, z, 2.3, 0.5), -0.5, 0.6, SAND, top_c=SAND_L))
        ms += tower(x, z, 0.6, top, 1.7, trunc=1.0 if rng.random() < 0.6 else 0.6, body_k=0.4)
    for s in (-1, 1):
        ms.append(extrude(redent(s * 13.6, -38.0, 3.6, 0.8), -0.5, 0.7, SAND, top_c=SAND_L))
        ms += tower(s * 13.6, -38.0, 0.7, 9.5, 2.6, trunc=0.7 if s < 0 else 1.0, body_k=0.4)
    # four long halls in the south-west court (OSM: 3.7 × 13 m)
    for x in (-37.2, -42.8):
        for z in (-37.2, -22.2):
            ms += ruined_gallery((x, z - 6.0), (x, z + 6.0), 0.4, 3.0, 3.0, 4.3, int(100 - x - z), 0.6, piece=4.0)
    # a small building north of the fourth eastern gopura (OSM 228146904)
    ms.append(extrude(rect(19.6, 25.8, 104.8, 117.9), -0.5, 3.4, SAND_O, top_c=SAND))
    ms.append(run((22.7, 104.6), (22.7, 118.1), roof_prof(5.6, 3.4, 5.2), ROOF))
    # piles of fallen blocks in the courts
    spots = [(30.0, -30.0), (38.0, -40.0), (-30.0, -44.0), (-20.0, -5.0), (32.0, 30.0), (40.0, 48.0), (-44.0, 8.0),
             (25.0, -18.0), (-14.0, -30.0), (10.0, -46.0), (-6.0, 47.0), (20.0, 50.5), (-22.0, 20.0), (44.0, -8.0),
             (-40.0, 26.0), (8.0, 63.5), (-25.0, 64.0), (30.0, 66.0), (-52.0, -55.0), (54.0, 20.0), (-55.0, 35.0),
             (12.0, -60.0), (-12.0, -66.0), (6.0, -90.0), (-6.0, -112.0), (14.0, 110.0), (-18.0, 112.0)]
    for k, (x, z) in enumerate(spots):
        ms += rubble(x, z, 0.0, rng.uniform(1.8, 3.2), int(rng.integers(6, 12)), 900 + k, SAND, rng.uniform(0.8, 1.6))
    return ms


def hall_of_dancers():
    """OSM way 228147013 (x ±13.3, z 69.6…106.2): galleries round four small courts, the crossing raised."""
    ms = []
    FL, E, R = 0.8, 4.0, 6.0
    ms.append(extrude(rect(-13.3, 13.3, 69.6, 106.2), -0.8, FL - 0.2, SAND, top_c=SAND_L))
    ms += ring_galleries(-11.6, 11.6, 71.4, 104.4, FL, 3.2, E, R, 1000, 0.8)
    ms += ruined_gallery((0.0, 71.4), (0.0, 104.4), FL, 3.6, E + 0.3, R + 0.4, 1010, 0.85)
    ms += ruined_gallery((-11.6, 87.9), (11.6, 87.9), FL, 3.6, E + 0.3, R + 0.4, 1011, 0.85)
    m, rr = pavilion(0.0, 87.9, FL, 3.4, 3.4, 2.6, 2.6, E + 0.8)
    ms += m
    for (x, z) in ((-11.6, 71.4), (11.6, 71.4), (-11.6, 104.4), (11.6, 104.4), (0.0, 71.4), (0.0, 104.4)):
        m, rr = pavilion(x, z, FL, 2.4, 2.4, 1.9, 1.9, E + 0.3)
        ms += m
    ms += stairs(0.0, 66.6, "+z", 2.4, 3.2, 0.0, FL, 2)
    return ms


# ── The outer (fifth) wall and its gates ─────────────────────────────────
V_WALL = [  # OSM ways 205583457, 447853604, 447853828, 651418495 (x, z)
    [(-5.0, -411.6), (-5.0, -417.6), (-27.3, -417.6), (-328.8, -420.2), (-334.1, 591.6), (-15.2, 593.7), (-9.0, 593.7)],
    [(14.6, -411.6), (14.6, -417.5), (31.3, -417.4), (324.0, -413.3), (323.4, 6.0)],
    [(323.4, -5.0), (318.6, 446.4)],
    [(124.8, 594.0), (19.1, 594.5), (10.0, 594.5)],
    [(-336.0, -10.0), (-336.0, 2.0)],
]
V_RUIN = [(318.6, 446.4), (318.1, 592.7), (215.7, 592.9), (124.8, 594.0)]   # OSM 651418496, ruined


def outer_gate(cx, cz, faces=True, ruined=False, along="x"):
    """A gopura of the outer wall: a cruciform body with its passage, wings to the wall, a face tower."""
    ms = []
    if along == "x":
        m, rr = pavilion(cx, cz, 0.3, 10.0, 3.8, 2.4, 2.0, 4.6, base=-6.0)
    else:
        m, rr = pavilion(cx, cz, 0.3, 3.8, 10.0, 2.0, 2.4, 4.6, base=-6.0)
    ms += m
    if ruined:
        ms += tower(cx, cz, rr - 0.6, 9.0, 2.4, trunc=0.3)
        ms += rubble(cx + 3.0, cz + 4.0, 0.0, 3.0, 10, int(cx + cz) + 2000, SAND, 1.4)
    else:
        ms += face_tower(cx, cz, rr - 1.2, 13.2, 2.6, faces=faces, trunc=0.55, body_k=0.18, porch=False)
    return ms


def outer_wall():
    ms = []
    # deep foundations: away from the temple the coarse terrain may be several metres lower (see meta.json notes)
    prof = [(-0.75, -6.0), (0.75, -6.0), (0.75, 2.75), (0.6, 3.0), (-0.6, 3.0), (-0.75, 2.75)]
    for line in V_WALL:
        for a, b in zip(line[:-1], line[1:]):
            ms.append(run(a, b, prof, LAT, seg=80.0))
    low = [(-1.4, -6.0), (1.4, -6.0), (1.4, 0.0), (0.9, 0.5), (0.3, 0.9), (-0.5, 0.8), (-1.1, 0.4), (-1.4, 0.0)]
    for a, b in zip(V_RUIN[:-1], V_RUIN[1:]):
        ms.append(run(a, b, low, LAT_D, seg=80.0))
    ms += outer_gate(4.8, -411.6)            # west gopura with its face tower (OSM way 785451840)
    ms += outer_gate(0.6, 594.0)             # east gopura (OSM node 9818976823)
    ms += outer_gate(323.4, 0.5, ruined=True, along="z")     # north gate (OSM node 4131445469)
    ms += outer_gate(-336.0, -4.4, ruined=True, along="z")   # south gate (OSM node 8566939117)
    return ms


# ── Trees (after the blob/limb trees of model_sources/Q953919_casita_del_infante.py) ──
def ground_at(x, z):
    """The level a root reaches: the bottom of a moat or swamp, or the ground."""
    wv = wet(np.array([x]), np.array([z]))[0]
    return 0.04 if wv == 2 else (0.08 if wv == 1 else 0.3)


def silk_tree(x, z, y0, h, seed, crown=22.0):
    """Tetrameles nudiflora / silk-cotton: a pale, smooth, straight trunk, buttresses like fins and long roots
    running over the stones down to the ground, an open crown of a few great limbs high up."""
    rr = np.random.default_rng(seed)
    BK = bark(BARK_PALE, seed)
    out = []
    r0 = 1.3 + 0.025 * h
    lean = rr.normal(0, 0.05 * h, 2)
    fork = np.array([x + lean[0], y0 + h * 0.66, z + lean[1]])
    out += limb((x, y0 - 0.5, z), fork, r0, r0 * 0.42, BK, 10, n=5)
    nroot = int(rr.integers(7, 11))
    for j in range(nroot):
        a = 2 * math.pi * j / nroot + rr.normal(0, 0.25)
        ca, sa = math.cos(a), math.sin(a)
        L = rr.uniform(5.0, 10.0) + 0.9 * y0
        ys = y0 + rr.uniform(3.0, 6.0)
        p1 = (x + 1.6 * r0 * ca, y0 + 0.9, z + 1.6 * r0 * sa)
        if y0 > 1.0:                      # rooted on a roof or a wall top: the roots go over it and down
            p2 = (x + (0.45 * L) * ca, y0 + 0.15, z + (0.45 * L) * sa)
            p3 = (x + (0.62 * L) * ca, y0 * 0.45, z + (0.62 * L) * sa)
        else:
            p2 = (x + 0.5 * L * ca, y0 + 0.35, z + 0.5 * L * sa)
            p3 = (x + 0.78 * L * ca, y0 + 0.1, z + 0.78 * L * sa)
        p4 = (x + L * ca, ground_at(x + L * ca, z + L * sa) - 0.3, z + L * sa)
        rad = rr.uniform(0.32, 0.55)
        out.append(tube([(x + 0.5 * r0 * ca, ys, z + 0.5 * r0 * sa), p1, p2], rad * 1.25, BK, seg=5))
        out.append(tube([p2, p3, p4], rad, BK, seg=5))
        # the buttress fin between the trunk and the root
        fin = [(x, ys + 1.0, z), (x + 2.2 * r0 * ca, y0 + 0.3, z + 2.2 * r0 * sa), (x, y0 - 0.3, z)]
        nx, nz = -sa * 0.22, ca * 0.22
        V = [(p[0] + nx, p[1], p[2] + nz) for p in fin] + [(p[0] - nx, p[1], p[2] - nz) for p in fin]
        out.append(solid(V, [(0, 1, 2), (3, 5, 4), (0, 3, 4), (0, 4, 1), (1, 4, 5), (1, 5, 2), (2, 5, 3), (2, 3, 0)], BK))
    # crown: four or five great limbs, then open clumps
    tops = []
    for j in range(int(rr.integers(4, 6))):
        a = rr.uniform(0, 2 * math.pi)
        d = crown * rr.uniform(0.22, 0.38)
        tip = (fork[0] + d * math.cos(a), y0 + h * rr.uniform(0.82, 0.93), fork[2] + d * math.sin(a))
        out += limb(fork, tip, r0 * 0.38, r0 * 0.14, BK, 6, bend=1.0, n=2)
        tops.append(tip)
    for k in range(11):
        s = tops[k % len(tops)]
        a = rr.uniform(0, 2 * math.pi); d = crown * rr.uniform(0.02, 0.18)
        out.append(blob(s[0] + d * math.cos(a), s[1] + rr.uniform(-0.5, 2.5), s[2] + d * math.sin(a),
                        crown * rr.uniform(0.13, 0.19), 0.55, FOL_T, seed + k, seg=8, rings=5))
    return out


def fig_tree(x, z, y0, h, seed):
    """Strangler fig: a trunk of many stems grown together, its roots poured over the stones like wax, a dense
    dark crown."""
    rr = np.random.default_rng(seed)
    BK = bark(BARK_FIG, seed)
    out = []
    top_y = y0 + h * 0.55
    for j in range(6):
        a0 = rr.uniform(0, 2 * math.pi)
        pts = []
        for k in range(5):
            t = k / 4
            a = a0 + 1.6 * t
            r = 0.9 * (1 - 0.5 * t)
            pts.append((x + r * math.cos(a), y0 - 0.3 + (top_y - y0 + 0.3) * t, z + r * math.sin(a)))
        out.append(tube(pts, rr.uniform(0.22, 0.38), BK, seg=5))
    for j in range(int(rr.integers(7, 11))):
        a = 2 * math.pi * j / 9 + rr.normal(0, 0.3)
        ca, sa = math.cos(a), math.sin(a)
        L = rr.uniform(3.5, 7.0) + 0.7 * y0
        ystart = y0 + rr.uniform(1.0, 3.5)
        ye = ground_at(x + L * ca, z + L * sa) - 0.2
        pts = [(x + 0.8 * ca, ystart, z + 0.8 * sa),
               (x + 0.4 * L * ca, max(y0 + 0.2, ystart * 0.6), z + 0.4 * L * sa),
               (x + 0.7 * L * ca + rr.normal(0, 0.4), (y0 + ye) * 0.5 if y0 > 1 else ye + 0.25, z + 0.7 * L * sa),
               (x + L * ca, ye, z + L * sa)]
        out.append(tube(pts, rr.uniform(0.14, 0.26), BK, seg=4))
    for k in range(8):
        u = rr.normal(size=3); u /= np.linalg.norm(u); u[1] = abs(u[1]) * 0.6
        R = h * 0.32
        p = (x + u[0] * R, y0 + h * 0.72 + u[1] * R * 0.6, z + u[2] * R)
        out += limb((x, top_y, z), p, 0.3, 0.12, BK, 4, n=1)
        out.append(blob(*p, h * rr.uniform(0.15, 0.21), 0.68, FOL_F, seed + k, seg=8, rings=5))
    return out


def small_tree(x, z, h, seed, y0=None):
    """A tree of the forest: a straight trunk and three or four clumps."""
    rr = np.random.default_rng(seed)
    y0 = ground_at(x, z) if y0 is None else y0
    BK = bark((0.52, 0.48, 0.42), seed)
    FOL = FOL_W[seed % len(FOL_W)]
    top = (x + rr.normal(0, 0.6), y0 + h * 0.5, z + rr.normal(0, 0.6))
    out = [tube([(x, y0 - 0.3, z), top], 0.18 + 0.022 * h, BK, seg=5)]
    cr = h * rr.uniform(0.24, 0.32)
    for k in range(int(rr.integers(3, 5))):
        a = rr.uniform(0, 2 * math.pi); d = cr * rr.uniform(0.25, 0.85)
        out.append(blob(top[0] + d * math.cos(a), top[1] + h * rr.uniform(0.15, 0.32), top[2] + d * math.sin(a),
                        cr * rr.uniform(0.7, 0.95), 0.62, FOL, seed + k, seg=7, rings=4))
    return out


GIANTS = [  # (x, z, base y, height, kind) — the first twelve at OSM natural=tree nodes, the others from photographs
    (-0.6, 175.2, 0.0, 38, "silk"), (8.3, 142.5, 0.0, 35, "silk"), (-32.7, -13.1, 0.0, 36, "silk"),
    (-42.0, -3.6, 3.4, 22, "fig"), (2.3, -39.4, 4.6, 40, "silk"), (17.0, -35.7, 0.0, 34, "silk"),
    (15.4, -83.5, 0.0, 36, "silk"), (4.3, 118.3, 4.8, 30, "silk"), (1.0, 16.0, 4.6, 22, "fig"),
    (10.6, 51.6, 0.0, 38, "silk"), (-9.0, -25.5, 4.4, 26, "fig"), (-17.9, 37.8, 0.0, 33, "silk"),
    (47.1, 26.0, 4.8, 35, "silk"), (-47.1, -21.0, 4.4, 22, "fig"), (31.0, 62.5, 0.0, 32, "silk"),
    (-58.0, 42.0, 0.0, 34, "silk"), (21.0, -47.4, 4.6, 21, "fig"), (-22.9, -21.9, 5.0, 24, "silk"),
    (-47.1, 40.0, 4.8, 31, "silk"), (36.0, -11.0, 3.2, 20, "fig"),
]


def forest():
    """Many smaller trees in the moats, the swamps and on the banks, a few in the courts, saplings on the roofs."""
    rr = np.random.default_rng(77)
    out = []
    keep = [(-55.0, 55.0, -58.0, 64.0), (-15.5, 15.5, 66.0, 109.0), (-114.5, 114.5, -116.5, -112.0),
            (-114.5, 114.5, 121.0, 125.5), (-114.5, -100.0, -116.5, 125.5), (100.0, 114.5, -116.5, 125.5),
            (-5.5, 5.5, -170.0, -50.0), (-25.0, 24.0, 124.0, 175.0), (-6.0, 6.0, 105.0, 125.0)]
    pts = []
    tries = 0
    while len(pts) < 165 and tries < 20000:
        tries += 1
        x = rr.uniform(GX0 + 3, GX1 - 3); z = rr.uniform(GZ0 + 3, GZ1 - 3)
        if any(x0 < x < x1 and z0 < z < z1 for x0, x1, z0, z1 in keep):
            continue
        if any(math.hypot(x - g[0], z - g[1]) < 9.0 for g in GIANTS):
            continue
        if any(math.hypot(x - p[0], z - p[1]) < 7.5 for p in pts):
            continue
        pts.append((x, z))
    for k, (x, z) in enumerate(pts):
        out += small_tree(x, z, rr.uniform(14.0, 27.0), 3000 + k)
    # a few in the courts of the third enclosure, saplings on roofs and walls
    for k, (x, z) in enumerate(((35.0, -42.0), (-38.0, -8.0), (40.0, 40.0), (-24.0, 52.0), (28.0, 10.0), (-8.0, 40.0))):
        out += small_tree(x, z, rr.uniform(12.0, 18.0), 4000 + k)
    for k, (x, z, y) in enumerate(((47.1, -30.0, 5.0), (-47.1, 10.0, 5.0), (30.0, 56.4, 5.0), (-30.0, -47.4, 5.0),
                                   (22.9, 10.0, 5.3), (-22.9, 14.0, 5.3), (-11.6, 80.0, 5.8), (11.6, 96.0, 5.8),
                                   (-113.0, 60.0, 3.1), (113.0, -20.0, 3.1), (60.0, -115.0, 3.1), (-50.0, 124.0, 3.1),
                                   (0.0, -90.0, 4.8), (12.4, 6.0, 5.6))):
        out += small_tree(x, z, rr.uniform(5.0, 9.0), 4100 + k, y0=y)
    return out


def trees():
    out = []
    for k, (x, z, y, h, kind) in enumerate(GIANTS):
        out += (silk_tree if kind == "silk" else fig_tree)(x, z, y, h, 5000 + 37 * k)
    return out


# ── Build ────────────────────────────────────────────────────────────────
def weather(m, seed, amount=0.5):
    """Grey sandstone with lichen streaks running down, green moss low and in patches."""
    p = m.v
    k = 0.86 + 0.24 * fbm(p, 0.11, seed, 3)
    st = sstep(0.40, 0.66, fbm(p, (0.30, 0.035, 0.30), seed + 5, 3))
    pa = sstep(0.42, 0.72, fbm(p, 0.045, seed + 9, 2))
    low = sstep(3.0, 0.0, p[:, 1]) * 0.25
    a = np.clip(amount * (0.85 * st + 0.5 * pa) + low, 0, 0.85)[:, None]
    dark = np.array([0.17, 0.18, 0.14])
    mo = (sstep(0.55, 0.75, fbm(p, 0.07, seed + 13, 2)) * 0.45)[:, None]
    c = m.c * k[:, None] * (1 - a) + dark * a
    m.c = np.clip(c * (1 - mo) + np.array([0.30, 0.36, 0.22]) * mo, 0, 1)
    return m


def build():
    m_ground = merge(ground())
    m_iv = weather(merge(enclosure_iv()), 3, 0.3)
    m_iii = weather(merge(enclosure_iii() + hall_of_dancers()), 5, 0.4)
    m_core = weather(merge(enclosure_ii_i() + axis_buildings()), 7, 0.45)
    m_v = weather(merge(outer_wall()), 11, 0.35)
    m_giants = merge(trees())
    m_forest = merge(forest())
    return [("temple_core", m_core), ("third_enclosure", m_iii), ("fourth_enclosure", m_iv), ("outer_wall", m_v),
            ("giant_trees", m_giants), ("forest", m_forest), ("ground", m_ground)]


FOOTPRINT = [(GX0 - 1, GZ0 - 1), (GX1 + 1, GZ0 - 1), (GX1 + 1, GZ1 + 1), (GX0 - 1, GZ1 + 1)]   # the temple and its moats


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q592846"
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
