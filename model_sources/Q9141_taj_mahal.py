"""
Taj Mahal, Agra (Q9141) — the mausoleum, its mosque and jawab, the charbagh garden and the great gate, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Ustad Ahmad Lahori (died 1649), for Shah Jahan; the mausoleum 1632–1643, the whole complex
finished c. 1653. Public domain.

What is modelled:
- The mausoleum: the white marble plinth (95.5 m square, 6 m high) with its blind arcade, the octagonal bastions
  at its corners and the stair block on the south side; the tomb (56.9 m square with chamfered corners) with the
  four great pishtaqs and their deep iwans (the black calligraphy band round each arch), two storeys of arched
  niches on the side bays and on the chamfered corners, the pinnacles (guldastas) on every corner and beside the
  pishtaqs; the drum, the onion dome with its lotus crown and the gilded finial with the crescent; the four
  chhatris round the dome; the four minarets with their three balconies and their top chhatris.
- The red sandstone riverfront terrace (300 m long, on its 8.7 m wall over the Yamuna) with the octagonal towers
  at its corners; the mosque (west) and its twin, the jawab (east): pishtaq with its iwan, four arches with white
  marble outlines, three white marble domes with gilded finials, corner towers with chhatris; the tank in front of
  each.
- The charbagh: the raised marble water channels on the two axes with the fountain jets of the north–south
  channel, the sunken lawns with the rows of cypresses beside the channels, the central raised tank (al-Hawd
  al-Kawthar) with its five jets, the sixteen sunken flower beds with their trees, the raised walkways (red
  sandstone), the bridges where the walks cross the east–west channel, the two pavilions at the ends of the cross
  axis (called Jal Mahal in OpenStreetMap), the crenellated red sandstone walls with the octagonal towers at the
  southern corners, and the great gate (Darwaza-i rauza) with its pishtaqs, corner towers and the rows of eleven
  chhatris over both fronts.
- Not modelled: the forecourt (jilaukhana) south of the gate with its courtyards and gates, the bazaars, the
  Mehtab Bagh across the river, the terrain, the interiors.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 375257537 (outline of the tomb on its plinth) and its building:parts (relation 11089173:
  body 56.4 m across, drum, dome, chhatris, minarets at about ±48 m from the centre); ways 376367510 (mosque,
  23.2 × 55.6 m) and 376367511 (jawab), 435831216 (retaining wall of the terrace, 310 × 121 m), 435831218–221,
  59267923, 59267925 (octagonal towers), 59156688 (great gate, 41 m wide), 346806298 / 435831217 (pavilions of the
  cross axis), 376367512 / 435831215 (tanks), 242854370–242854429, 1128521747, 59220397 (channels, central tank,
  lawns, beds), 27044943 / 59267920 / 59267927 (walls). The garden ways (channels, tank, beds, gate) are drawn in
  OSM about 9 m east of the axis of the tomb, mosque, jawab and terrace (two mappers, two imagery offsets); the
  layout was put back on the axis of the tomb and made symmetric, as built, with the 296.3 m square charbagh
  of Koch (from the terrace edge to the south wall, which then falls on the two southern corner towers of OSM).
- Heights (Wikipedia en, «Taj Mahal» and «Origins and architecture of the Taj Mahal», after Ebba Koch):
  plinth 6 m; pishtaqs 33 m (taken from the terrace, i.e. 27 m above the plinth, as the OSM parts give); drum about 7 m visible (12 m in all); dome 23 m; finial
  9.6 m; total 73 m above the terrace; minarets 43 m (more than 40 m, three equal parts); mosque 56.6 × 23.38 m,
  20.3 m high (taken to the top of the pishtaq); great gate 41.2 × 34 × 23.07 m; terrace 300 × 111.9 m, 8.7 m high
  over the river; charbagh 296.31 m square. Estimated (±15–30 %): the terrace 1.2 m above the garden; the tomb's
  side parapets 24 m above the plinth; the bulb 27.4 m across on a drum 23 m across; the chhatris; the mosque domes (taken from the OSM
  outlines, 18 and 14 m across) and their heights; the garden walls 7 m; the towers; the pavilions; the gate's
  corner towers and chhatris; the channels (5.6 and 6 m of water as in OSM), kerbs and lawns.
- Ground: SRTM / ASTER 30 m (via OpenTopoData) give the garden at ≈ 162 m and the river bank ≈ 148–153 m.
  y = 0 is the level of the garden walks; the terrace is at +1.2, the river face of the terrace goes down to −10.
White Makrana marble (tomb, domes, minarets, channels, tank), red Fatehpur sandstone (terrace, mosque, jawab,
walls, gate, walks), black marble inlay (calligraphy), gilded finials.

Axes (docs/MODEL_SPEC.md): +Y up, the south front of the tomb (towards the great gate) faces +Z (heading 179.9°,
from the OSM outline), +X points east (89.9°). Origin on the terrace at the centre of the tomb.

    python model_sources/Q9141_taj_mahal.py   -> models/Q9141/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, cyl, lathe, tube, cap, walls, triangulate, fbm, noise3, write_glb, METAL  # noqa: E402

rng = np.random.default_rng(1632)
HEADING = 179.9

# ── Colours ─────────────────────────────────────────────────────────────
MARBLE = (0.93, 0.925, 0.91)           # Makrana marble
MARBLE_W = (0.95, 0.945, 0.93)         # domes
MARBLE_SH = (0.86, 0.85, 0.83)         # inside the iwans and niches
MARBLE_D = (0.42, 0.41, 0.39)
PAVE_M = (0.86, 0.86, 0.85)            # marble floors
INK = (0.80, 0.79, 0.77)              # inlaid marble (Offlined draws the dark scrolls over it)
INK_R = (0.74, 0.56, 0.49)             # carved bands on the sandstone
JALI = (0.27, 0.26, 0.25)              # lattices and doors seen in shadow
LINE = (0.30, 0.29, 0.28)
CREAM = (0.84, 0.78, 0.71)             # fine white marble lines on the sandstone
SAND = (0.61, 0.405, 0.34)            # red sandstone (muted: Offlined shows warm colours more vivid)
SAND_L = (0.68, 0.47, 0.40)            # terrace paving
SAND_SH = (0.42, 0.265, 0.22)           # arches in red sandstone
SAND_D = (0.17, 0.095, 0.075)          # deep openings
APRON = (0.70, 0.56, 0.50)
PAVE = (0.70, 0.545, 0.475)            # garden walks
GRASS = (0.37, 0.47, 0.25)
GRASS_D = (0.33, 0.43, 0.22)
CYPRESS = (0.17, 0.27, 0.14)
TREES = [(0.23, 0.34, 0.17), (0.28, 0.38, 0.19), (0.20, 0.31, 0.16), (0.31, 0.39, 0.21)]
FLOWERS = [(0.44, 0.45, 0.25), (0.47, 0.40, 0.27), (0.40, 0.46, 0.26), (0.50, 0.47, 0.29)]
WATER = (0.29, 0.43, 0.48)
JET = (0.45, 0.55, 0.52)
GOLD = (0.62, 0.50, 0.27)

T = 1.2            # terrace above the garden walks (estimate)
P = T + 6.0        # top of the marble plinth
H = 28.45          # half side of the tomb (56.9 m)
C = 7.3            # chamfer of the tomb's corners
FLANK, PTOP, PISH = P + 21.9, P + 27.1, 10.85          # side parapets, pishtaqs (top, half width)
A_W, A_AP = 13.2, P + 19.4                             # the great arch: width, apex
Y_D, Y_L = 42.3, 64.7                                  # neck of the dome, top of its lotus
MIN = 47.2         # minarets
ZC = 208.6         # centre of the charbagh (60.5 … 356.8)
ZN, ZS = 60.5, 356.8                   # terrace edge, inner face of the south wall
XW = 153.7         # centre line of the east and west walls
ZW = 358.0         # centre line of the south wall
WALL_H = 7.0
GATE_Z = 363.0


# ── Building: everything goes to a bag of triangles by material, through the current placement ──────────────
MA, SA, IN, ST, GI, WA = "marmol", "arenisca", "taracea", "stone", "gilt", "water"
D, M = {}, [(0.0, 0.0, 0.0, 0.0)]


class at:
    """with at(ang, x, z, y): what is built inside is turned (+z -> +x at 90°) and moved; they can be nested."""
    def __init__(self, ang=0.0, x=0.0, z=0.0, y=0.0):
        self.m = (math.radians(ang), x, z, y)

    def __enter__(self):
        M.append(self.m)

    def __exit__(self, *a):
        M.pop()


def put(P, vec=False):
    P = np.array(P, float).reshape(-1, 3)
    for a, x, z, y in reversed(M[1:]):
        c, s = math.cos(a), math.sin(a)
        P = np.stack([P[:, 0] * c + P[:, 2] * s, P[:, 1], -P[:, 0] * s + P[:, 2] * c], 1)
        if not vec:
            P += (x, y, z)
    return P


def mesh(mat, m):
    V, F, C = D.setdefault(mat, ([], [], []))
    o = sum(len(v) for v in V)
    V.append(put(m.v)); F.append(np.asarray(m.f) + o); C.append(np.asarray(m.c))


def add(mat, P, col, n):
    """A flat convex polygon facing n."""
    P = np.asarray(P, float)
    if np.dot(np.cross(P[1] - P[0], P[-1] - P[0]), n) < 0:
        P = P[::-1]
    mesh(mat, Mesh(P, [(0, i, i + 1) for i in range(1, len(P) - 1)], col))


def flat(mat, pts, c, w, holes=()):
    """A polygon [(u, y)] in the plane z = w, facing +z."""
    p2, tr = triangulate(pts, holes)
    a = p2[tr]; s = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    tr = np.where((s < 0)[:, None], tr[:, ::-1], tr)
    mesh(mat, Mesh(np.stack([p2[:, 0], p2[:, 1], np.full(len(p2), float(w))], 1), tr, c))


def rect(mat, u0, u1, y0, y1, c, w):
    add(mat, [(u0, y0, w), (u1, y0, w), (u1, y1, w), (u0, y1, w)], c, (0, 0, 1))


def bx(mat, x0, x1, y0, y1, z0, z1, c, faces="xXzZY"):
    F = {"X": ([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], (1, 0, 0)), "x": ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0)),
         "Z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)), "z": ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, -1)),
         "Y": ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, 1, 0)), "y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0))}
    for f in faces:
        add(mat, F[f][0], c, F[f][1])


def prism(mat, r0, r1, y0, y1, c, seg=8, x=0.0, z=0.0, caps="t", turn=True):
    """A regular prism or frustum with flat faces; r = apothem (centre to face)."""
    k = 1 / math.cos(math.pi / seg)
    a = [2 * math.pi * (i + (0.5 if turn else 0)) / seg for i in range(seg + 1)]
    for i in range(seg):
        m = (a[i] + a[i + 1]) / 2
        q = [(x + r * k * math.sin(t), y, z + r * k * math.cos(t)) for r, y, t in ((r0, y0, a[i]), (r0, y0, a[i + 1]), (r1, y1, a[i + 1]), (r1, y1, a[i]))]
        add(mat, q, c, (math.sin(m), (r0 - r1) / max(abs(y1 - y0), 0.01), math.cos(m)))
    if "t" in caps:
        add(mat, [(x + r1 * k * math.sin(t), y1, z + r1 * k * math.cos(t)) for t in a[:-1]], c, (0, 1, 0))
    if "b" in caps:
        add(mat, [(x + r0 * k * math.sin(t), y0, z + r0 * k * math.cos(t)) for t in a[:-1]], c, (0, -1, 0))


def lat(mat, prof, c, seg, x=0.0, z=0.0, y=0.0):
    mesh(mat, lathe(prof, c, seg).T(x, y, z))


# ── Arches ───────────────────────────────────────────────────────────────────
def curve(w, ap, rise, u=0.0, n=6):
    """The four-centred Mughal arch from its right springing over the top to the left one."""
    t = np.linspace(0, math.pi, 2 * n + 1)
    x = np.cos(t)
    y = 0.86 * np.sin(t) ** 0.8 + 0.14 * (1 - np.abs(x))
    return [(u + w / 2 * a, ap - rise + rise * b) for a, b in zip(x, y)]


def arch(w, y0, ap, u=0.0, rise=None, n=6):
    rise = rise or 0.52 * w
    return [(u - w / 2, y0), (u + w / 2, y0)] + curve(w, ap, rise, u, n)


def pierced(mat, u0, u1, y0, y1, c, w0, al, n=6):
    """A wall in the plane z = w0 with arched openings (u, w, sill, apex). Each column of openings is split down its
    axis, so there are no holes to triangulate and the two halves share every point."""
    us = sorted({a[0] for a in al})
    ed = [u0] + [(a + b) / 2 for a, b in zip(us, us[1:])] + [u1]
    for i, u in enumerate(us):
        col = sorted((a for a in al if a[0] == u), key=lambda a: a[2])
        for s, e in ((1, ed[i + 1]), (-1, ed[i])):
            q = [(u, y0)]
            for _, w, sill, ap in col:
                half = curve(w, ap, 0.52 * w, 0.0, n)[:n + 1]
                if sill > y0 + 1e-6:
                    q.append((u, sill))
                else:
                    q = []
                q += [(u + s * w / 2, sill)] + [(u + s * abs(a), b) for a, b in half]
            q += [(u, y1), (e, y1), (e, y0)]
            flat(mat, q, c, w0)


def spandrel(u, w, ap, side, over, c, wpos, mat=IN, rise=None, n=6):
    """The inlaid panel round the head of an arch."""
    rise = rise or 0.52 * w
    hs = ap - rise
    W = w / 2 + side
    flat(mat, [(u - W, hs), (u - w / 2, hs)] + curve(w, ap, rise, u, n)[::-1][1:-1] + [(u + w / 2, hs), (u + W, hs), (u + W, ap + over), (u - W, ap + over)], c, wpos)


def frame(mat, u0, u1, y0, y1, t, c, w, foot=False):
    """A rectangular band, t wide, inside u0..u1, y0..y1."""
    rect(mat, u0, u0 + t, y0, y1, c, w); rect(mat, u1 - t, u1, y0, y1, c, w); rect(mat, u0 + t, u1 - t, y1 - t, y1, c, w)
    if foot:
        rect(mat, u0 + t, u1 - t, y0, y0 + t, c, w)


def recess(mat, u, w, y0, ap, d, c, c_in, w0=0.0, k=0.6, ky=0.9, n=6, rise=None):
    """What is behind an arched opening: slanted sides and half vault closing on a smaller back wall (a half octagon)."""
    rise = rise or 0.52 * w
    A = [(u + w / 2, y0)] + curve(w, ap, rise, u, n) + [(u - w / 2, y0)]
    apb = y0 + (ap - y0) * ky
    Bk = [(u + w * k / 2, y0)] + curve(w * k, apb, rise * k * 1.05, u, n) + [(u - w * k / 2, y0)]
    N = len(A)
    for i in range(N - 1):
        (a0, a1), (b0, b1) = (A[i], A[i + 1]), (Bk[i], Bk[i + 1])
        mx, my = (a0[0] + a1[0]) / 2 - u, (a0[1] + a1[1]) / 2 - (y0 + ap) / 2
        side = i in (0, N - 2)
        t = 0.93 if side else 0.86 - 0.14 * (i / (N - 1) > 0.3 and i / (N - 1) < 0.7)
        add(mat, [(a0[0], a0[1], w0), (a1[0], a1[1], w0), (b1[0], b1[1], w0 - d), (b0[0], b0[1], w0 - d)], np.array(c_in) * t,
            (-mx, 0 if side else -my, 0.25 * w))
    add(mat, [(u - w / 2, y0, w0), (u + w / 2, y0, w0), (u + w * k / 2, y0, w0 - d), (u - w * k / 2, y0, w0 - d)], c, (0, 1, 0))
    flat(mat, Bk, c_in, w0 - d)
    return w * k, apb


def jali(u, w, y0, ap, wpos, c=None):
    """A window with its marble lattice, seen as a dark arch with bars."""
    flat(SA if c else MA, arch(w, y0, ap, u, n=3), c or JALI, wpos)


# ── Domes and kiosks ─────────────────────────────────────────────────────────
# the great dome, measured on the frontal photograph: (height 0..1 from the neck to the top of the lotus, radius / widest)
DOME = [(0.0, 0.905), (0.05, 0.965), (0.10, 0.992), (0.17, 1.0), (0.26, 1.0), (0.32, 0.99), (0.39, 0.963), (0.46, 0.922), (0.53, 0.867),
        (0.60, 0.79), (0.67, 0.70), (0.74, 0.60), (0.80, 0.49), (0.85, 0.40)]
LOTUS = [(0.835, 0.425), (0.85, 0.435), (0.875, 0.375), (0.905, 0.27), (0.94, 0.17), (0.97, 0.10), (1.0, 0.075)]


def dome(x, z, r, y0, y1, seg=40, c=None, thin=1, fin=0.0, n_fin=8):
    c = MARBLE_W if c is None else c
    P_ = [DOME[i] for i in range(0, len(DOME), thin)]
    if P_[-1] != DOME[-1]:
        P_.append(DOME[-1])
    lat(MA, [(r * k, y0 + (y1 - y0) * s) for s, k in P_], c, seg, x, z)
    # the lotus: petals alternate in and out, so its edge is scalloped
    lo = LOTUS if thin == 1 else [LOTUS[0], LOTUS[2], LOTUS[4], LOTUS[6]]
    sg = seg if thin == 1 else max(8, seg // 2)
    m = lathe([(r * k * 1.03, y0 + (y1 - y0) * s) for s, k in lo], np.array(c) * 0.93, sg)
    a = np.arctan2(m.v[:, 0], m.v[:, 2])
    m.v[:, (0, 2)] *= (1 + (0.045 if thin == 1 else 0.0) * np.cos(a * sg / 2))[:, None]
    mesh(MA, m.T(x, 0, z))
    if fin:
        finial(x, y1 - 0.02 * fin, z, fin, n_fin)


def finial(x, y, z, s, seg=8):
    prof = [(0.055, 0.0), (0.03, 0.08), (0.085, 0.17), (0.095, 0.21), (0.03, 0.30), (0.07, 0.38), (0.075, 0.42), (0.022, 0.50), (0.05, 0.57), (0.016, 0.64), (0.012, 0.9), (0.0, 1.0)]
    if seg < 6:
        prof = [(0.05, 0.0), (0.10, 0.22), (0.03, 0.34), (0.075, 0.46), (0.015, 0.6), (0.0, 1.0)]
    lat(GI, [(r * s, y + h * s) for r, h in prof], GOLD, seg, x, z)
    if s > 6:                                                                # the crescent
        r = 0.05 * s
        mesh(GI, tube([(x + r * math.sin(t), y + 0.93 * s - r * math.cos(t) * 0.9, z) for t in np.linspace(-2.2, 2.2, 9)], 0.008 * s, GOLD, 4))


def kiosk(x, z, y0, R, ye, yd, mat=MA, c=None, seg=20, eave=1.42, fin=None, cols=8, dr=1.14, thin=2):
    """An open kiosk (chhatri): base step, 8 columns joined by arches, the wide sloping eave, drum, dome and finial.
    R = radius of the columns, ye = the eave, yd = top of the dome's lotus."""
    c = MARBLE if c is None else c
    dark = np.array(c) * 0.55
    h = ye - y0
    prism(mat, R * 1.12, R * 1.12, y0, y0 + 0.07 * h, c, 8, x, z)
    ys = ye - 0.34 * h
    for i in range(cols):
        a = 2 * math.pi * (i + 0.5) / cols
        cx, cz = x + R * math.sin(a), z + R * math.cos(a)
        with at(math.degrees(a), cx, cz):
            q = 0.075 * R
            bx(mat, -q, q, y0 + 0.07 * h, ye, -q, q, c, "xXZz")
    kf = math.cos(math.pi / cols)
    for i in range(cols):                                                     # the arch between two columns
        a = 2 * math.pi * i / cols
        w = 2 * R * math.sin(math.pi / cols)
        with at(math.degrees(a), x + R * kf * math.sin(a), z + R * kf * math.cos(a)):
            flat(mat, [(-w / 2, ys), (-w * 0.40, ys)] + curve(w * 0.80, ye - 0.06 * h, 0.27 * h, 0.0, 2)[::-1][1:-1] + [(w * 0.40, ys), (w / 2, ys), (w / 2, ye), (-w / 2, ye)], c, 0.0)
    prism(mat, R * eave, R * 1.05, ye - 0.05 * h, ye + 0.09 * h, c, 8, x, z, caps="")
    prism(mat, R * 1.0, R * eave, ye - 0.0 * h, ye - 0.05 * h, dark, 8, x, z, caps="b")
    yb = ye + 0.22 * h
    prism(mat, R * 1.05, R * 1.05, ye + 0.07 * h, yb, c, 8, x, z)
    dome(x, z, R * dr, yb, yd, seg, thin=thin, fin=(yd - yb) * 0.42 if fin is None else fin, n_fin=6 if R > 2 else 4)


def shaft(x, z, y0, y1, r, mat, c, seg=6):
    """A slender engaged pinnacle (guldasta) with its bud."""
    prism(mat, r, r * 0.9, y0, y1, c, seg, x, z, caps="")
    lat(mat, [(r * 1.0, y1 - 0.2 * r), (r * 1.9, y1 + 0.7 * r), (r * 1.6, y1 + 1.0 * r), (r * 1.0, y1 + 1.1 * r), (r * 1.25, y1 + 2.0 * r), (r * 0.5, y1 + 3.3 * r), (0.0, y1 + 5.2 * r)], c, seg, x, z)


# ── The tomb ────────────────────────────────────────────────────────────────
def alcoves(u, w=5.6, side=0.75):
    """The two storeys of a bay: deep pointed niches with their inlaid heads and frames."""
    out = []
    for y0, ap in ((P + 0.35, P + 7.6), (P + 10.0, P + 17.8)):
        out.append((u, w, y0, ap))
    return out


def bay(al):
    for u, w, y0, ap in al:
        kb, apb = recess(MA, u, w, y0, ap, 2.3, MARBLE, MARBLE_SH)
        rect(MA, u - 0.9, u + 0.9, y0 + 0.5, y0 + 2.9, JALI, -2.26)
        spandrel(u, w, ap, 0.75, 0.75, INK, 0.05)
        frame(IN, u - w / 2 - 1.15, u + w / 2 + 1.15, y0 - 0.1, ap + 1.25, 0.24, INK, 0.05)


def tomb():
    a = H - C                                    # half length of the flat fronts
    for k in range(4):
        with at(90 * k):
            with at(0, 0, H):
                # side bays
                for s in (-1, 1):
                    al = alcoves(s * 16.1)
                    u0, u1 = sorted((s * PISH, s * a))
                    pierced(MA, u0, u1, P - 0.2, FLANK, MARBLE, 0.0, al)
                    bay(al)
                    rect(IN, u0, u1, FLANK - 1.15, FLANK - 0.75, INK, 0.05)
                    bx(MA, u0, u1, FLANK - 0.35, FLANK + 0.75, -0.35, 0.22, MARBLE, "Zz")
                # the pishtaq with its deep iwan
                q = 0.7
                flat(MA, [(-PISH, P - 0.2), (-A_W / 2, P - 0.2)] + curve(A_W, A_AP, 0.52 * A_W, 0.0, 9)[::-1] + [(A_W / 2, P - 0.2), (PISH, P - 0.2), (PISH, PTOP), (-PISH, PTOP)], MARBLE, q)
                bx(MA, -PISH, PISH, P, PTOP, -1.6, q, MARBLE, "xXY")
                rect_b = [(-PISH, FLANK - 0.2, -1.6), (PISH, FLANK - 0.2, -1.6), (PISH, PTOP, -1.6), (-PISH, PTOP, -1.6)]
                add(MA, rect_b, MARBLE, (0, 0, -1))
                kb, apb = recess(MA, 0.0, A_W, P, A_AP, 5.6, MARBLE, MARBLE_SH, q, k=0.56, ky=0.88, n=9)
                wb = q - 5.55
                for y0, ap in ((P + 0.1, P + 5.3), (P + 9.3, P + 13.6)):       # the door and the window over it, with their lattices
                    frame(IN, -2.6, 2.6, y0, ap + 1.0, 0.3, INK, wb)
                    jali(0.0, 3.6, y0 + 0.1, ap, wb)
                    for u in (-0.9, 0.0, 0.9):
                        rect(MA, u - 0.1, u + 0.1, y0 + 0.1, ap - 0.7, MARBLE_SH, wb + 0.04)
                    rect(MA, -1.75, 1.75, y0 + 2.2, y0 + 2.45, MARBLE_SH, wb + 0.05)
                rect(MA, -kb / 2, kb / 2, P + 7.3, P + 7.8, MARBLE, wb)
                spandrel(0.0, A_W, A_AP, 0.45, 1.3, INK, q + 0.05, n=9)
                frame(IN, -9.75, 9.75, P + 0.4, P + 23.4, 1.45, INK, q + 0.05)            # the Koran in black marble
                frame(MA, -8.2, 8.2, P + 0.4, P + 21.85, 0.10, LINE, q + 0.05)
                frame(MA, -10.05, 10.05, P + 0.4, P + 23.7, 0.10, LINE, q + 0.05)
                rect(IN, -PISH + 0.3, PISH - 0.3, PTOP - 1.6, PTOP - 0.7, INK, q + 0.05)
                bx(MA, -PISH - 0.15, PISH + 0.15, PTOP - 0.35, PTOP + 0.1, -1.7, q + 0.2, MARBLE, "xXzZY")
                for s in (-1, 1):
                    shaft(s * PISH, q - 0.1, P, P + 28.6, 0.42, MA, MARBLE)
                    shaft(s * a, 0.0, P, P + 24.4, 0.38, MA, MARBLE)
        with at(45 + 90 * k):                                                  # the chamfered corners
            dc = (2 * H - C) / math.sqrt(2)
            hw = C / math.sqrt(2)
            with at(0, 0, dc):
                al = alcoves(0.0, 5.2)
                pierced(MA, -hw, hw, P - 0.2, FLANK, MARBLE, 0.0, al)
                bay(al)
                rect(IN, -hw + 0.3, hw - 0.3, FLANK - 1.15, FLANK - 0.75, INK, 0.05)
                bx(MA, -hw, hw, FLANK - 0.35, FLANK + 0.75, -0.35, 0.22, MARBLE, "Zz")
    ring = [(-a, H), (a, H), (H, a), (H, -a), (a, -H), (-a, -H), (-H, -a), (-H, a)]
    mesh(MA, cap(ring, FLANK, MARBLE))
    # drum, its inlaid band, the great dome
    lat(MA, [(12.75, FLANK - 0.1), (12.75, Y_D - 1.0), (13.05, Y_D - 0.8), (13.05, Y_D - 0.2), (12.85, Y_D)], MARBLE, 48)
    lat(IN, [(12.80, Y_D - 2.6), (12.80, Y_D - 1.2)], INK, 48)
    dome(0, 0, 14.05, Y_D, Y_L, 48, fin=(T + 73.0) - Y_L)
    r0, r1 = 14.05 * 0.955, 14.05 * 0.992
    lat(IN, [(r0 + 0.06, Y_D + 0.045 * (Y_L - Y_D)), (r1 + 0.05, Y_D + 0.10 * (Y_L - Y_D))], INK, 48)
    for sx in (-1, 1):
        for sz in (-1, 1):
            kiosk(16.6 * sx, 16.6 * sz, FLANK - 0.05, 3.75, FLANK + 5.5, FLANK + 12.8, seg=24, fin=2.6, eave=1.38)


def plinth():
    S = 47.75
    for k in range(4):
        with at(90 * k):
            with at(0, 0, S):
                rect(MA, -S, S, -1.5, P, MARBLE, 0.0)
                n = 16
                for i in range(n):                                            # blind arches in their panels
                    u = -S + 5.2 + (i + 0.5) * (2 * S - 10.4) / n
                    if k == 0 and abs(u) < 11:
                        continue
                    flat(MA, arch(2.9, T + 0.8, P - 1.5, u, n=3), MARBLE_SH, 0.05)
                    frame(IN, u - 2.3, u + 2.3, T + 0.45, P - 0.8, 0.16, INK, 0.05, foot=True)
                rect(MA, -S, S, P - 0.45, P - 0.25, MARBLE_SH, 0.06)
                if k == 0:
                    for u0, u1 in ((-S + 4, -10.4), (10.4, S - 4)):
                        bx(MA, u0, u1, P, P + 0.75, -0.35, -0.1, MARBLE)
                else:
                    bx(MA, -S + 4, S - 4, P, P + 0.75, -0.35, -0.1, MARBLE)
    mesh(MA, cap([(-S, -S), (S, -S), (S, S), (-S, S)], P, PAVE_M))
    with at(0, 0, 52.0):                                                       # the block of the two covered stairs
        pierced(MA, -10.4, 10.4, T - 0.4, P, MARBLE, 0.0, [(u, 2.4, T + 0.05, T + 3.6) for u in (-7.6, 7.6)], n=3)
        for u in (-7.6, 7.6):
            recess(MA, u, 2.4, T + 0.05, T + 3.6, 2.0, MARBLE, MARBLE_D, n=3, k=0.8)
        for u in (-4.2, -1.4, 1.4, 4.2):
            flat(MA, arch(1.9, T + 0.8, P - 1.5, u, n=3), MARBLE_SH, 0.05)
            frame(IN, u - 1.3, u + 1.3, T + 0.45, P - 0.8, 0.14, INK, 0.05, foot=True)
        bx(MA, -10.4, 10.4, T - 0.4, P, -4.6, 0.0, PAVE_M, "xXY")
        bx(MA, -10.4, 10.4, P, P + 0.75, -0.3, -0.1, MARBLE)


def minaret(x, z):
    with at(0, x, z):
        prism(MA, 4.3, 4.3, T - 0.5, P + 0.02, MARBLE, 8)
        for i in range(8):
            with at(45 * i, 4.3 * math.sin(math.pi / 4 * i), 4.3 * math.cos(math.pi / 4 * i)):
                frame(IN, -1.35, 1.35, T + 0.5, P - 0.7, 0.16, INK, 0.05, foot=True)
                bx(MA, -1.7, 1.7, P, P + 0.75, -0.3, -0.1, MARBLE, "zZY")
        # the shaft tapers through its three galleries
        g = [(P + 0.0, P + 9.9, P + 10.9), (0, P + 20.8, P + 21.8), (0, P + 32.2, P + 33.2)]
        r = lambda y: 2.92 - (y - P) * (2.92 - 2.08) / 33.0                   # noqa: E731
        y0 = P
        for i, (_, yb, yt) in enumerate(g):
            out = (3.22, 2.92, 2.66)[i]
            lat(MA, [(r(y0), y0), (r(yb - 0.9), yb - 0.9)], MARBLE, 20)
            lat(MA, [(r(yb), yb - 0.9), (r(yb) + 0.25, yb - 0.55), (out, yb)], MARBLE_SH, 20)     # the brackets
            lat(MA, [(out, yb), (out, yt - 0.15), (out - 0.18, yt - 0.15)], MARBLE, 20)
            mesh(MA, cyl(out - 0.05, out - 0.05, 0.05, PAVE_M, 20).T(0, yb + 0.1, 0))
            rect(MA, -0.32, 0.32, y0 + 1.4, y0 + 2.8, JALI, r(y0 + 1.4) + 0.03)
            y0 = yb + 0.1
        kiosk(0, 0, P + 32.3, 1.75, P + 36.0, P + 39.6, seg=16, fin=2.0, eave=1.6, dr=1.12)


# ── Terrace, mosque and jawab ────────────────────────────────────────────────
def terrace():
    ring = [(-155.0, -60.0), (155.0, -60.0), (155.0, ZN), (-155.0, ZN)]
    mesh(SA, walls(ring, -10.0, T, SAND))
    mesh(SA, cap(ring, T, SAND_L))
    bx(SA, -139.0, 139.0, T, T + 0.95, -60.0, -59.7, SAND)
    with at(180, 0, -60.0):                                                    # the river front: a long blind arcade
        for u in np.arange(-137.5, 137.6, 5.5):
            u = float(u)
            flat(SA, arch(3.7, -6.8, -2.0, u, n=3), SAND_SH, 0.05)
            frame(ST, u - 2.45, u + 2.45, -7.2, -1.1, 0.14, CREAM, 0.05)
        rect(ST, -155, 155, -0.75, -0.45, CREAM, 0.05)
        bx(SA, -155, 155, 0.55, 0.95, 0.0, 0.45, SAND, "ZYy")
    for i, y in enumerate((0.8, 0.4)):
        bx(SA, -13.0, 13.0, -0.2, y, ZN, ZN + 0.45 * (i + 1), SAND_L)
    rect_z = ZN - 0.2                                                          # low pierced railing towards the garden
    for u0, u1 in ((-139.0, -14.0), (14.0, 139.0)):
        bx(SA, u0, u1, T, T + 0.7, rect_z - 0.2, rect_z, SAND)
    # around the tomb, the darker apron with its white star pattern
    mesh(ST, cap([(-55.0, -55.0), (55.0, -55.0), (55.0, 58.0), (-55.0, 58.0)], T + 0.05, APRON))
    for sx in (-1, 1):
        for sz in (-1, 1):
            tower(146.5 * sx, 52.0 * sz, -10.0 if sz < 0 else -1.0, T + 4.0)
        x0, x1 = sorted((73.6 * sx, 82.6 * sx))                                # the tanks
        bx(SA, x0 - 7, x1 + 7, T - 0.1, T + 0.35, -13.0, 13.0, SAND_L)
        for a0, a1, b0, b1 in ((x0 - 0.5, x1 + 0.5, -7.5, -7.0), (x0 - 0.5, x1 + 0.5, 7.0, 7.5), (x0 - 0.5, x0, -7.0, 7.0), (x1, x1 + 0.5, -7.0, 7.0)):
            bx(SA, a0, a1, T + 0.3, T + 0.55, b0, b1, SAND)
        mesh(WA, cap([(x0, -7.0), (x1, -7.0), (x1, 7.0), (x0, 7.0)], T + 0.42, WATER))


def tower(x, z, y0, y1, R=6.6):
    """The octagonal corner towers: a solid foot, a gallery of arches round the core under its eave, a kiosk on top."""
    with at(0, x, z):
        prism(SA, R, R, y0, y1, SAND, 8)
        prism(SA, R, R + 1.1, y1 - 1.0, y1 - 0.2, np.array(SAND) * 0.8, 8, caps="")
        prism(SA, R + 1.1, R + 1.1, y1 - 0.2, y1 + 0.75, SAND, 8, caps="")
        prism(SA, R + 1.05, R + 1.05, y1 - 0.25, y1 + 0.02, SAND_L, 8)
        yc = y1 + 4.2
        prism(SA, R - 1.9, R - 1.9, y1, yc, SAND_SH, 8, caps="")
        w = 2 * R * math.tan(math.pi / 8)
        for i in range(8):
            with at(45 * i, R * math.sin(math.pi / 4 * i), R * math.cos(math.pi / 4 * i)):
                g = w / 3
                flat(SA, [(-w / 2, y1 + 2.2)] + [p for j in (-1, 0, 1) for p in ([(j * g - g * 0.42, y1 + 2.2)] + curve(g * 0.84, yc - 0.3, 1.2, j * g, 2)[::-1][1:-1] + [(j * g + g * 0.42, y1 + 2.2)])]
                     + [(w / 2, y1 + 2.2), (w / 2, yc), (-w / 2, yc)], SAND, 0.0)
                for j in (-1.5, -0.5, 0.5):
                    bx(SA, j * g - 0.14, j * g + 0.14, y1, y1 + 2.4, -0.14, 0.14, SAND, "xXZz")
        prism(SA, R + 1.5, R - 0.1, yc - 0.1, yc + 0.7, SAND, 8, caps="")
        prism(SA, R - 0.1, R + 1.5, yc, yc - 0.1, SAND_SH, 8, caps="")
        prism(SA, R + 0.6, R + 0.6, yc + 0.5, yc + 1.5, SAND, 8)
        kiosk(0, 0, yc + 1.5, 3.4, yc + 5.2, yc + 10.4, SA, SAND, seg=20, eave=1.5, fin=2.0, dr=0.95)


def mosque():
    """The mosque (and its twin): the front faces +z, y from the terrace."""
    L, Dp, y0, top_, pt, hw = 28.3, 11.7, 1.2, 18.2, 20.9, 10.6
    bx(SA, -L - 2.6, L + 2.6, -0.2, y0, -Dp - 1.5, Dp + 7.0, SAND_L)
    with at(0, 0, Dp):
        for s in (-1, 1):
            u0, u1 = sorted((s * hw, s * L))
            ap = y0 + 7.1
            pierced(SA, u0, u1, y0, top_, SAND, 0.0, [(s * 15.4, 5.5, y0 + 0.04, ap), (s * 15.4, 2.9, y0 + 9.6, y0 + 13.4)])
            recess(SA, s * 15.4, 5.5, y0 + 0.04, ap, 4.0, SAND, SAND_D, k=0.85, ky=0.95)
            recess(MA, s * 15.4, 2.9, y0 + 9.6, y0 + 13.4, 0.5, MARBLE_SH, MARBLE_SH, k=0.9)
            spandrel(s * 15.4, 5.5, ap, 0.35, 0.7, INK, 0.05)
            spandrel(s * 15.4, 2.9, y0 + 13.4, 0.35, 0.55, INK, 0.05, n=4)
            for q in (0.0, 1.0):
                frame(ST, s * 15.4 - 4.1 + q * 1.4, s * 15.4 + 4.1 - q * 1.4, y0 + 8.7 + q * 0.4, y0 + 15.6 - q * 0.9, 0.12, CREAM, 0.05, foot=True)
            for y in np.arange(y0 + 1.0, top_ - 2.6, 2.15):                    # the panelled strip beside the corner towers
                frame(ST, *sorted((s * 21.0, s * 25.6)), float(y), float(y) + 1.75, 0.09, CREAM, 0.05, foot=True)
            rect(IN, u0, u1, top_ - 1.5, top_ - 0.6, INK_R, 0.05)
            bx(SA, u0, u1, top_ - 0.4, top_ + 0.7, -0.35, 0.2, SAND, "zZY")
            shaft(s * hw, 0.7, y0, y0 + 22.6, 0.36, SA, SAND_L)
            shaft(s * 20.2, 0.05, y0, y0 + 20.0, 0.30, SA, SAND_L)
        q, ap = 0.8, y0 + 13.6
        flat(SA, [(-hw, y0), (-5.75, y0)] + curve(11.5, ap, 6.0, 0.0, 8)[::-1] + [(5.75, y0), (hw, y0), (hw, pt), (-hw, pt)], SAND, q)
        bx(SA, -hw, hw, top_ - 0.1, pt, -1.4, q, SAND, "xXzY"); bx(SA, -hw, hw, y0, top_, -0.1, q, SAND, "xX")
        recess(SA, 0.0, 11.5, y0 + 0.04, ap, 5.4, SAND_SH, SAND_SH, q, k=0.6, ky=0.86, n=8, rise=6.0)
        jali(0.0, 4.6, y0 + 0.06, y0 + 6.3, q - 5.35, (0.10, 0.055, 0.045))
        spandrel(0.0, 11.5, ap, 0.25, 0.9, INK, q + 0.05, rise=6.0, n=8)
        frame(MA, -9.1, 9.1, y0 + 2.4, y0 + 17.2, 2.0, MARBLE, q + 0.05)
        frame(ST, -6.6, 6.6, y0 + 0.4, y0 + 14.9, 0.14, CREAM, q + 0.05)
        rect(IN, -hw + 0.3, hw - 0.3, pt - 1.7, pt - 0.7, INK_R, q + 0.05)
        bx(SA, -hw - 0.1, hw + 0.1, pt - 0.35, pt + 0.1, -1.5, q + 0.2, SAND)
    for ang, w_, d_, us in ((180, L, Dp, (-21, -14, -7, 0, 7, 14, 21)), (90, Dp, L, (-6.2, 0.0, 6.2)), (-90, Dp, L, (-6.2, 0.0, 6.2))):
        with at(ang):
            with at(0, 0, d_):
                rect(SA, -w_, w_, -0.2, top_, SAND, 0.0)
                rect(IN, -w_ + 0.5, w_ - 0.5, top_ - 1.5, top_ - 0.6, INK_R, 0.05)
                bx(SA, -w_, w_, top_ - 0.4, top_ + 0.7, -0.35, 0.2, SAND, "zZY")
                for u in us:
                    flat(SA, arch(3.6, y0 + 0.6, y0 + 7.0, u, n=4), SAND_SH, 0.05)
                    frame(ST, u - 2.5, u + 2.5, y0 + 0.3, y0 + 7.9, 0.13, CREAM, 0.05)
                    flat(SA, arch(2.6, y0 + 9.6, y0 + 13.6, u, n=3), SAND_SH, 0.05)
                    frame(ST, u - 2.5, u + 2.5, y0 + 8.9, y0 + 14.4, 0.13, CREAM, 0.05, foot=True)
    mesh(SA, cap([(-L, -Dp), (L, -Dp), (L, Dp), (-L, Dp)], top_, SAND_L))
    for u, r, yn, yl, f in ((0.0, 7.5, 20.9, 33.0, 3.4), (-15.4, 5.4, 19.8, 28.3, 2.6), (15.4, 5.4, 19.8, 28.3, 2.6)):
        lat(SA, [(r * 0.93, top_ - 0.1), (r * 0.93, yn)], SAND, 28, u, -0.8)
        lat(IN, [(r * 0.95, yn - 0.9), (r * 0.95, yn - 0.2)], INK, 28, u, -0.8)
        dome(u, -0.8, r, yn, yl, 32 if u == 0 else 28, thin=1, fin=f)
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = sx * (L - 0.4), sz * (Dp - 0.4)
            prism(SA, 1.75, 1.75, -0.2, top_ - 0.4, SAND, 8, x, z, caps="")
            for y in (4.0, 8.0, 12.0, 16.0):
                prism(ST, 1.79, 1.79, y, y + 0.14, CREAM, 8, x, z, caps="")
            prism(SA, 1.75, 2.6, top_ - 0.4, top_ + 0.5, np.array(SAND) * 0.85, 8, x, z, caps="")
            prism(SA, 2.6, 2.6, top_ + 0.5, top_ + 1.2, SAND, 8, x, z)
            kiosk(x, z, top_ + 1.2, 1.65, top_ + 4.2, top_ + 7.0, SA, SAND, seg=14, eave=1.6, fin=1.5, dr=1.05)


# ── The charbagh ─────────────────────────────────────────────────────────────
def cross_ring():
    a, p, e, L, Le = 9.6, 17.8, 9.6, 141.0, 139.5
    q = [(a, -L), (a, -p), (p, -p), (p, -e), (Le, -e), (Le, e), (p, e), (p, p), (a, p), (a, L),
         (-a, L), (-a, p), (-p, p), (-p, e), (-Le, e), (-Le, -e), (-p, -e), (-p, -p), (-a, -p), (-a, -L)]
    return [(x, z + ZC) for x, z in q]


def beds():
    out = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            for poly in ([(22, 16), (77, 16), (77, 77), (16, 77), (16, 22), (22, 22)], [(83, 16), (143.5, 16), (143.5, 77), (83, 77)],
                         [(16, 83), (77, 83), (77, 143.5), (16, 143.5)], [(83, 83), (143.5, 83), (143.5, 143.5), (83, 143.5)]):
                out.append([(sx * u, ZC + sz * v) for u, v in poly])
    return out


def inside(x, z, P_):
    ins = False
    for i in range(len(P_)):
        (xi, zi), (xj, zj) = P_[i], P_[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def paving(outer, beds_, cross):
    """The walks at y = 0: the garden cut on a grid along every edge; a run of paved cells is one slab."""
    xs = sorted({round(p_[0], 3) for r in [outer] + beds_ + [cross] for p_ in r})
    zs = sorted({round(p_[1], 3) for r in [outer] + beds_ + [cross] for p_ in r})
    x0, x1, z0, z1 = outer[0][0], outer[1][0], outer[0][1], outer[2][1]
    xs = [x for x in xs if x0 <= x <= x1]; zs = [z for z in zs if z0 <= z <= z1]
    for j in range(len(zs) - 1):
        run = None
        for i in range(len(xs)):
            ok = i < len(xs) - 1 and not (inside((xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2, cross)
                                          or any(inside((xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2, b) for b in beds_))
            if ok and run is None:
                run = xs[i]
            if not ok and run is not None:
                add(SA, [(run, 0, zs[j]), (xs[i], 0, zs[j]), (xs[i], 0, zs[j + 1]), (run, 0, zs[j + 1])], PAVE, (0, 1, 0))
                run = None


def slab(mat, x0, x1, z0, z1, y, c):
    add(mat, [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], c, (0, 1, 0))


def channel(L0, L1, w, jets):
    """One arm of the cross along local +z: water, marble kerb, sandstone margin, lawn with its cypresses."""
    slab(WA, -w, w, L0, L1, -0.05, WATER)
    for s in (-1, 1):
        a, b = sorted((s * w, s * (w + 0.3)))
        bx(MA, a, b, -0.3, 0.12, L0, L1, MARBLE, "xXY")
        a, b = sorted((s * (w + 0.3), s * (w + 2.5)))
        slab(SA, a, b, L0, L1, 0.03, SAND_L)
        a, b = sorted((s * (w + 2.5), s * 9.6))
        slab(ST, a, b, L0, L1, -0.06, GRASS_D)
        for v in np.arange(L0 + 3.0, L1 - 1.0, 6.4):
            cypress(s * 6.9, float(v))
    if jets:
        for v in np.arange(L0 + 4.0, L1 - 2.0, 5.2):
            mesh(ST, cyl(0.16, 0.07, 0.75, JET, 5).T(0, -0.05, float(v)))


def garden():
    outer = [(-XW + 1.2, ZN), (XW - 1.2, ZN), (XW - 1.2, ZS), (-XW + 1.2, ZS)]
    B_, X = beds(), cross_ring()
    paving(outer, B_, X)
    for b in B_:
        mesh(SA, walls(b, -0.25, 0.0, SAND_L, hole=True))
        mesh(ST, cap(b, -0.25, GRASS))
    mesh(SA, walls(X, -0.3, 0.0, SAND_L, hole=True))
    for ang in (0, 180):
        with at(ang, 0, ZC):
            channel(17.8, 141.0, 2.8, True)
    for ang in (90, -90):
        with at(ang, 0, ZC):
            channel(17.8, 139.5, 2.8, False)
            bx(SA, -9.6, 9.6, 0.1, 0.35, 77.0, 83.0, PAVE)
    p, w2 = 17.8, 7.4                                                # the raised marble tank (al-Hawd al-Kawthar)
    sq = lambda r: [(-r, ZC - r), (r, ZC - r), (r, ZC + r), (-r, ZC + r)]      # noqa: E731
    mesh(MA, walls(sq(p), -0.3, 1.1, MARBLE)); mesh(MA, cap(sq(p), 1.1, PAVE_M, holes=[sq(w2)]))
    mesh(MA, walls(sq(w2), 0.5, 1.1, MARBLE, hole=True)); mesh(WA, cap(sq(w2), 0.75, WATER))
    for k in range(4):
        with at(90 * k, 0, ZC):
            with at(0, 0, p):
                rect(IN, -p + 0.6, p - 0.6, 0.25, 0.95, INK, 0.05)
                bx(MA, -4.0, 4.0, -0.1, 0.55, 0.0, 0.7, MARBLE)
    for dx, dz in ((0, 0), (4, 4), (4, -4), (-4, 4), (-4, -4)):
        mesh(ST, cyl(0.2, 0.08, 1.0, JET, 5).T(dx, 0.75, ZC + dz))
    # flower beds along the lawns that border the great channel
    for sx in (-1, 1):
        for v0, v1 in ((-141, -85), (-75, -24), (24, 75), (85, 141)):
            for z in np.arange(v0 + 3, v1 - 4, 9.0):
                slab(ST, *sorted((sx * 18.2, sx * 19.5)), ZC + z, ZC + z + 6.5, -0.2, FLOWERS[rng.integers(len(FLOWERS))])
    # the trees: the lawns next to the channel are open, the outer quarters are a grove (aerial photograph)
    for b in B_:
        xs, zs_ = [p_[0] for p_ in b], [p_[1] for p_ in b]
        x0, x1, z0, z1 = min(xs), max(xs), min(zs_), max(zs_)
        near = min(abs(x0), abs(x1)) < 60
        spots = []
        for _ in range(400):
            if len(spots) >= (6 if near else 17):
                break
            x, z = rng.uniform(x0 + 4, x1 - 4), rng.uniform(z0 + 4, z1 - 4)
            if near and (abs(x) < 44 or 14 < min(abs(z - z0), abs(z - z1))):
                continue
            if all((x - a) ** 2 + (z - c) ** 2 > (9.5 if not near else 10) ** 2 for a, c in spots):
                spots.append((x, z)); tree(x, z, 1.0 if near else 1.25)


def cypress(x, z):
    """A clipped cypress: a slender rounded column."""
    h, r = rng.uniform(4.0, 5.4), rng.uniform(0.62, 0.8)
    c = np.array(CYPRESS) * rng.uniform(0.88, 1.12)
    m = lathe([(r * 0.55, 0.25), (r, 0.9), (r * 1.02, h * 0.6), (r * 0.72, h * 0.9), (0.0, h)], c, 6).T(x, -0.2, z)
    m.c = m.c * (0.72 + 0.4 * ((m.v[:, 1:2] + 0.2) / h))
    mesh(ST, m)


def tree(x, z, k):
    r = rng.uniform(3.0, 4.6) * k
    c = np.array(TREES[rng.integers(len(TREES))])
    y = r * 0.75 + rng.uniform(2.2, 3.6)
    for i in range(2):
        q = r * (1.0 if i == 0 else rng.uniform(0.62, 0.78))
        a = rng.uniform(0, 6.28)
        d = 0.0 if i == 0 else r * 0.72
        prof = [(q * math.sin(t), -q * math.cos(t) * 0.82) for t in np.linspace(0, math.pi, 5)]
        m = lathe(prof, c, 7)
        s = 0.86 + 0.32 * noise3(m.v + (x, 0, z), 0.45 / k, 3)
        m.v *= s[:, None]
        m.c = m.c * (0.78 + 0.30 * np.clip(m.v[:, 1:2] / q + 0.4, 0, 1))
        mesh(ST, m.T(x + d * math.cos(a), y + (0 if i == 0 else rng.uniform(0.0, 0.5) * r), z + d * math.sin(a)))
    mesh(ST, cyl(0.32 * k, 0.22 * k, y, (0.30, 0.24, 0.18), 5, caps=False).T(x, -0.3, z))


# ── Walls, pavilions, the great gate ─────────────────────────────────────────
def wall_run(x0, z0, x1, z1, y0=-2.0, h=WALL_H, t=2.0, inner=1):
    """The enclosure wall with its pointed merlons; the side towards the garden (inner: ±1) has a blind arcade."""
    L = math.hypot(x1 - x0, z1 - z0)
    ang = math.degrees(math.atan2(x1 - x0, z1 - z0)) - 90
    n = int(L / 1.75)
    with at(ang, (x0 + x1) / 2, (z0 + z1) / 2):
        bx(SA, -L / 2, L / 2, y0, h, -t / 2, t / 2, SAND)
        for s in (1, -1):
            with at(0 if s > 0 else 180, 0, s * t / 2):
                rect(ST, -L / 2, L / 2, h - 0.55, h - 0.38, CREAM, 0.05)
                if s == inner:
                    m = int(L / 5.4)
                    for i in range(m):
                        u = -L / 2 + (i + 0.5) * L / m
                        flat(SA, arch(3.6, 0.3, h - 1.6, u, n=3), SAND_SH, 0.05)
                        frame(ST, u - 2.3, u + 2.3, 0.1, h - 0.95, 0.11, CREAM, 0.05)
        for i in range(n):                                                      # merlons: one plate seen from both sides
            u = -L / 2 + (i + 0.5) * L / n
            add(SA, [(u - 0.62, h, 0), (u + 0.62, h, 0), (u + 0.62, h + 0.75, 0), (u, h + 1.25, 0), (u - 0.62, h + 0.75, 0)], SAND, (0, 0, 1))


def pavilion(sx):
    """The drum houses (naubat khana) at the ends of the cross axis: two storeys, a loggia of three arches, a kiosk."""
    w, d, h1, h = 22.0, 13.4, 5.6, 11.4
    with at(-90 * sx, sx * (XW - 1.2 - d + 0.6), ZC):
        pierced(SA, -w / 2, w / 2, -1.0, h, SAND, 0.0, [(u, 2.6, h1 + 1.0, h1 + 4.3) for u in (-3.0, 0.0, 3.0)], n=4)
        for u in (-3.0, 0.0, 3.0):
            recess(SA, u, 2.6, h1 + 1.0, h1 + 4.3, 2.4, SAND, SAND_D, k=0.95, n=4)
            flat(SA, arch(2.8, 0.9, 4.5, u * 1.2, n=4), SAND_SH, 0.05)
            frame(ST, u * 1.2 - 1.65, u * 1.2 + 1.65, 0.7, 4.95, 0.1, CREAM, 0.05)
        for u in (-8.2, 8.2):
            for y in (0.9, h1 + 1.0):
                frame(ST, u - 1.9, u + 1.9, y, y + 3.6, 0.1, CREAM, 0.05, foot=True)
                flat(SA, arch(1.7, y + 0.5, y + 2.9, u, n=3), SAND_SH, 0.05)
        bx(SA, -w / 2, w / 2, -1.0, h, -d, 0.0, SAND, "xXzY")
        for y in (h1, h):                                                       # the sloping eaves on brackets
            o = 1.3
            add(SA, [(-w / 2 - o, y - 0.35, o), (w / 2 + o, y - 0.35, o), (w / 2, y + 0.15, 0), (-w / 2, y + 0.15, 0)], SAND, (0, 1, 0.4))
            add(SA, [(-w / 2 - o, y - 0.37, o), (w / 2 + o, y - 0.37, o), (w / 2, y - 0.1, 0.02), (-w / 2, y - 0.1, 0.02)], SAND_SH, (0, -1, 0.1))
        for z in (-0.25, -d + 0.05):
            bx(SA, -w / 2, w / 2, h, h + 1.0, z, z + 0.2, SAND)
        for u in (-w / 2, w / 2 - 0.2):
            bx(SA, u, u + 0.2, h, h + 1.0, -d, 0, SAND)
        kiosk(0, -d / 2, h, 2.7, h + 3.7, h + 7.3, SA, SAND, seg=18, eave=1.5, fin=1.7, dr=1.0)


def gate():
    """The great gate (Darwaza-i rauza), 41.2 × 34 m; local front +z faces the forecourt (south), the back the garden."""
    Wg, Dg, Fl, Pt, hw = 20.6, 17.0, 17.2, 21.6, 9.25
    with at(0, 0, GATE_Z):
        mesh(SA, cap([(-Wg, -Dg), (Wg, -Dg), (Wg, Dg), (-Wg, Dg)], Fl, SAND_L))
        bx(SA, -Wg - 1.0, Wg + 1.0, -1.5, 0.35, -Dg - 1.0, Dg + 1.0, SAND_L)
        for ang in (0, 180):
            with at(ang):
                with at(0, 0, Dg):
                    for s in (-1, 1):
                        u0, u1 = sorted((s * hw, s * (Wg - 1.0)))
                        al = [(s * 12.9, 4.0, 0.6, 6.7), (s * 12.9, 4.0, 8.3, 13.9)]
                        pierced(SA, u0, u1, 0, Fl, SAND, 0.0, al, n=4)
                        for u, w, y0, ap in al:
                            recess(SA, u, w, y0, ap, 1.5, SAND, SAND_SH, n=4, k=0.7)
                            spandrel(u, w, ap, 0.3, 0.7, INK, 0.05, n=4)
                            frame(MA, u - 2.75, u + 2.75, y0 - 0.2, ap + 1.15, 0.28, MARBLE, 0.05, foot=True)
                        rect(IN, u0, u1, Fl - 1.4, Fl - 0.6, INK_R, 0.05)
                        bx(SA, u0, u1, Fl - 0.4, Fl + 0.7, -0.35, 0.2, SAND, "zZY")
                        shaft(s * hw, 0.75, 0.3, 26.6, 0.36, SA, SAND_L)
                    q, ap = 0.8, 16.2
                    flat(SA, [(-hw, 0), (-6.2, 0)] + curve(12.4, ap, 6.4, 0.0, 8)[::-1] + [(6.2, 0), (hw, 0), (hw, Pt), (-hw, Pt)], SAND, q)
                    bx(SA, -hw, hw, Fl - 0.1, Pt, -4.2, q, SAND, "xXzY"); bx(SA, -hw, hw, 0, Fl, -0.1, q, SAND, "xX")
                    recess(SA, 0.0, 12.4, 0.36, ap, 6.0, SAND_SH, SAND_SH, q, k=0.6, ky=0.88, n=8, rise=6.4)
                    wb = q - 5.95
                    jali(0.0, 3.0, 0.4, 5.6, wb, (0.10, 0.055, 0.045)); jali(0.0, 2.6, 8.2, 11.0, wb, (0.10, 0.055, 0.045))
                    frame(MA, -2.0, 2.0, 0.4, 6.5, 0.3, MARBLE, wb); rect(MA, -3.7, 3.7, 7.0, 7.4, MARBLE, wb)
                    spandrel(0.0, 12.4, ap, 0.3, 1.0, INK, q + 0.05, rise=6.4, n=8)
                    frame(MA, -8.75, 8.75, 1.6, 19.6, 0.28, MARBLE, q + 0.05)
                    frame(IN, -8.45, 8.45, 1.6, 19.3, 1.25, INK, q + 0.05)
                    frame(MA, -7.15, 7.15, 1.6, 17.95, 0.22, MARBLE, q + 0.05)
                    rect(IN, -hw + 0.2, hw - 0.2, Pt - 1.3, Pt - 0.5, INK_R, q + 0.05)
                    # the row of eleven kiosks over the front
                    g = 2 * (hw - 0.3) / 11
                    flat(SA, [(-hw, Pt + 1.0)] + [p for i in range(11) for p in ([(-hw + 0.3 + (i + 0.08) * g, Pt + 1.0)] + curve(g * 0.84, Pt + 1.75, 0.6, -hw + 0.3 + (i + 0.5) * g, 1)[::-1][1:-1]
                             + [(-hw + 0.3 + (i + 0.92) * g, Pt + 1.0)])] + [(hw, Pt + 1.0), (hw, Pt + 2.1), (-hw, Pt + 2.1)], SAND, 0.45)
                    for i in range(12):
                        u = -hw + 0.3 + i * g
                        bx(SA, u - 0.1, u + 0.1, Pt, Pt + 1.1, 0.25, 0.45, SAND, "xXZ")
                    rect(SA, -hw, hw, Pt, Pt + 2.1, SAND_D, -1.0)
                    add(SA, [(-hw - 0.3, Pt + 1.75, 1.5), (hw + 0.3, Pt + 1.75, 1.5), (hw, Pt + 2.2, 0.4), (-hw, Pt + 2.2, 0.4)], SAND, (0, 1, 0.4))
                    bx(SA, -hw, hw, Pt + 1.9, Pt + 2.4, -1.9, 0.5, SAND, "xXzZY")
                    for i in range(11):
                        dome(-hw + 0.3 + (i + 0.5) * g, -0.7, 0.72, Pt + 2.4, Pt + 3.7, 8, thin=3, fin=0.9, n_fin=4)
        for ang in (90, -90):
            with at(ang):
                with at(0, 0, Wg):
                    ap = 12.6
                    al = [(0.0, 7.6, 0.6, ap), (-9.4, 3.8, 0.6, 6.7), (9.4, 3.8, 0.6, 6.7), (-9.4, 3.8, 8.3, 13.9), (9.4, 3.8, 8.3, 13.9)]
                    pierced(SA, -Dg + 1, Dg - 1, 0, Fl, SAND, 0.0, al, n=4)
                    for u, w, y0, a_ in al:
                        recess(SA, u, w, y0, a_, 2.6 if u == 0 else 1.3, SAND, SAND_SH, n=4, k=0.65)
                        spandrel(u, w, a_, 0.3, 0.7, INK, 0.05, n=4)
                        frame(MA, u - w / 2 - 0.75, u + w / 2 + 0.75, y0 - 0.2, a_ + 1.15, 0.26, MARBLE, 0.05, foot=True)
                    rect(IN, -Dg + 1, Dg - 1, Fl - 1.4, Fl - 0.6, INK_R, 0.05)
                    bx(SA, -Dg + 1, Dg - 1, Fl - 0.4, Fl + 0.7, -0.35, 0.2, SAND, "zZY")
        for sx in (-1, 1):                                                       # corner towers
            for sz in (-1, 1):
                x, z = sx * (Wg - 1.2), sz * (Dg - 1.2)
                prism(SA, 2.35, 2.35, -1.5, Fl - 0.2, SAND, 8, x, z, caps="")
                for y in np.arange(2.0, Fl - 1, 2.4):
                    prism(ST, 2.39, 2.39, float(y), float(y) + 0.13, CREAM, 8, x, z, caps="")
                prism(SA, 2.35, 3.3, Fl - 0.2, Fl + 0.9, np.array(SAND) * 0.85, 8, x, z, caps="")
                prism(SA, 3.3, 3.3, Fl + 0.9, Fl + 1.7, SAND, 8, x, z)
                kiosk(x, z, Fl + 1.7, 2.15, Fl + 5.2, Fl + 8.6, SA, SAND, seg=18, eave=1.5, fin=1.6, dr=1.02)


def enclosure():
    for sx in (-1, 1):
        wall_run(sx * XW, ZN, sx * XW, ZW, inner=sx)
        wall_run(sx * XW, ZW, sx * 20.6, ZW, inner=1 if sx > 0 else -1)
        tower(sx * 147.5, ZW, -2.0, WALL_H - 1.0)
        pavilion(sx)
    gate()


def minarets():
    for sx in (-1, 1):
        for sz in (-1, 1):
            minaret(MIN * sx, MIN * sz)


def mosques():
    for ang, x in ((90, -139.2), (-90, 139.2)):
        with at(ang, x, 0.0, T):
            mosque()


def build():
    # one part per material (few draw calls: Offlined draws the whole complex at once)
    D.clear()
    for f in (tomb, plinth, minarets, terrace, mosques, garden, enclosure):
        f()
    parts = []
    for mat, (V, F, C) in D.items():
        m = Mesh(np.vstack(V), np.vstack(F), np.vstack(C))
        if mat not in (GI, WA):
            m.c = m.c * (0.955 + 0.09 * fbm(m.v, 0.06, 7, 2))[:, None]
        m.c = np.clip(m.c, 0, 1)
        parts.append((mat, m, {"material": mat}))
    return parts


FOOTPRINT = [(-157.0, -61.0), (157.0, -61.0), (157.0, 367.5), (22.0, 367.5), (22.0, GATE_Z + 20.0),
             (-22.0, GATE_Z + 20.0), (-22.0, 367.5), (-157.0, 367.5)]


def main():
    parts = build()
    out_dir = ROOT / "models" / "Q9141"
    tris, size = write_glb(out_dir / "model.glb", parts, roughness=0.85,
                           materials={GI: METAL, WA: {"metallic": 0.0, "roughness": 0.12}, MA: {"roughness": 0.6}, IN: {"roughness": 0.6}, SA: {"roughness": 0.9}})
    meta = out_dir / "meta.json"
    mj = json.loads(meta.read_text(encoding="utf-8"))
    mj["triangles"] = int(tris)
    mj["footprint"] = [[round(x, 1), round(z, 1)] for x, z in FOOTPRINT]
    meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"{tris} triangles, {size / 1e6:.2f} MB")
    for name, m, _ in parts:
        print(f"  {name}: {m.tris} tris, y {m.v[:, 1].min():.1f}..{m.v[:, 1].max():.1f}")


if __name__ == "__main__":
    main()
