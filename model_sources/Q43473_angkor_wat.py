"""
Angkor Wat (Q43473), Siem Reap, Cambodia — the temple, its enclosure and its moat, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: built for King Suryavarman II (died c. 1150), first half of the 12th century; the architect is
not known (tradition names Divakarapandita as the king's priest). Public domain.

What is modelled:
- The whole temple as it stands: the moat with its stepped banks, the western causeway with its lions and naga balustrades,
  the west gopura with its three towers and the gates of the other sides, the inner causeway with the libraries and the
  two ponds, the cruciform terrace.
- The third gallery with its pillared aisle and the wall of reliefs behind it, the cruciform cloister, the second gallery,
  the upper level on its steep stairs with the five lotus-bud towers in receding tiers with their antefixes.
- The forest of the island and its clearings, sugar palms, visitors and monks. Galleries, towers and trees come from
  tools/khmerkit.py, shared by the temples of Angkor.
- Not modelled: the reliefs themselves (only their wall), the interiors, the modern pagodas and stalls.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap — relations 1535019 (first gallery), 12094941 (second gallery), 1648455 (third gallery),
  ways 888649880 (central sanctuary), 886790393 … 886790447 (towers, as tiers with heights), 886790450 …
  886790468 (gallery parts with min_height/height), 888569856 (cruciform cloister), 642066967 (Terrace of
  Honour), 120320892/3 and 120324355/7 (inner libraries), 240011220 and 39842240 (outer libraries), 39842237/8
  (ponds), 1092292990 (west gopura, 235 m), 1092279918, 502932535, 1462271693 (north, south and east gopuras),
  513679283 … 513679288 (outer wall), 1113380295 (the island: inner edge of the moat), 160675481 and relation
  10930344 (the moat), 471925578 (west causeway), 1462276418 (east causeway), 446335238 … 513685094 (retaining
  walls of the temple terrace and of the Terrace of Honour). Taken to model axes and squared; the small
  differences between the two halves (1–3 m) were made symmetric about the axis of the central sanctuary.
  Sizes found: moat outside 1281 × 1500 m, island 897 × 1118 m (moat 190–193 m wide), outer wall 815 × 1033 m,
  first gallery 178 × 211 m (outer face; Wikipedia gives 187 × 215 m), second gallery 102 × 118 m (100 × 115),
  Bakan 60 m square (plus its stairs), central tower 19.4 m across at its base, corner towers 13 m.
- Heights: Wikipedia (en): outer wall 4.5 m; central tower 65 m above the ground, 43 m above the Bakan
  (Bakan floor 22 m). OpenStreetMap parts: first gallery floor 4 m and roofs 10 m, second gallery 11–17 m,
  Bakan galleries 23–29/30 m, corner towers 23 → 43 m, central tower 23 → 62 m (scaled to the published 65 m:
  corner towers 46 m). Estimated (±15–30 %): the processional causeway 1.5 m above the lawn, the temple
  terrace 1.2 m, the first court 3.2 m, the second court 10 m, the gopura and pavilion roofs and the ruined
  towers of the west gopura (14–20 m), the libraries, the Terrace of Honour (2.6 m), the laterite steps of the
  moat banks.
- Water: in the game the ground inside the footprint is levelled flat, so the moat water is put at y = +0.15 (just
  over the levelled ground) and the island is raised by 1.6 m with its stepped banks going down to the water —
  the moat's banks read as in reality (the water about 1.5–2 m below the island) and nothing is hidden under the
  levelled ground. y = 0 is the plain around the moat; every height above is given from the island (y = 1.6).
Grey and ochre sandstone with dark lichen weathering, laterite (red-brown) for the outer wall, the moat banks
and the cores of the terraces, grey corbelled stone roofs.

Axes (docs/MODEL_SPEC.md): +Y up, the main (west) front faces +Z (heading 270.6°, from the outlines of the moat,
the island, the galleries and the axis central sanctuary → west gopura), +X points south (180.6°). Origin at
the centre of the central sanctuary (OSM way 888649880).

    python model_sources/Q43473_angkor_wat.py   -> models/Q43473/model.glb (+ triangles and footprint in meta.json)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import khmerkit as H  # noqa: E402
import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, fbm  # noqa: E402

QID = "Q43473"
G = 1.6                                 # island ground above the levelled plain (see the docstring)
WL = 0.15                               # water of the moat and the ponds' level offset
MX, MZ0, MZ1 = 640.0, -712.0, 788.0     # outside edge of the moat
IX, IZ0, IZ1 = 448.0, -523.0, 595.0     # island (inner edge of the moat)
WX, WZ0, WZ1 = 407.0, -478.0, 555.0     # outer enclosure wall (centre line)
WALL_H, WALL_T = 4.5, 1.4
H_CW = 1.5                              # processional causeway
H_PL = 1.2                              # temple terrace
H_C1 = 3.2                              # first court
F1, E1, R1 = 4.0, 7.6, 10.0             # first gallery: floor, eaves, ridge
H_C2 = 10.0                             # second court
F2, E2, R2 = 10.6, 14.6, 17.0           # second gallery
F3, E3, R3 = 22.5, 27.0, 29.6           # Bakan galleries
TOP_C, TOP_K = 65.0, 46.0               # central and corner towers (above the ground)
FOOTPRINT = [(-MX - 15, MZ0 - 15), (MX + 15, MZ0 - 15), (MX + 15, MZ1 + 15), (16.0, MZ1 + 15), (16.0, 812.0),
             (-16.0, 812.0), (-16.0, MZ1 + 15), (-MX - 15, MZ1 + 15)]


H.LITE, H.RIB = True, 2.4
LAWN = np.array((0.38, 0.47, 0.20))
DRY = np.array((0.55, 0.53, 0.30))
EARTH = np.array((0.64, 0.52, 0.37))
SHADE = np.array((0.20, 0.27, 0.11))
WATER = (0.20, 0.27, 0.22)
LAT = H.LATERITE
CLEAR = ((-150.0, 150.0, -175.0, 215.0), (-148.0, 148.0, 200.0, 430.0), (-95.0, 95.0, 425.0, 552.0))   # open lawns: round the temple, the ponds, the west


def clear(x, z, m=0.0):
    w = 14 * math.sin(z * 0.045) + 8 * math.sin(z * 0.11 + 2) + 9 * math.sin(x * 0.06)
    return any(x0 - m - w < x < x1 + m + w and z0 - m - w * 0.5 < z < z1 + m + w * 0.5 for x0, x1, z0, z1 in CLEAR) or (abs(x) < 34 + m and (z < WZ0 + 70 or z > 420))


# ── Moat, island, woods ───────────────────────────────────────────
def moat():
    """The water, its stepped banks of laterite with a sandstone kerb, and the walk on the far side."""
    for x0, x1, z0, z1 in ((-MX, MX, IZ1 - 3, MZ1), (-MX, MX, MZ0, IZ0 + 3), (-MX, -IX + 3, IZ0, IZ1), (IX - 3, MX, IZ0, IZ1)):
        nx, nz = max(1, round((x1 - x0) / 60)), max(1, round((z1 - z0) / 60))
        X, Z = np.linspace(x0, x1, nx + 1), np.linspace(z0, z1, nz + 1)
        V = [(x, WL, z) for z in Z for x in X]
        F = [f for j in range(nz) for i in range(nx) for q in [j * (nx + 1) + i] for f in ((q, q + nx + 1, q + 1), (q + 1, q + nx + 1, q + nx + 2))]
        A.mesh("water", Mesh(V, F, WATER))
    def r(h, x, z0, z1, n=60.0):
        k = [max(1, round(2 * x / n)), max(1, round((z1 - z0) / n))]
        a, b, c, d = (-x - h, z0 - h), (x + h, z0 - h), (x + h, z1 + h), (-x - h, z1 + h)
        return np.array([(p[0] + (q[0] - p[0]) * i / m, p[1] + (q[1] - p[1]) * i / m) for p, q, m in ((a, b, k[0]), (b, c, k[1]), (c, d, k[0]), (d, a, k[1])) for i in range(m)])
    T = ((4.2, -0.9), (4.2, 0.35), (2.8, 0.35), (2.8, 0.80), (1.4, 0.80), (1.4, G - 0.35), (0.35, G - 0.35), (0.35, G + 0.02), (-1.2, G + 0.02))
    cols = [LAT * 0.7, LAT * 0.95, LAT * 0.8, LAT, LAT * 0.85, H.STONE, H.STONE * 0.9, H.LIGHT]
    H.skin("mamposteria", [(r(h, IX, IZ0, IZ1), y) for h, y in T], cols, jit=0.14)
    H.skin("mamposteria", [(r(-h, MX, MZ0, MZ1)[::-1], y) for h, y in T] + [(r(3.5, MX, MZ0, MZ1)[::-1], G)], cols + [H.LIGHT * 0.95], jit=0.14)
    O_ = [(r(h, MX, MZ0, MZ1), y) for h, y in ((14.0, -0.5), (3.5, G))]
    H.skin("suelo", O_, DRY * 0.9, jit=0.1)


def island():
    """The lawns of the island, painted: mown grass, worn earth on the paths, the dark floor of the woods."""
    xs = np.unique(np.concatenate([np.linspace(-IX + 1.1, IX - 1.1, 28), [-7, 7]]))
    zs = np.linspace(IZ0 + 1.1, IZ1 - 1.1, 36)
    V = np.array([(x, G, z) for z in zs for x in xs])
    n = fbm(V, 0.022, 31, 3)[:, None]
    C = LAWN * (1 - n * 0.55) + DRY * n * 0.55
    for i, (x, _, z) in enumerate(V):
        if WZ0 < z < WZ1 and abs(x) < WX and not clear(x, z):
            C[i] = SHADE
        elif abs(x) < WX + 8 and abs(x) > WX or 0 < z - WZ1 < 30 and abs(x) < 130:
            C[i] = EARTH * 0.6 + C[i] * 0.4
        elif abs(abs(x) - 138) < 10 and -160 < z < 210:
            C[i] = C[i] * 0.6 + EARTH * 0.4
    m = len(xs)
    F = [f for j in range(len(zs) - 1) for i in range(m - 1) for q in [j * m + i] for f in ((q, q + m, q + 1), (q + 1, q + m, q + m + 1))]
    A.mesh("suelo", Mesh(V, F, np.clip(C, 0, 1)))
    for pts, w in ((((-140, 372), (-5, 372)), 3.0), (((5, 372), (140, 372)), 3.0), (((-136, 205), (-136, -150), (136, -150), (136, 205)), 3.2), (((0, -146), (0, WZ0 + 8)), 5.0),
                   (((-136, 8), (-WX + 24, 2)), 4.0), (((136, 8), (WX - 24, -4)), 4.0), (((-84, 300), (-84, 215)), 2.5), (((84, 300), (84, 215)), 2.5)):
        for (x0, z0), (x1, z1) in zip(pts, pts[1:]):
            L = math.hypot(x1 - x0, z1 - z0)
            n, d = max(1, int(L / 14)), ((x1 - x0) / L, (z1 - z0) / L)
            for i in range(n):
                a, b = L * i / n, L * (i + 1) / n
                q = (-d[1] * w / 2, d[0] * w / 2)
                A.add("suelo", [(x0 + d[0] * s + q[0] * e, G + 0.12, z0 + d[1] * s + q[1] * e) for s, e in ((a, -1), (b, -1), (b, 1), (a, 1))], H.tone(EARTH, 0.05), (0, 1, 0))


def woods():
    """The forest inside the wall: one rounded, ragged crown per tree over a dark understorey, and whole trees at its edges."""
    R = np.random.default_rng(5)
    T = []
    for x in np.arange(-WX + 10, WX - 4, 19.0):
        for z in np.arange(WZ0 + 10, WZ1 - 4, 19.0):
            p, q = x + R.uniform(-5, 5), z + R.uniform(-5, 5)
            if not clear(p, q, 6) and min(abs(p - s * WX) for s in (-1, 1)) > 7 and not (abs(q) < 22 and abs(p) > WX - 34):
                T.append((p, q, R.uniform(13, 21) + (R.random() < 0.13) * R.uniform(4, 9), R.uniform(10.0, 14.0), R.uniform(0.8, 1.2)))
    T = np.array(T)
    c = 25.0
    nx, nz = int((2 * WX - 8) / c), int((WZ1 - WZ0 - 8) / c)
    X, Z = np.meshgrid(-WX + 4 + c * np.arange(nx + 1), WZ0 + 4 + c * np.arange(nz + 1))
    X, Z = X + R.uniform(-3, 3, X.shape), Z + R.uniform(-3, 3, X.shape)
    Y = np.zeros(X.shape)
    for x, z, h, r, k in T:                                   # the understorey: a dark sheet half-way up, under the crowns
        d = ((X - x) ** 2 + (Z - z) ** 2) / (r * 1.5) ** 2
        Y = np.maximum(Y, np.where(d < 1, 0.42 * h, 0))
    V = np.stack([X, np.maximum(Y, 2.0) + G, Z], -1).reshape(-1, 3)
    C = np.array((0.12, 0.20, 0.07)) * R.uniform(0.85, 1.15, (len(V), 1))
    m = nx + 1
    F = []
    on = Y.reshape(-1) > 3
    for j in range(nz):
        for i in range(nx):
            q = j * m + i
            for f in ((q, q + m, q + 1), (q + 1, q + m, q + m + 1)):
                if on[list(f)].sum() >= 2:
                    F.append(f)
    A.mesh("jardin", Mesh(V, F, np.clip(C, 0, 1)))
    n = 5                                                     # the crowns: a top, a shoulder and a dark hem, all uneven
    a0 = 2 * math.pi * np.arange(n) / n
    for x, z, h, r, k in T:
        rim = clear(x, z, 24) or abs(x) > WX - 22 or not WZ0 + 22 < z < WZ1 - 22
        a = a0 + R.uniform(0, 1) + R.uniform(-0.2, 0.2, n)
        r1, r2 = r * 0.66 * R.uniform(0.75, 1.2, n), r * 1.02 * R.uniform(0.8, 1.15, n)
        y1, y2 = h * 0.86 + R.uniform(-0.07, 0.05, n) * h, h * (0.20 if rim else 0.45) + R.uniform(-0.05, 0.05, n) * h
        V = np.vstack([[(x + R.uniform(-1.5, 1.5), G + h, z + R.uniform(-1.5, 1.5))],
                       np.stack([x + r1 * np.cos(a), G + y1, z + r1 * np.sin(a)], -1),
                       np.stack([x + r2 * np.cos(a), G + y2, z + r2 * np.sin(a)], -1)])
        g = (np.array(H.GREENS[R.integers(len(H.GREENS))]) * 0.55 + np.array((0.25, 0.36, 0.13)) * 0.45) * k
        g = g * (R.uniform(0.95, 1.25), 1.0, R.uniform(0.8, 1.1))
        C = np.vstack([[g * 1.18], g * R.uniform(0.85, 1.1, (n, 1)), g * R.uniform(0.34, 0.46, (n, 1))])
        F = []
        for i in range(n):
            j = (i + 1) % n
            F += [(0, 1 + j, 1 + i), (1 + i, 1 + j, 1 + n + j), (1 + i, 1 + n + j, 1 + n + i)]
        A.mesh("jardin", Mesh(V, F, np.clip(C, 0, 1)))
    edge = [t for t in T if clear(t[0], t[1], 24) or abs(t[0]) > WX - 22 or t[1] > WZ1 - 22 or t[1] < WZ0 + 22]
    for i, (x, z, h, r, _) in enumerate(edge):
        if clear(x, z, 24) and i % 6 == 0 or i % 17 == 0:
            H.jungle(x, z, G, h * 1.12, r * 0.88, i, n=2, leaves=5)
    for i, (x, z) in enumerate([(-46, 311), (-88, 262), (-60, 207), (-34, 205), (92, 226), (40, 208), (66, 206), (104, 330), (-110, 340), (-120, 250), (25, 322), (-27, 326), (118, 290), (-150, 150), (150, 120), (-152, 60), (58, 470), (-62, 486), (30, 515), (-36, 512),
                                (-100, 205), (110, 205), (82, 310), (-78, 318)]):
        H.sugar_palm(x, z, G, R.uniform(13, 21), i)
    for i, (x, z, h, r) in enumerate([(-55, 209, 11, 6), (-75, 212, 10, 6), (52, 213, 12, 6.5), (80, 210, 10, 6), (-112, 300, 17, 9), (112, 246, 16, 9), (74, 402, 18, 10), (-70, 410, 17, 9), (-120, 395, 20, 11)]):
        H.jungle(x, z, G, h, r, 900 + i, n=4, leaves=5)


# ── The enclosure ────────────────────────────────────────────
def enclosure():
    def run(a, b):
        n = max(1, int(math.dist(a, b) / 30))
        with A.side(a, b):
            h = math.dist(a, b) / 2
            for i in range(n):
                u0, u1 = -h + 2 * h * i / n, -h + 2 * h * (i + 1) / n
                k = H.tone(LAT, 0.1)
                bx("mamposteria", u0, u1, -0.3, WALL_H, -WALL_T / 2, WALL_T / 2, k, "zZ")
                bx("mamposteria", u0, u1, WALL_H, WALL_H + 0.3, -WALL_T / 2 - 0.18, WALL_T / 2 + 0.18, H.STONE, "zZy")
                for s in (-1, 1):
                    A.add("mamposteria", [(u0, WALL_H + 0.3, s * (WALL_T / 2 + 0.18)), (u1, WALL_H + 0.3, s * (WALL_T / 2 + 0.18)), (u1, WALL_H + 0.75, 0), (u0, WALL_H + 0.75, 0)], H.STONE * 0.9, (0, 1, s))
    run((-WX, WZ1), (-118, WZ1)); run((118, WZ1), (WX, WZ1)); run((WX, WZ0), (20, WZ0)); run((-15, WZ0), (-WX, WZ0))
    for x, c in ((-WX, 2.3), (WX, -4.0)):
        for z0, z1 in ((WZ0, c - 20), (c + 20, WZ1)):
            run((x, z1), (x, z0)) if x > 0 else run((x, z0), (x, z1))
    for cx, cz, t in ((-WX, 2.3, 0), (WX, -4.0, 0), (2.5, WZ0 - 3.0, 90)):                      # the gopuras of the other three sides
        with at(t, cx, cz):
            H.plinth(H.cross(0, 0, 9.5, 22, 4.4, 4.2), 0, 0.9)
            y = H.pavilion(0, 0, 0.9, [20.5, 8, 20.5, 8], 3.7, 4.9, 7.3, arms=(0, 90, 180, 270), porch=0)
            H.prasat(0, 0, y - 1.0, 17.5, 3.5, 4, trunc=0.6, worn=0.05)
            for a in (90, 270):
                H.steps(a, 0, 0, 0, 0.9, 10.0, 1.3, 3.0, cheek=False)


def west_gopura():
    """The west entrance, 235 m long: a pillared gallery on the moat side, three ruined towers and the two elephant gates."""
    z = 554.5
    fl = 1.1
    H.plinth(H.rring(-117.5, 117.5, z - 4.6, z + 6.6, 20), 0, fl)
    for x0, x1 in ((-100.0, -38.5), (-23.5, -10.5), (10.5, 23.5), (38.5, 100.0)):
        H.gallery((x0, z + 3.3), (x1, z + 3.3), fl, 6.6, 5.6, 8.2, out="pillars", back="wall", aisle=2.7, step=3.9, rib=1.8)
    for s in (-1, 1):                                                                 # the elephant gates: a passage at ground level
        with at(0, s * 108.5, z):
            for k in (-1, 1):
                H.gallery((k * 6.0 - 2.6, 4.6), (k * 6.0 + 2.6, 4.6), fl, 9.2, 5.4, 7.9, out="wall", back="wall", rib=1.3, ends=(k < 0, k > 0))
            with at(0):
                H.vault(3.3, 6.2, 8.9, -6.5, 6.5)
                for t in (0, 180):
                    with at(t):
                        H.gable(3.3, 0.2, 6.2, 8.9, 6.5, H.STONE, doorway=False)
                        H.door(0, 2.9, 4.4, 0.2, 6.5)
                for k in (-1, 1):
                    with at(90 * k, k * 3.3):
                        A.rect(H.MAT, -6.5, 6.5, 0, 6.2, H.STONE, 0)
    y = H.pavilion(0, z, fl, [19, 9, 17, 9], 4.8, 7.2, 10.4, porch=[3.2, 0, 3.0, 0], step=2.0)
    H.prasat(0, z, y - 1.4, 25.0, 4.6, 5, trunc=0.62, worn=0.06)
    for s in (-1, 1):
        y = H.pavilion(s * 31, z, fl, [12, 7.5, 11, 7.5], 3.7, 6.6, 9.2, porch=[2.4, 0, 2.2, 0], step=1.4)
        H.prasat(s * 31, z, y - 1.2, 19.5, 3.6, 4, trunc=0.5, worn=0.07)
        H.steps(0, s * 31, z, 0, fl, 14.6, 1.6, 3.4, cheek=False); H.steps(180, s * 31, z, 0, fl, 13.4, 1.6, 3.4, cheek=False)
    H.steps(0, 0, z, 0.5, fl, 22.4, 1.2, 6.0, cheek=False); H.steps(180, 0, z, H_CW, H_CW + 0.02, 20.2, 0.4, 7.0, cheek=False)


# ── Causeways ─────────────────────────────────────────────────
def west_causeway():
    """The sandstone causeway over the moat, its side landings in the middle and the lion terrace at its head."""
    y = G + 0.5
    for s in (-1, 1):
        for z0, z1 in ((IZ1 - 2, 684), (697, MZ1 + 2)):
            with A.side((s * 6.2, z1 if s > 0 else z0), (s * 6.2, z0 if s > 0 else z1)):
                h = (z1 - z0) / 2
                n = max(1, int(h / 5))
                for i in range(n):
                    u0, u1 = -h + 2 * h * i / n, -h + 2 * h * (i + 1) / n
                    bx(H.MAT, u0, u1, -0.9, 0.8, -0.5, 0.55, H.tone(LAT, 0.1), "ZY"); A.rect(H.MAT, u0, u1, 0.8, y - 0.35, H.tone(H.STONE), 0.15)
                    bx(H.MAT, u0, u1, y - 0.35, y + 0.14, -0.5, 0.4, H.tone(H.LIGHT), "ZYyz")
        with at(90 * s, s * 6.2, 690.5):                                             # landing with its stair down to the water
            H.plinth([(-6.5, -1), (6.5, -1), (6.5, 7.5), (-6.5, 7.5)], 0.2, y, found=1.2)
            H.steps(0, 0, 0, 0.1, y, 7.6, 3.4, 7.0)
            for k in (-1, 1):
                H.lion(k * 4.4, 6.6, y, 0, 1.15)
    n = 34
    for i in range(n):                                                               # paving, renewed in lengths
        z0, z1 = IZ1 - 2 + (MZ1 + 4 - IZ1) * i / n, IZ1 - 2 + (MZ1 + 4 - IZ1) * (i + 1) / n
        for a, b in ((-5.8, -2.0), (-2.0, 2.0), (2.0, 5.8)):
            A.add("losas", [(a, y, z0), (b, y, z0), (b, y, z1), (a, y, z1)], H.tone(H.LIGHT * 1.05, 0.08), (0, 1, 0))
    H.plinth(H.cross(0, 798.0, 13.5, 11, 8.0, 5.6), 0.1, y, top=H.LIGHT * 1.03)
    H.steps(0, 0, 798.0, 0, y, 11.4, 2.6, 9.0)
    for s in (-1, 1):
        H.steps(90 * s, 0, 798.0, 0, y, 13.9, 2.6, 7.0)
        H.lion(s * 5.4, 808.0, y, 0, 1.25)
        H.naga([(s * 7.4, 790), (s * 7.4, 806.5)], y, heads=(False, True))


def east_causeway():
    xa, xb = -27.0, 37.5
    H.skin("mamposteria", [(np.array([(x + (4 if x > 0 else -4) * f, z) for x, z in H.rring(xa, xb, MZ0 - 3, IZ0 + 3, 20)]), y) for f, y in ((1, -0.8), (0.25, 0.8), (0, G))], [LAT, DRY * 0.8], jit=0.1)
    n = 12
    for i in range(n):
        z0, z1 = MZ0 - 3 + (IZ0 + 6 - MZ0) * i / n, MZ0 - 3 + (IZ0 + 6 - MZ0) * (i + 1) / n
        for a, b, c in ((xa, -0.5, LAWN), (-0.5, 6.5, EARTH), (6.5, xb, LAWN)):
            A.add("suelo", [(a, G + 0.01, z0), (b, G + 0.01, z0), (b, G + 0.01, z1), (a, G + 0.01, z1)], H.tone(c, 0.07), (0, 1, 0))


def processional():
    """The raised causeway from the gopura to the terrace, 350 m long: naga balustrades and six pairs of landings."""
    z0, z1, w = 189.0, 537.0, 4.75
    lands = (500.0, 446.0, 372.0, 334.0, 278.0, 224.0)
    n = 24
    for i in range(n):
        a, b = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
        for s in (-1, 1):
            k = H.tone(H.STONE, 0.1)
            x0, x1 = sorted((s * (w - 0.9), s * w))
            bx(H.MAT, x0, x1, -0.4, H_CW - 0.3, a, b, k, "X" if s > 0 else "x")
            x0, x1 = sorted((s * (w - 0.9), s * (w + 0.25)))
            bx(H.MAT, x0, x1, H_CW - 0.3, H_CW + 0.02, a, b, H.tone(H.LIGHT), "XyY" if s > 0 else "xyY")
        for p, q in ((-w + 0.9, 0.0), (0.0, w - 0.9)):
            A.add("losas", [(p, H_CW, a), (q, H_CW, a), (q, H_CW, b), (p, H_CW, b)], H.tone(H.LIGHT * 1.06, 0.08), (0, 1, 0))
    for s in (-1, 1):
        cuts = [z1] + [v for c in lands for v in (c + 2.6, c - 2.6)] + [z0 + 1]
        for i in range(0, len(cuts) - 1, 2):
            H.naga([(s * (w - 0.3), cuts[i]), (s * (w - 0.3), cuts[i + 1])], H_CW, heads=(i > 0, i < len(cuts) - 2), step=5.6, size=2.0)
        for c in lands:
            with at(90 * s, s * w, c):
                H.plinth([(-2.6, -0.5), (2.6, -0.5), (2.6, 3.6), (-2.6, 3.6)], 0, H_CW - 0.03)
                H.steps(0, 0, 0, 0, H_CW - 0.03, 4.0, 2.0, 3.6)
    for s in (-1, 1):                                                                  # the two outer libraries
        cx, cz = s * 32.0, 369.0
        H.plinth(H.cross(cx, cz, 13.4, 19.0, 5.6, 5.4), 0, 2.0, prof=H.PLINTH)
        H.pavilion(cx, cz, 2.0, [16.0, 10.6, 16.0, 10.6], 4.2, 6.2, 9.2, porch=[2.0, 1.6, 2.0, 1.6], step=1.7)
        for a, r in ((0, 19.6), (180, 19.6), (90, 14.0), (270, 14.0)):
            H.steps(a, cx, cz, 0, 2.0, r, 2.6, 3.4)
    for s in (-1, 1):                                                                  # the ponds with their lotus
        x0, x1 = (30.0, 80.5) if s > 0 else (-80.5, -30.0)
        za, zb = 218.0, 294.5
        P = H.rring(x0, x1, za, zb, 13)
        H.skin("mamposteria", [(H.grown(P, 1.2), 0.0), (H.grown(P, 1.0), 0.32), (P, 0.32)], [LAT, H.STONE], jit=0.12)
        H.skin("mamposteria", [(np.array(P)[::-1], -0.4), (np.array(P)[::-1], 0.32)], LAT * 0.8, jit=0.12)
        A.deck("water", P, 0.13, WATER)
        R = np.random.default_rng(40 + s)
        for _ in range(110 if s < 0 else 50):
            x, z, r = R.uniform(x0 + 2, x1 - 2), za + 2 + (zb - za - 4) * R.beta(1.1, 1.6), R.uniform(0.4, 1.3)
            A.add("jardin", [(x + r * math.cos(t), 0.20, z + r * math.sin(t)) for t in (0, 1.25, 2.5, 3.75, 5.0)], np.array((0.30, 0.42, 0.20)) * R.uniform(0.8, 1.2), (0, 1, 0))


# ── The temple ───────────────────────────────────────────────
def terrace():
    H.plinth(H.rring(-133, 133, -145, 200, 16), 0, H_PL, LAT, top=LAWN * 0.95 + 0.02, mat="mamposteria")
    for a, r in ((0, 200.5), (180, 145.5), (90, 133.5), (270, 133.5)):
        H.steps(a, 0 if a in (0, 180) else (0), 8 if a in (90, 270) else 0, 0, H_PL, r, 2.2, 8.0)
    # the Terrace of Honour: a cross on short round columns, a smaller one over it
    H.plinth(H.cross(0, 159.7, 22.7, 28.4, 6.5, 6.4), H_PL, 2.3, prof=H.PLINTH, top=H.LIGHT)
    H.plinth(H.cross(0, 156.5, 10.3, 18.3, 4.0, 3.9), 2.3, 2.8, top=H.LIGHT)
    for s in (-1, 1):
        H.steps(90 * s, 0, 159.7, H_PL, 2.3, 23.3, 2.0, 5.0)
        H.naga([(s * 6.2, 187.4), (s * 6.2, 166.8), (s * 22.0, 166.8)], 2.3, heads=(True, True), step=2.8)
        H.naga([(s * 22.0, 152.6), (s * 6.2, 152.6), (s * 6.2, 137.0)], 2.3, heads=(True, False), step=2.8)
        H.lion(s * 4.6, 187.3, 2.3, 0, 1.2); H.lion(s * 22.2, 163.5, 2.3, 90 * s, 1.1); H.lion(s * 22.2, 156.0, 2.3, 90 * s, 1.1)
    H.steps(0, 0, 159.7, H_PL, 2.3, 28.9, 2.4, 8.0)


def first_gallery():
    """The gallery of the bas-reliefs, its corner pavilions and its entrances."""
    xg, z0, z1, W = 84.0, -87.0, 114.0, 5.4
    H.plinth(H.rring(-89.4, 89.4, -92.4, 119.4, 12), H_PL, F1, prof=H.PLINTH, top=H.LIGHT * 0.85)
    c = 12.5
    rel = H.STONE * 0.95
    h = W / 2
    for a, b in (((-xg + c, z1 + h), (-26.0, z1 + h)), ((26.0, z1 + h), (xg - c, z1 + h)),
                 ((xg - c, z0 - h), (8.2, z0 - h)), ((-8.2, z0 - h), (-xg + c, z0 - h)),
                 ((xg + h, z1 - c), (xg + h, 21.7)), ((xg + h, 5.3), (xg + h, z0 + c)), ((-xg - h, z0 + c), (-xg - h, 5.3)), ((-xg - h, 21.7), (-xg - h, z1 - c))):
        H.gallery(a, b, F1, W, E1, R1, out="pillars", back="wall", aisle=2.7, step=3.9, rib=1.7, wall_c=rel)
    for x0, x1, a, b in ((-80.6, -53.5, -83.6, 62), (53.5, 80.6, -83.6, 62), (-53.5, 53.5, -83.6, -55.2), (-80.6, -28.5, 67.5, 110.6), (28.5, 80.6, 67.5, 110.6), (-80.6, -53.5, 62, 67.5), (53.5, 80.6, 62, 67.5)):
        A.add("suelo", [(x0, F1 + 0.12, a), (x1, F1 + 0.12, a), (x1, F1 + 0.12, b), (x0, F1 + 0.12, b)], LAWN * 0.95 + DRY * 0.1, (0, 1, 0))      # the grass of the first court
    for sx in (-1, 1):
        for z in (z0, z1):
            H.pavilion(sx * xg, z, F1, 9.3, 3.5, E1 + 0.5, R1 + 0.5, porch=[2.2 if (a == 0) == (z == z1) and a in (0, 180) or a == (90 if sx > 0 else 270) else 0 for a in (0, 90, 180, 270)], step=1.5)
    for a, x, z in ((90, xg, 13.5), (270, -xg, 13.5), (180, 0, z0)):
        H.pavilion(x, z, F1, [9.0, 8.0, 7.5, 8.0], 3.9, E1 + 0.9, R1 + 1.0, arms=(a, a + 90, a + 180, a + 270), porch=[2.4, 0, 0, 0], step=1.8)
        H.steps(a, x, z, H_PL, F1, 11.9, 4.2, 4.0)
        with at(a, x, z):
            for s in (-1, 1):
                H.lion(s * 2.9, 15.0, H_PL + 1.2, 0, 1.1)
    y = H.pavilion(0, z1, F1, [12, 9.3, 9, 9.3], 4.7, E1 + 1.5, R1 + 1.9, porch=[3.4, 0, 0, 0], step=2.2)
    H.prasat(0, z1, y - 1.5, 26.0, 4.4, 5, trunc=0.45, worn=0.06)
    for s in (-1, 1):
        y = H.pavilion(s * 17.5, z1, F1, [9.5, 8.3, 8, 8.3], 3.6, E1 + 0.9, R1 + 1.0, porch=[2.6, 0, 0, 0], step=1.6)
        H.prasat(s * 17.5, z1, y - 1.2, 21.0, 3.4, 4, trunc=0.4, worn=0.07)
        H.steps(0, s * 17.5, z1, H_PL, F1, 12.6, 4.2, 3.6)
    H.steps(0, 0, z1, 2.8, F1, 15.9, 1.6, 6.5, cheek=False)


def cloister():
    """Preah Poan: galleries on pillars round four sunken basins, and the two libraries of the first court."""
    y, e, r = F1 + 0.5, E1 + 0.6, R1 + 0.6
    for x in (-24.4, 24.4):
        H.gallery((x + (2.5 if x > 0 else -2.5), 111.0) if x > 0 else (x - 2.5, 70.0), (x + 2.5, 70.0) if x > 0 else (x - 2.5, 111.0), y, 5.0, e, r, out="windows", back="pillars", step=3.0, rib=1.5)
    for p, q in (((-3.0, 70.0), (-3.0, 86.0)), ((-3.0, 92.0), (-3.0, 109.0)), ((-21.9, 92.0), (-3.0, 92.0)), ((3.0, 92.0), (21.9, 92.0))):
        H.gallery(p, q, y, 6.0, e, r, out="pillars", back="pillars", step=2.9, rib=1.5)
    for s in (-1, 1):
        for z0, z1 in ((94.5, 108.5), (71.0, 84.0)):
            x0, x1 = sorted((s * 4.4, s * 20.6))
            A.add("losas", [(x0, y - 0.35, z0), (x1, y - 0.35, z0), (x1, y - 0.35, z1), (x0, y - 0.35, z1)], H.LIGHT * 0.7, (0, 1, 0))
    with at(0, 0, 89, y):
        H.vault(3.2, e + 0.9 - y, r + 1.0 - y, -4.5, 4.5, crest=False)
        with at(90):
            H.vault(3.2, e + 0.9 - y, r + 1.0 - y, -4.5, 4.5, crest=False)
        for k in range(4):
            with at(90 * k):
                H.pediment(2.7, e + 0.8 - y, 2.4, 4.8)
    for s in (-1, 1):
        cx, cz = s * 62.0, 89.0
        H.plinth(H.cross(cx, cz, 9.6, 16.4, 4.6, 4.4), F1, 6.0, prof=H.PLINTH)
        H.pavilion(cx, cz, 6.0, [13.2, 7.6, 13.2, 7.6], 3.5, 9.6, 12.2, porch=[1.8, 1.2, 1.8, 1.2], step=1.3)
        for a, r_ in ((0, 17.0), (180, 17.0)):
            H.steps(a, cx, cz, F1, 6.0, r_, 2.6, 3.0)


def second_gallery():
    x1, z0, z1, W = 51.0, -53.0, 65.0, 5.8
    H.plinth(H.rring(-x1, x1, z0, z1, 10), F1, F2, prof=[(d * 1.5, f) for d, f in H.PLINTH], top=H.LIGHT * 0.9)
    h = W / 2
    g = x1 - 0.9
    for a, b in (((-g + 9, z1 - 0.9), (-7.5, z1 - 0.9)), ((7.5, z1 - 0.9), (g - 9, z1 - 0.9)), ((g - 9, z0 + 0.9), (6.5, z0 + 0.9)), ((-6.5, z0 + 0.9), (-g + 9, z0 + 0.9)),
                 ((g, z1 - 9), (g, 13)), ((g, -1), (g, z0 + 9)), ((-g, z0 + 9), (-g, -1)), ((-g, 13), (-g, z1 - 9))):
        H.gallery(a, b, F2, W, E2, R2, out="wall", back="wall", step=3.0, rib=1.5)
    for sx in (-1, 1):
        for z in (z0 + 0.9 + h, z1 - 0.9 - h):
            y = H.pavilion(sx * (g - h), z, F2, 6.4, 3.6, E2 + 0.4, R2 + 0.6, step=1.2)
            H.prasat(sx * (g - h), z, y - 1.3, 29.5, 3.9, 5, trunc=0.62, worn=0.07)
    for a, x, z, hi in ((90, g - h, 6.0, 0), (270, -g + h, 6.0, 0), (180, 0, z0 + 0.9 + h, 0), (0, 0, z1 - 0.9 - h, 1)):
        y = H.pavilion(x, z, F2, [6.8, 7.0, 5.5, 7.0], 3.8, E2 + 0.7, R2 + 0.8, arms=(a, a + 90, a + 180, a + 270), porch=[1.6, 0, 0, 0], step=1.5)
        H.steps(a, x, z, F1 if not hi else F1 + 0.5, F2, 8.9, 5.2, 3.2)
    for s in (-1, 1):                                                                   # the small libraries and the raised walk
        cx, cz = s * 15.0, 47.5
        H.plinth(H.cross(cx, cz, 5.9, 8.8, 3.1, 2.9), F2, F2 + 1.5, prof=H.PLINTH)
        H.pavilion(cx, cz, F2 + 1.5, [7.3, 4.6, 7.3, 4.6], 2.4, F2 + 4.4, F2 + 6.3, step=0.9)
    H.plinth([(-2.4, 37.5), (2.4, 37.5), (2.4, 57.0), (-2.4, 57.0)], F2, F2 + 1.3)
    H.plinth([(-9.5, 45.5), (9.5, 45.5), (9.5, 49.5), (-9.5, 49.5)], F2, F2 + 1.28)


def bakan():
    """The third level: the steep base with its twelve stairs, the gallery and its cross, and the five towers."""
    c = H.STONE
    lv = [F2, 14.6, 18.6, F3]
    for (y0, y1), a in zip(zip(lv, lv[1:]), (34.6, 32.9, 31.2)):
        H.plinth(H.rring(-a, a, -a, a, 8.0), y0, y1, prof=[(d * 1.5, f) for d, f in H.PLINTH], top=H.LIGHT * 0.95, found=0.3)
    for a in range(4):
        for off, w in ((-25.0, 2.8), (0.0, 3.8), (25.0, 2.8)):
            with at(90 * a, 0, 0):
                H.steps(0, off, 0, F2, F3, 31.6, 7.6, w, n=20)
    g, W, h = 30.0, 5.2, 2.6
    for a in range(4):
        with at(90 * a):
            for u0, u1 in ((-g + 9.4, -4.4), (4.4, g - 9.4)):
                H.gallery((u0, g), (u1, g), F3, W, E3, R3, out="windows", back="wall", step=2.6, rib=1.3)
            H.arm(0, 0, g - h, F3, 0, 4.6, 3.3, E3 + 0.9, R3 + 1.0, porch=1.6)
            H.arm(0, 0, 0, F3, 12.5, g - W, 2.5, E3, R3 - 0.2, doorway=False)            # the cross galleries
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx, cz = sx * 25.2, sz * 25.2
            for a in (0, 90, 180, 270):
                H.arm(a, cx, cz, F3, 4, 8.0 if (a == 0) == (sz > 0) and a in (0, 180) or a == (90 if sx > 0 else 270) else 7.0, 2.7, E3 + 0.3, R3 + 0.3)
            H.shrine(cx, cz, F3, R3 + 2.6, 5.3, doors=())
            H.prasat(cx, cz, R3 + 2.6, TOP_K, 5.2, 8, worn=0.02)
    for a in range(4):                                                                  # the porches of the sanctuary, one over the other
        H.arm(90 * a, 0, 0, F3, 6.5, 13.6, 3.0, 29.5, 33.0, porch=1.8)
        H.arm(90 * a, 0, 0, 29.0, 6.5, 11.4, 3.3, 33.0, 36.6, doorway=False, windows=False)
    H.shrine(0, 0, F3, 38.4, 8.6, doors=(), c=c)
    H.prasat(0, 0, 38.4, TOP_C, 8.3, 9, worn=0.018)


def people():
    R = np.random.default_rng(8)
    with at(0, 0, 0, G):
        for _ in range(26):
            O.visitor(R.uniform(-3.4, 3.4), H_CW, R.uniform(195, 530), R)
        for _ in range(12):
            O.visitor(R.uniform(-95, 95), 0.02, R.uniform(206, 214), R)
        for i in range(6):
            H.monk(-36 - 1.3 * i + R.uniform(-0.3, 0.3), 302 + R.uniform(-1, 1), 0.0)
        for i in range(5):
            H.monk(1.5 + R.uniform(-1, 1), 255 + 1.6 * i, H_CW)
    for _ in range(16):
        O.visitor(R.uniform(-5, 5), G + 0.5, R.uniform(600, 800), R)


def main():
    with at(0, 0, 0, G):
        enclosure(); west_gopura()
        processional(); terrace(); first_gallery(); cloister(); second_gallery(); bakan()
    west_causeway()
    H.lichen(0.78)
    moat(); east_causeway(); island(); woods(); people()
    A.save(QID, FOOTPRINT, vary=0.1, freq=0.03, join={"tela": "madera", "losas": "sillares"})


if __name__ == "__main__":
    main()
