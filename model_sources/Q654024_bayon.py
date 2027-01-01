"""
Bayon (Q654024), Angkor Thom, Siem Reap, Cambodia — the state temple of Jayavarman VII, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: late 12th – early 13th century, for the Khmer king Jayavarman VII (died c. 1218), altered under
Jayavarman VIII and later; the architects are not known. Public domain.

What is modelled:
- The outer gallery with its wall of reliefs, its pillars that lost their roof, the gopuras and corner pavilions; the two
  libraries of the court; the inner gallery with its towers.
- The upper terrace with the face towers (each with its two to four sculpted faces under the diadem and a broken lotus
  top) and the round central tower with its chapels, 43 m high.
- Loose blocks, trodden grass and earth, the forest round the clearing, visitors. Built with tools/khmerkit.py.
- Not modelled: the reliefs and devatas, the interiors; the faces are one sculpted type, not portraits of each stone.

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

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import egyptkit as E  # noqa: E402
import khmerkit as H  # noqa: E402
import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, fbm  # noqa: E402

QID = "Q654024"
F_O = 1.0                              # outer gallery floor (plinth)
F_I = 3.2                              # inner gallery floor
F_U = 7.5                              # upper terrace
TOP_C = 43.0                           # central tower
RI = (-55.5, 57.5, -53.5, 68.5)
RO = (-60.0, 62.0, -58.0, 71.0)
GI = (-32.0, 34.0, -30.3, 43.5)
UPPER = [(23.1, 13.7), (16.4, 13.9), (16.4, 25.9), (9.7, 25.9), (9.8, 38.5), (-9.7, 38.5), (-9.8, 26.2),
         (-15.4, 26.2), (-15.5, 15.5), (-27.0, 15.4), (-27.0, -6.2), (-15.8, -6.3), (-15.9, -14.8), (-9.0, -14.9),
         (-9.1, -25.3), (6.9, -25.3), (7.0, -15.4), (13.5, -15.4), (13.5, -10.1), (29.0, -10.1), (29.0, 13.8)]
PLAT = (-76.7, 81.6, -76.8, 91.9)
FOOTPRINT = [(PLAT[0] - 1, PLAT[2] - 1), (PLAT[1] + 1, PLAT[2] - 1), (PLAT[1] + 1, PLAT[3] + 1),
             (19.0, PLAT[3] + 1), (19.0, 155.5), (-11.0, 155.5), (-11.0, PLAT[3] + 1), (PLAT[0] - 1, PLAT[3] + 1)]


H.LITE, H.RIB = True, 1.6
H.STONE = np.array((0.58, 0.545, 0.47))
H.LIGHT = np.array((0.68, 0.635, 0.55))
H.ROOF = np.array((0.48, 0.455, 0.40))
H.RNG = np.random.default_rng(654)
GRASS = np.array((0.40, 0.48, 0.22))
EARTH = np.array((0.62, 0.50, 0.36))
WARM = np.array((0.68, 0.56, 0.42))                          # the ochre side of the sandstone
GX, GZ = (GI[0] + 2.3, GI[1] - 2.3), (GI[2] + 2.3, GI[3] - 2.3)   # centre lines of the inner gallery


def hue(seed):
    """Each tower has its own mix of grey and ochre stone."""
    return H.STONE + (WARM - H.STONE) * np.random.default_rng(seed).uniform(0, 0.75)


def ground():
    x0, x1, z0, z1 = PLAT
    X, Z = np.linspace(x0, x1, 27), np.linspace(z0, z1, 29)
    V = np.array([(x, 0.06, z) for z in Z for x in X])
    n = fbm(V, 0.04, 41, 3)
    d = np.maximum(np.maximum(RO[0] - V[:, 0], V[:, 0] - RO[1]), np.maximum(RO[2] - V[:, 2], V[:, 2] - RO[3]))
    k = np.clip(n * 0.9 + np.clip(1 - np.abs(d - 3) / 8, 0, 1) * 0.55, 0, 1)[:, None]
    F = [f for j in range(28) for i in range(26) for q in [j * 27 + i] for f in ((q, q + 27, q + 1), (q + 1, q + 27, q + 28))]
    A.mesh("suelo", Mesh(V, F, GRASS * (1 - k) + EARTH * k))
    R = np.random.default_rng(3)
    for xa, xb, za, zb in ((RI[0] + 1, GI[0] - 2.5, RI[2] + 1, RI[3] - 1), (GI[1] + 2.5, RI[1] - 1, RI[2] + 1, RI[3] - 1), (GI[0] - 2.5, GI[1] + 2.5, RI[2] + 1, GI[2] - 2.5), (GI[0] - 2.5, GI[1] + 2.5, GI[3] + 2.5, RI[3] - 1)):
        nx, nz = max(1, round((xb - xa) / 6)), max(1, round((zb - za) / 6))          # trodden earth and grass over the floor of the court
        for i in range(nx):
            for j in range(nz):
                k = np.clip(R.normal(0.72, 0.18), 0, 1)
                A.add("suelo", [(xa + (xb - xa) * (i + a) / nx, F_O + 0.12, za + (zb - za) * (j + b) / nz) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], GRASS * (1 - k) + EARTH * 0.92 * k, (0, 1, 0))
    P = np.array(H.rring(x0, x1, z0, z1, 12))
    H.skin("mamposteria", [(H.grown(P, 0.6), -0.8), (H.grown(P, 0.6), 0.1), (H.grown(P, 0.3), 0.1), (H.grown(P, 0.3), 0.36), (H.grown(P, -0.8), 0.36), (H.grown(P, -0.8), 0.05)], H.LATERITE, jit=0.14)
    with at(0, 0, 0):
        E.rocks("sillares", 190, lambda R: (lambda s, e, f: (s, 0.05, 1.5 + e) if f < 0.35 else ((-66 - e * 0.5, 0.05, s) if f < 0.65 else (69 + e * 0.5, 0.05, s)) if f < 0.9 else (s, 0.05, 80 + e))(R.uniform(-58, 60), R.uniform(0, 8), R.random()) if R.random() < 0.72
                else (R.choice([-1, 1]) * R.uniform(39, 51) + 1, F_O + 0.1, R.uniform(-45, 60)), 1.15, H.STONE, 8)


def outer_gallery():
    """The gallery of the bas-reliefs: its wall, the pillars with what is left of their beams, and a few stretches of vault."""
    R = np.random.default_rng(4)
    xi0, xi1, zi0, zi1 = RI
    xo0, xo1, zo0, zo1 = RO
    H.plinth(H.rring(xo0 - 0.4, xo1 + 0.4, zo0 - 0.4, zo1 + 0.4, 10), 0.0, F_O, prof=H.PLINTH, top=H.LIGHT * 0.86)
    for k, (a, b) in enumerate((((xi0 - 1.1, zi1 + 1.1), (xi1 + 1.1, zi1 + 1.1)), ((xi1 + 1.1, zi1 + 1.1), (xi1 + 1.1, zi0 - 1.1)), ((xi1 + 1.1, zi0 - 1.1), (xi0 - 1.1, zi0 - 1.1)), ((xi0 - 1.1, zi0 - 1.1), (xi0 - 1.1, zi1 + 1.1)))):
        L = math.dist(a, b)
        out = (xo1 - xi1 if k == 1 else xi0 - xo0 if k == 3 else zo1 - zi1 if k == 0 else zi0 - zo0) - 1.5
        mid = {0: 2.9, 1: -0.8, 2: 1.4, 3: 2.1}[k]                    # the gopura on this side
        with A.side(a, b):
            cu = (a[0] + b[0]) / 2 if k in (0, 2) else (a[1] + b[1]) / 2
            g = (mid - cu) * (1 if k in (0, 3) else -1)
            n = int(L / 4.2)
            hs = [R.uniform(4.6, 5.3) for _ in range(n + 1)]
            for i in range(n):
                u0, u1 = -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n
                c = H.tone(H.STONE, 0.1)
                h = hs[i]
                bx(H.MAT, u0, u1, F_O, h, -1.1, 0, c, "ZzY" + ("x" if i and hs[i - 1] < h else "") + ("X" if i < n - 1 and hs[i + 1] < h else ""))
                A.rect(H.MAT, u0, u1, F_O + 0.3, F_O + 0.55, c * 1.1, 0.08)
                for r in range(3):                                        # the registers of the reliefs
                    A.rect(H.MAT, u0 + 0.05, u1 - 0.05, F_O + 0.62 + 0.95 * r, F_O + 1.5 + 0.95 * r, np.clip(H.STONE * R.uniform(0.66, 0.88), 0, 1), 0.05)
            m = int(L / 3.0)
            on = []
            for i in range(m + 1):
                u = -L / 2 - 2.2 + (L + 4.4) * i / m
                ok = abs(u - g) > 7.4 and abs(u) < L / 2 - 4.5
                h = 3.4 if R.random() > 0.12 else R.uniform(0.7, 2.4)
                on.append((u, ok and h == 3.4))
                if ok:
                    H.pillar(u, out, F_O, F_O + h, 0.3, H.STONE * 1.12)
                    if R.random() < 0.55:
                        H.pillar(u, out - 2.0, F_O, F_O + 3.4, 0.27, H.STONE * 1.05)
            for (u, p), (v, q) in zip(on, on[1:]):
                if p and q and R.random() < 0.72:
                    bx(H.MAT, u - 0.3, v + 0.3, F_O + 3.4, F_O + 4.0, out - 0.35, out + 0.35, H.tone(H.STONE * 1.03, 0.1))
                    if R.random() < 0.3:
                        bx(H.MAT, u + 0.2, v - 0.6, F_O + 4.0, F_O + 4.5, out - 0.3, out + 0.3, H.tone(H.STONE, 0.1))
            for u0, u1 in ((-L / 2 + 5, -L / 2 + 13), (L / 2 - 14, L / 2 - 5), (g - 13, g - 6.5), (g + 6.5, g + 11)):      # the roof that is left
                with at(90, 0, out / 2 - 0.1):
                    H.vault(out / 2 + 0.5, F_O + 4.1, F_O + 6.6, u0, u1, lost=0.12)


def outer_pavilions():
    mx = ((RI[0] - 1.1 + RO[0]) / 2, (RI[1] + 1.1 + RO[1]) / 2)
    mz = ((RI[2] - 1.1 + RO[2]) / 2, (RI[3] + 1.1 + RO[3]) / 2)
    for i, x in enumerate(mx):
        for j, z in enumerate(mz):
            y = H.pavilion(x, z, F_O, 7.4, 3.5, F_O + 4.7, F_O + 7.2, step=1.2)
            H.prasat(x, z, y - 1.3, y + 9.5, 3.5, 4, trunc=0.45, worn=0.09, c=hue(i * 2 + j))
            E.rocks("sillares", 12, lambda R: (x + R.uniform(-9, 9), F_O * 0.3, z + R.uniform(7, 11) * (1 if j else -1)), 1.2, H.STONE, i * 2 + j)
    for n, (a, x, z, end, tr) in enumerate(((0, 2.9, mz[1], 81.6, 0.62), (180, -1.4, mz[0], -67.3, 0.5), (90, mx[1], 0.8, 73.0, 0.5), (270, mx[0], 2.1, -70.4, 0.55))):
        ext = abs(end - (z if a in (0, 180) else x))
        y = H.pavilion(x, z, F_O, [ext - 2.6, 10.5, 9.0, 10.5], 4.1, F_O + 5.6, F_O + 8.6, arms=(a, a + 90, a + 180, a + 270), porch=[2.6, 0, 1.8, 0], step=1.8)
        H.face_tower(x, z, y - 2.2, y + 13.0, 4.0, hue(20 + n), fine=1, body=0.0, trunc=tr, head=6.0, tiers=3)
        H.steps(a, x, z, 0, F_O, ext + 0.5, 1.8, 5.0)
        for s in (-1, 1):
            with at(a, x, z):
                H.lion(s * 3.6, ext + 1.4, 0.1, 0, 1.15)


def libraries():
    for s, (cx, cz) in enumerate(((-36.5, 56.3), (46.2, 53.2))):
        H.plinth(H.cross(cx, cz, 4.9, 7.4, 3.2, 5.2), F_O - 0.2, 4.0, prof=H.PLINTH)
        H.pavilion(cx, cz, 4.0, [6.4, 4.2, 6.4, 4.2], 2.6, 7.3, 9.4, step=1.1, porch=[0.0, 0, 0.0, 0])
        for a in (0, 180):
            H.steps(a, cx, cz, F_O - 0.2, 4.0, 7.9, 3.4, 2.6)


def inner_gallery():
    """The second enclosure on its base, and the ring of face towers that rises over it."""
    x0, x1, z0, z1 = GI
    H.plinth(H.rring(x0, x1, z0, z1, 9), F_O - 0.4, F_I, prof=H.PLINTH, top=H.STONE * 0.8, k=1.3)
    Y, e, r, W = F_I, F_I + 3.7, F_I + 6.0, 4.6
    c0, c1 = 5.2, 5.0
    for (xa, xb, z, t) in ((GX[0], GX[1], z1, 1), (GX[0], GX[1], z0, -1)):
        cut = [xa + c0, -15 - 3.6, -15 + 3.6, -5.2, 5.2, 16.5 - 3.6, 16.5 + 3.6, xb - c1]
        for u, v in zip(cut[::2], cut[1::2]):
            a, b = ((u, z), (v, z)) if t > 0 else ((v, z), (u, z))
            H.gallery(a, b, Y, W, e, r, out="pillars", back="wall", step=2.5, rib=1.2)
    for (za, zb, x, t) in ((GZ[0], GZ[1], x1, 1), (GZ[0], GZ[1], x0, -1)):
        cut = [za + c0, -13 - 3.6, -13 + 3.6, 1.85 - 5 if t > 0 else 4.55 - 5, 1.85 + 5 if t > 0 else 4.55 + 5, 22.5 - 3.6, 22.5 + 3.6, zb - c1]
        for u, v in zip(cut[::2], cut[1::2]):
            a, b = ((x, v), (x, u)) if t > 0 else ((x, u), (x, v))
            H.gallery(a, b, Y, W, e, r, out="pillars", back="wall", step=2.5, rib=1.2)
    T = [(x, z, 5.4, 3.0, 21.5, 0.0) for x in GX for z in GZ]
    T += [(x, z, 3.7, 2.8, 20.5, 0.0) for x in GX for z in (-13.0, 22.5)] + [(x, z, 3.7, 2.8, 20.5, 0.0) for z in GZ for x in (-15.0, 16.5)]
    G4 = [(90, GX[1], 1.85), (270, GX[0], 4.55), (180, -1.1, GZ[0]), (0, 0.0, GZ[1])]
    for i, (x, z, l, w, top, _) in enumerate(T):
        y = H.pavilion(x, z, Y, l, w, e + 0.3, r + 0.3, step=1.1)
        H.face_tower(x, z, y - 1.8, top + H.RNG.uniform(-0.9, 0.9), w * 1.06, hue(40 + i), fine=1, body=0.0, tiers=3, turn=H.RNG.uniform(-1.5, 1.5))
    for i, (a, x, z) in enumerate(G4):
        y = H.pavilion(x, z, Y, [5.0, 5.2, 4.6, 5.2], 3.3, e + 0.8, r + 0.9, arms=(a, a + 90, a + 180, a + 270), porch=[2.2, 0, 0, 0], step=1.5)
        H.face_tower(x, z, y - 2.0, 23.5, 3.4, hue(60 + i), fine=1, body=0.0, tiers=3)
        H.steps(a, x, z, F_O - 0.4, F_I, 7.9, 3.4, 3.4)
        with at(a, x, z):
            for s in (-1, 1):
                H.lion(s * 2.6, 10.6, F_O + 0.3, 0, 1.0)


def upper_terrace():
    H.plinth(UPPER, F_I, F_U, prof=H.PLINTH, top=H.LIGHT * 0.84, k=0.9)
    for a, cx, cz in ((90, 16.4, 20.0), (270, -15.5, 21.0), (90, 13.5, -12.8), (270, -15.9, -10.5)):
        H.steps(a, cx, cz, F_I, F_U, 0.6, 3.6, 2.3)
    T = [((17.3, 1.0), 3.3, 26.0), ((-18.7, 0.0), 3.4, 26.0), ((0.5, -18.6), 3.3, 26.0), ((0.1, 17.8), 3.4, 26.5),
         ((0.4, 28.7), 3.3, 25.0), ((10.2, 17.0), 2.5, 22.5), ((-9.9, 19.1), 2.5, 22.5), ((12.5, -11.5), 2.6, 23.0), ((-12.5, -11.0), 2.6, 23.0), ((12.6, 9.2), 2.5, 22.0), ((-12.6, 9.4), 2.5, 22.0),
         ((7.0, 34.5), 2.5, 21.0), ((-7.0, 34.5), 2.5, 21.0)]
    for p, q in (((20.4, 1.2), (29.2, 1.8)), ((-22.0, 0.5), (-27.4, 4.5)), ((0.6, -21.7), (-1.0, -25.6)), ((0.2, 21.0), (0.3, 25.6)), ((0.4, 31.8), (0.1, 38.6)), ((9.8, 28.8), (3.6, 28.8)), ((-9.8, 28.8), (-3.6, 28.8))):
        L = math.dist(p, q)
        d = ((q[0] - p[0]) / L, (q[1] - p[1]) / L)
        o = (-d[1] * 1.8, d[0] * 1.8)
        H.gallery((p[0] + o[0], p[1] + o[1]), (q[0] + o[0], q[1] + o[1]), F_U, 3.6, F_U + 3.1, F_U + 5.0, out="windows", back="windows", step=2.2, rib=1.0)
    for i, ((x, z), w, top) in enumerate(T):
        H.face_tower(x, z, F_U, top, w, hue(80 + i), fine=1 if math.hypot(x, z - 4) > 15 else 0, body=0.30, tiers=3, turn=H.RNG.uniform(-2, 2))


def central_tower():
    """The round central mass: its ring of radiating chapels, ribbed tiers, the great faces and the broken summit at 43 m."""
    c = H.STONE * 0.5 + WARM * 0.5

    def gear(r, k=0.9, n=16):
        t = np.repeat(np.arange(n), 4) + np.tile((-0.30, -0.22, 0.22, 0.30), n)
        a = 2 * math.pi * t / n
        q = r * np.tile((k, 1.0, 1.0, k), n) * H.RNG.uniform(0.985, 1.01, 4 * n)
        return np.stack([q * np.cos(a), q * np.sin(a)], 1)
    y0 = F_U
    H.skin(H.MAT, [(gear(11.2, 0.97), y0), (gear(11.2, 0.97), y0 + 0.9), (gear(10.2), y0 + 1.1), (gear(10.0), y0 + 7.2), (gear(10.8), y0 + 8.0), (gear(10.8), y0 + 8.6), (gear(9.3), y0 + 8.9),
                   (gear(9.1), y0 + 11.2), (gear(9.8), y0 + 11.9), (gear(8.2), y0 + 12.3), (gear(8.0), y0 + 14.6), (gear(8.7), y0 + 15.3), (gear(7.0), y0 + 15.7)],
           [c * k for k in (0.95, 1, 0.85, 1.05, 1, 0.95, 0.82, 1.08, 1, 0.82, 1.08, 1)], c, jit=0.12)
    for k in range(8):                                                        # the radiating chapels, with doors and pediments one over the other
        with at(45 * k + 11, 0, 0):
            big = k % 2 == 0
            H.arm(0, 0, 0, y0, 9.0, 12.6 if big else 11.9, 2.2, y0 + 4.6, y0 + 6.8, c, windows=False, crest=False)
            H.pediment(2.3, y0 + 7.6, 3.0, 10.9, c); H.pediment(1.8, y0 + 11.6, 2.5, 9.7, c)
            with at(0, 0, 0):
                H.window(0, 1.2, 1.9, y0 + 8.9, 9.3, c)
    for k in range(16):
        a = 2 * math.pi * k / 16
        for r, y, h in ((10.5, y0 + 8.6, 2.2), (9.5, y0 + 11.9, 2.1), (8.4, y0 + 15.3, 1.9)):
            if H.RNG.random() < 0.8:
                H.antefix(H.MAT, r * math.cos(a), y, r * math.sin(a), math.cos(a), math.sin(a), 0.65, h * H.RNG.uniform(0.7, 1.1), c * 1.05)
    yf, hf = y0 + 15.2, 7.0
    H.skin(H.MAT, [(H.star(5.9, a=0.7, m=0.86), yf), (H.star(5.7, a=0.7, m=0.86), yf + 0.8 * hf), (H.star(6.2, a=0.66, m=0.84), yf + 0.86 * hf), (H.star(5.9, a=0.6, m=0.82), yf + hf)], [c * 0.9, c * 1.06, c], c)
    for d in range(4):
        with at(90 * d, 0, 0, yf + 0.3):
            with at(0, 0, 5.2):
                H.face(7.8, 0.93 * hf, c, 1)
        with at(90 * d + 45, 0, 0, y0 + 11.9):                                   # smaller towers on the diagonals
            H.prasat(0, 8.6, 0, 8.4, 2.1, 3, c=c, worn=0.06, peds=False)
    H.prasat(0, 0, yf + hf, TOP_C, 5.5, 5, prof=lambda t: (1 - t ** 1.6) ** 0.62, c=c, a=0.5, m=0.78, worn=0.07)


def east_terrace():
    h, xc = 1.8, 4.0
    ring = [(xc - 7.5, 98.3), (xc + 7.5, 98.3), (xc + 7.5, 128), (xc + 12, 128), (xc + 12, 144), (xc + 4.2, 144), (xc + 4.2, 151.2), (xc - 4.2, 151.2), (xc - 4.2, 144), (xc - 12, 144), (xc - 12, 128), (xc - 7.5, 128)]
    H.plinth(ring, 0, h, prof=H.PLINTH, top=H.LIGHT * 0.95, k=0.8)
    H.plinth([(xc - 4.5, 83.6), (xc + 4.5, 83.6), (xc + 4.5, 98.5), (xc - 4.5, 98.5)], 0, 0.9, top=H.LIGHT * 0.9, k=0.5)
    H.steps(180, xc, 98.3, 0.9, h, 0.5, 1.6, 6.0, cheek=False)
    H.steps(0, xc, 151.2, 0, h, 0.6, 2.8, 6.0)
    for s in (-1, 1):
        H.steps(90 * s, xc + s * 12, 136.0, 0, h, 0.6, 2.8, 5.0)
        H.naga([(xc + s * 7.0, 99.0), (xc + s * 7.0, 128.6), (xc + s * 11.5, 128.6)], h, heads=(True, True), step=3.0, size=1.9)
        H.naga([(xc + s * 11.5, 143.4), (xc + s * 3.8, 143.4), (xc + s * 3.8, 150.6)], h, heads=(True, True), step=3.0, size=1.9)
        H.lion(xc + s * 2.9, 150.6, h, 0, 1.3); H.lion(xc + s * 11.3, 139.6, h, 90 * s, 1.2); H.lion(xc + s * 11.3, 132.4, h, 90 * s, 1.2); H.lion(xc + s * 3.4, 99.2, h, 180, 1.2)


def life():
    R = np.random.default_rng(12)
    for _ in range(14):
        O.visitor(4 + R.uniform(-5, 5), 1.8, R.uniform(100, 148), R)
    for _ in range(16):
        x, z = R.uniform(-70, 76), R.choice([-68, 79]) + R.uniform(-4, 5)
        O.visitor(x, 0.06, z, R)
    for _ in range(10):
        a = R.uniform(0, 6.28)
        O.visitor(13.6 * math.cos(a), F_U, 13.6 * math.sin(a), R)
    for i, (x, z, h, r) in enumerate(((-72, 86, 20, 9), (77, 84, 23, 10), (78, -70, 21, 9), (-70, -72, 24, 11), (76, 30, 15, 7), (-73, 30, 14, 6))):
        H.jungle(x, z, 0, h, r, 70 + i, n=5, leaves=6)


def main():
    outer_gallery(); outer_pavilions(); libraries(); inner_gallery(); upper_terrace(); central_tower(); east_terrace()
    H.lichen(0.66, dark=(0.17, 0.17, 0.15), moss=(0.36, 0.38, 0.25), moss_k=0.22)
    ground(); life()
    A.save(QID, FOOTPRINT, vary=0.1, freq=0.05, join={"tela": "madera", "mamposteria": "sillares"})


if __name__ == "__main__":
    main()
