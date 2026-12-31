"""
Madrid-Barajas Airport, Terminal 4 (T4) — processor, pier and forecourt canopy, built by code.

Filed under the airport (Q166276): the building's own item, Q63229912, has no Wikipedia article.
Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Richard Rogers Partnership and Estudio Lamela, opened 2006. Protected. The satellite T4S, the control towers
and the car parks are not included.

Measurements (see meta.json for the sources):
- OpenStreetMap way 8031397: the outline, 1,190 × 377 m; aligned with true north.
- IGN lidar surface: every bay of the roof is a double wave: 19 m at the eaves and 18.5 m along the light lines, two crests
  at 26 m, 18 m apart, and a dip to 23 m between them.
- PNOA orthophoto: wings 9 m wide, a round light on each crest of each wing, a big oval one on every light line
  (z = −27, 45.5, 118), the last four at both ends open; tips on the joints between wings and a scallop between them.
- Photographs (Wikimedia Commons): one Y-shaped prop every two wings, its arms reaching the tips; the colour runs from blue in
  the north through yellow to red in the south (Aena); bamboo underside; leaning glass front with horizontal lines.

Axes (docs/MODEL_SPEC.md): +Y up, +Z faces west (270°, the forecourt), +X points south. Origin at the centroid of the
outline, y = 0 the apron; the forecourt road lies 4.7 m lower.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, at, bx, deck, limb, mesh, rect, save, side, sides  # noqa: E402
from meshkit import Mesh, offset  # noqa: E402

OUTLINE = [(141.9, 187.7), (140.0, 119.2), (194.5, 119.2), (192.9, -27.8), (274.8, -27.5), (275.1, -8.6), (268.0, -8.6), (267.9, -5.0), (286.8, -5.1), (286.8, -8.6), (279.3, -8.6), (279.3, -27.5), (304.9, -27.5), (305.2, -8.8), (297.9, -8.8), (297.9, -5.1), (316.6, -5.2), (316.6, -8.8), (309.3, -8.9), (309.1, -27.5), (350.1, -27.5), (350.2, -9.0), (342.8, -9.1), (342.8, -5.5), (361.5, -5.4), (361.5, -9.0), (354.4, -9.0), (354.2, -27.5), (392.0, -27.5), (392.2, -9.2), (384.9, -9.1), (385.0, -5.4), (403.6, -5.6), (403.6, -9.2), (396.3, -9.2), (396.4, -27.5), (439.8, -27.5), (440.0, -9.2), (432.8, -9.2), (432.9, -5.8), (451.4, -5.9), (451.4, -9.3), (444.4, -9.2), (444.2, -27.5), (481.8, -27.5), (482.1, -9.6), (474.8, -9.5), (474.8, -5.9), (493.8, -6.0), (493.6, -9.7), (486.4, -9.7), (486.4, -27.5), (526.9, -27.5), (527.0, -9.7), (519.9, -9.6), (519.8, -6.1), (538.8, -6.3), (538.8, -9.7), (531.2, -9.8), (531.2, -27.5), (568.8, -27.5), (569.0, -9.8), (561.9, -9.8), (561.8, -6.2), (580.5, -6.3), (580.5, -9.9), (573.6, -9.8), (573.3, -27.5), (589.7, -27.5), (589.7, -94.6), (534.0, -94.6), (534.0, -115.4), (541.2, -115.3), (541.2, -118.8), (522.4, -118.8), (522.4, -115.6), (529.6, -115.5), (529.4, -94.6), (417.0, -94.6), (417.0, -115.1), (424.1, -115.1), (424.0, -118.7), (405.4, -118.7), (405.3, -115.1), (412.2, -115.2), (412.2, -94.6), (360.3, -94.6), (360.1, -114.6), (367.5, -114.8), (367.4, -118.6), (348.4, -118.6), (348.4, -114.7), (355.5, -114.6), (355.6, -94.6), (314.9, -94.6), (314.9, -114.7), (322.3, -114.7), (322.3, -118.5), (303.4, -118.5), (303.4, -114.7), (310.5, -114.7), (310.5, -94.6), (234.2, -94.6), (234.0, -114.3), (241.2, -114.4), (241.3, -117.9), (222.4, -117.7), (222.4, -114.3), (229.6, -114.3), (229.6, -94.6), (176.9, -94.6), (177.1, -114.0), (184.2, -114.1), (184.3, -117.7), (165.5, -117.5), (165.5, -113.9), (172.5, -113.9), (172.7, -94.6), (135.3, -94.6), (134.9, -113.9), (142.4, -114.0), (142.5, -117.4), (123.5, -117.2), (123.5, -113.8), (130.6, -113.8), (130.7, -94.6), (90.1, -94.6), (90.1, -113.7), (97.6, -113.8), (97.5, -117.4), (78.4, -117.2), (78.5, -113.7), (85.6, -113.6), (85.7, -94.6), (48.1, -94.6), (48.0, -113.3), (50.2, -113.5), (55.0, -113.4), (55.0, -117.0), (36.3, -116.9), (36.4, -113.3), (43.5, -113.3), (43.5, -94.6), (-38.8, -94.6), (-39.0, -112.8), (-31.7, -112.9), (-31.7, -116.3), (-50.6, -116.2), (-50.6, -112.9), (-43.3, -112.9), (-43.3, -94.6), (-75.0, -94.6), (-75.1, -112.8), (-67.6, -112.8), (-67.6, -116.2), (-86.6, -116.1), (-86.4, -112.7), (-79.4, -112.8), (-79.4, -94.6), (-116.7, -94.6), (-117.1, -112.6), (-109.9, -112.7), (-109.9, -116.1), (-128.7, -116.1), (-128.7, -112.8), (-121.4, -112.7), (-121.4, -94.6), (-161.8, -94.6), (-162.1, -112.3), (-154.7, -112.5), (-154.7, -116.0), (-173.7, -116.0), (-173.7, -112.4), (-166.4, -112.3), (-166.3, -94.6), (-204.0, -94.6), (-204.0, -112.1), (-196.7, -112.3), (-196.6, -115.9), (-215.6, -115.9), (-215.5, -112.2), (-208.3, -112.2), (-208.5, -94.6), (-276.0, -94.6), (-276.1, -111.9), (-268.7, -111.9), (-268.7, -115.7), (-287.7, -115.7), (-287.7, -111.9), (-280.4, -111.9), (-280.4, -94.6), (-312.1, -94.6), (-312.2, -111.7), (-304.7, -111.8), (-304.8, -115.2), (-323.6, -115.2), (-323.6, -111.7), (-316.3, -111.7), (-316.3, -94.6), (-363.1, -94.6), (-363.1, -111.7), (-355.8, -111.7), (-355.7, -115.0), (-374.5, -114.7), (-374.4, -111.5), (-367.3, -111.6), (-367.1, -94.6), (-423.0, -94.7), (-423.1, -111.3), (-415.6, -111.4), (-415.6, -114.8), (-434.5, -114.7), (-434.5, -111.4), (-427.5, -111.3), (-427.4, -94.7), (-489.2, -94.7), (-488.9, -110.9), (-481.9, -111.0), (-481.9, -114.5), (-500.6, -114.4), (-500.7, -111.1), (-493.4, -111.0), (-493.4, -94.7), (-528.1, -94.7), (-528.1, -110.9), (-520.4, -110.8), (-520.4, -114.6), (-539.6, -114.4), (-539.5, -110.8), (-532.4, -110.8), (-532.3, -94.7), (-578.1, -94.7), (-578.1, -84.1), (-591.7, -84.3), (-592.4, -188.2), (-599.8, -188.2), (-599.4, -76.5), (-593.6, -76.7), (-593.7, -80.2), (-578.1, -80.0), (-578.1, -35.1), (-593.5, -35.1), (-593.5, -39.1), (-599.3, -39.2), (-599.2, 12.0), (-591.3, 11.9), (-591.6, -31.1), (-578.1, -30.9), (-578.1, -23.0), (-270.3, -23.0), (-178.4, -24.3), (-178.2, 117.8), (-123.4, 117.5), (-122.9, 188.7)]
BODY = [(-578.1, -94.7), (589.7, -94.6), (589.7, -27.5), (193.7, -27.6), (194.5, 119.0), (141.0, 119.0), (141.0, 126.0),
        (-123.2, 126.0), (-123.2, 118.0), (-178.2, 118.0), (-178.4, -24.3), (-578.1, -23.0)]
ALU = np.array((0.84, 0.835, 0.82))
BAM = np.array((0.60, 0.35, 0.20))
GL = np.array((0.30, 0.345, 0.37))
SKY = np.array((0.24, 0.32, 0.36))
CON = np.array((0.66, 0.645, 0.61))
PAVE = np.array((0.60, 0.59, 0.57))
DK = np.array((0.13, 0.13, 0.14))
RB = [(0.0, (0.12, 0.26, 0.60)), (0.18, (0.10, 0.45, 0.62)), (0.36, (0.22, 0.52, 0.28)), (0.50, (0.88, 0.70, 0.10)),
      (0.68, (0.86, 0.47, 0.10)), (0.84, (0.80, 0.27, 0.10)), (1.0, (0.66, 0.12, 0.10))]
X0, X1 = -578.1, 589.7
# half of the double wave: distance from the middle of the bay, height of the roof
PRF = [(0, 23.0), (5, 24.6), (9.0, 26.1), (13, 24.7), (17.5, 22.0), (22, 19.6), (26.5, 18.6), (36, 18.8)]
rng = np.random.default_rng(2006)


def rainbow(x):
    t = (x - X0) / (X1 - X0)
    return np.array([np.interp(t, [a for a, _ in RB], [c[i] for _, c in RB]) for i in range(3)])


def crest(d):
    return np.interp(np.abs(d), [a for a, _ in PRF], [b for _, b in PRF])


def grid(P, C, up):
    """Faces of a grid of points (i, j, 3) with one colour per point."""
    n, m = P.shape[:2]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    a = (i * m + j).ravel()
    F = np.concatenate([np.stack([a, a + 1, a + m + 1], 1), np.stack([a, a + m + 1, a + m], 1)])
    V = P.reshape(-1, 3)
    ny = np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])[1]
    return Mesh(V, F if (ny > 0) == up else F[:, ::-1], np.broadcast_to(C, P.shape).reshape(-1, 3).copy())


def bay(x0, x1, z0, z1, e0, e1, zc, ends=(True, True)):
    """A row of wings from z0 to z1, waves centred on zc. e0, e1: True where the edge is an eaves with tips."""
    n = round((x1 - x0) / 9.0)
    w = (x1 - x0) / n
    zs = np.array(sorted([z0, z1] + [zc + s * d for d, _ in PRF[1:-1] for s in (-1, 1)] + [zc]))
    zs = zs[(zs >= z0) & (zs <= z1)]
    vt, vb = np.linspace(0, 1, 5), np.linspace(0, 1, 3)
    for k in range(n):
        xa = x0 + k * w
        tone = ALU * rng.uniform(0.95, 1.03)
        for vs, top in ((vt, True), (vb, False)):
            Z, Vv = np.meshgrid(zs, vs, indexing="ij")
            b = np.sin(np.pi * Vv)
            Y = crest(Z - zc) + (1.0 * b if top else 0)
            back = np.zeros_like(Z)
            for z, e, s in ((z0, e0, 1), (z1, e1, -1)):
                if e:                                                # the scallop between two tips
                    back += s * 4.2 * b * np.clip(1 - np.abs(Z - z) / 14, 0, 1)
            if not top:
                din = np.minimum(np.where(e0, Z - z0, 14), np.where(e1, z1 - Z, 14))
                Y = Y - 0.45 - 1.9 * np.clip(din / 14, 0, 1) - 1.0 * b * np.clip(0.25 + din / 14, 0, 1)
            P = np.stack([xa + Vv * w, Y, Z + back], -1)
            c = tone * np.where((Vv < 0.01) | (Vv > 0.99), 0.80, 1.0)[..., None] if top else BAM * np.where(b > 0.5, 1.08, 0.8)[..., None]
            mesh("steel" if top else "madera", grid(P, c, top))
            if top:
                PT = P
            else:
                PB = P
        for i, e, s in ((0, e0, -1), (-1, e1, 1)):                   # the edge of the eaves
            if e:
                t, bt = PT[i][::2], PB[i]
                for j in range(2):
                    add("steel", [bt[j], bt[j + 1], t[j + 1], t[j]], ALU * 1.02, (0, 0, s))
                    add("steel", [t[j], PT[i][2 * j + 1], t[j + 1]], ALU * 0.9, (0, -0.2, s))
        for hit, j, s in ((k == 0 and ends[0], 0, -1), (k == n - 1 and ends[1], -1, 1)):
            if hit:
                for i in range(len(zs) - 1):
                    add("steel", [PB[i, j], PB[i + 1, j], PT[i + 1, j], PT[i, j]], ALU * 0.85, (s, 0, 0))
        for d in (-9.0, 9.0):                                        # round lights on the crests
            lens(xa + w / 2, zc + d, 2.2, 2.6, lambda x, z: crest(z - zc) + math.sin(math.pi * (x - xa) / w), 10, SKY)
    return n, w


def lens(cx, cz, rx, rz, f, seg, c):
    """A roof light lying on the surface f, with its rim."""
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    R = [(cx + rx * math.cos(t), f(cx + rx * math.cos(t), cz + rz * math.sin(t)) + 0.22, cz + rz * math.sin(t)) for t in a]
    m = (cx, f(cx, cz) + 0.42, cz)
    for p, q in zip(R, R[1:] + R[:1]):
        add("glass", [m, p, q], c, (0, 1, 0))


def yprop(x, z, s, zc, w, foot, x0, x1):
    """A Y prop in the middle of a wing: twin trunk and two arms to the tips. s: outwards."""
    c = rainbow(x)
    zi = z - s * 5.0
    for e in (-1, 1):
        limb("metal", (x + e * 0.38, foot, zi - s * 1.6), (x + e * 0.38, 9.4, zi), 0.30, 0.30, c, 4)
        limb("metal", (x + e * 0.38, 9.4, zi), (x + e * 1.5, 11.4, zi + s * 0.7), 0.34, 0.34, c, 4)
        limb("metal", (x + e * 1.5, 11.4, zi + s * 0.7), (x + e * w / 2, 18.3, z - s * 0.7), 0.34, 0.24, c, 4)
    zz = zi + s * 0.1
    add("metal", [(x - 0.5, 9.2, zz), (x + 0.5, 9.2, zz), (x + 1.4, 11.2, zz + s * 0.6), (x - 1.4, 11.2, zz + s * 0.6)], c * 1.05, (0, 0, s))


# ── The roof ───────────────────────────────────────────────────────────────────────────────────────────────────────
ZA, ZB, ZC, ZD, ZE = -95.0, -27.0, 45.5, 118.0, 188.7
B = [(X0, -178.3, ZA, -23.4, True, True, -61.5, (True, False)), (-178.3, 194.0, ZA, ZB, True, False, -61.5, (False, False)),
     (194.0, X1, ZA, -27.5, True, True, -61.5, (False, True)), (-178.3, 194.0, ZB, ZC, False, False, 9.0, (True, True)),
     (-178.3, 194.0, ZC, ZD, False, False, 81.0, (True, True)), (-123.2, 141.0, ZD, ZE, False, True, 152.5, (True, True))]
for x0, x1, z0, z1, e0, e1, zc, ends in B:
    n, w = bay(x0, x1, z0, z1, e0, e1, zc, ends)
    for z, e, s in ((z0, e0, -1), (z1, e1, 1)):
        if e:
            for k in range(0, n, 2):
                yprop(x0 + (k + 0.5) * w, z, s, zc, w, -4.8 if z1 == ZE else 0.0, x0, x1)
# the eaves of the processor beside the forecourt canopy: tips only
for zl, x0, x1, opened in ((ZB, -178.3, 194.0, 4), (ZC, -178.3, 194.0, 4), (ZD, -123.2, 141.0, 1)):
    n = round((x1 - x0) / 9.0)
    w = (x1 - x0) / n
    for k in range(n):
        xa = x0 + k * w
        c = DK if k < opened or k >= n - opened else SKY * (1.06 if k % 2 else 0.96)
        lens(xa + w / 2, zl, 3.9, 6.3, lambda x, z: 18.75 + math.sin(math.pi * (x - xa) / w), 14, c)

# ── The glazed building under it ───────────────────────────────────────────────────────────────────────────────────
LV = [(0.0, 4.3, 9.6, 9.6, CON * 0.9, "hormigon"), (4.3, 5.0, 9.4, 9.4, ALU * 0.85, "steel"), (5.0, 8.2, 9.2, 8.9, GL * 0.75, "glass"),
      (8.2, 8.8, 8.8, 8.8, ALU * 0.85, "steel"), (8.8, 13.0, 8.7, 8.3, GL, "glass"), (13.0, 13.2, 8.2, 8.2, ALU * 0.7, "steel"),
      (13.2, 17.6, 8.2, 7.8, GL * 1.08, "glass")]
for y0, y1, d0, d1, c, mat in LV:
    for a, b, L in sides(offset(BODY, -d0)):
        m = max(1, round(L / 36)) if mat == "glass" else 1
        with side(a, b):
            for i in range(m):
                u0, u1 = -L / 2 + L * i / m, -L / 2 + L * (i + 1) / m
                add(mat, [(u0, y0, 0), (u1, y0, 0), (u1, y1, d0 - d1), (u0, y1, d0 - d1)], c * rng.uniform(0.95, 1.06), (0, 0, 1))
            if y0 == 0.0:
                for u in np.arange(-L / 2 + 6, L / 2 - 5, 12.0):     # doors and bays of the ground floor
                    rect("hierro", u - 2.2, u + 2.2, 0.3, 3.6, DK, 0.05)
# the glass goes on up to the waves on the walls that run across them
for a, b, L in sides(offset(BODY, -7.8)):
    if abs(a[0] - b[0]) > 3 or L < 20:
        continue
    n = max(2, round(L / 4.5))
    for i in range(n):
        p, q = [np.array(a) + (np.array(b) - a) * t for t in (i / n, (i + 1) / n)]
        h = [max(17.65, float(crest(min(abs(z - zc) for zc in (-61.5, 9.0, 81.0, 152.5)))) - 1.4) for z in (p[1], q[1])]
        add("glass", [(p[0], 17.6, p[1]), (q[0], 17.6, q[1]), (q[0], h[1], q[1]), (p[0], h[0], p[1])], GL * 1.05, (1 if a[0] > 0 else -1, 0, 0))
# ── The floor: apron slab, the forecourt road level with it and the lower road ─────────────────────────────────────
LOW = 166.0
ring = [(x, min(z, LOW)) for x, z in OUTLINE]
deck("suelo", ring, 0.05, PAVE)
for a, b, L in sides(ring):
    with side(a, b):
        rect("hormigon", -L / 2, L / 2, -7.0 if min(a[1], b[1]) > 100 else -1.5, 0.05, CON)
deck("suelo", [(-122.9, LOW), (141.6, LOW), (141.9, ZE - 1), (-122.9, ZE - 1)], -4.65, PAVE * 0.9)
bx("hormigon", -122.9, 141.8, 0.0, 1.0, LOW - 0.3, LOW, CON * 1.1, "ZzYxX")
for a, b in (((-122.9, LOW), (-122.9, ZE - 1)), ((141.8, LOW), (141.8, ZE - 1)), ((-122.9, ZE - 1), (141.8, ZE - 1))):
    v = (0, 0, 1) if a[1] == b[1] else (np.sign(a[0]), 0, 0)
    add("hormigon", [(a[0], -7, a[1]), (b[0], -7, b[1]), (b[0], -4.65, b[1]), (a[0], -4.65, a[1])], CON, v)


# ── The fixed glass bridges ────────────────────────────────────────────────────────────────────────────────────────
def corridor(x0, x1, z0, z1):
    x0, x1 = sorted((x0, x1)); z0, z1 = sorted((z0, z1))
    bx("glass", x0, x1, 4.4, 7.6, z0, z1, GL * 0.95, "xXzZ")
    bx("steel", x0 - 0.15, x1 + 0.15, 7.6, 8.0, z0 - 0.15, z1 + 0.15, ALU * 0.95, "xXzZY")
    bx("steel", x0 - 0.1, x1 + 0.1, 4.0, 4.4, z0 - 0.1, z1 + 0.1, ALU * 0.75, "xXzZy")


def legs(P):
    for x, z in P:
        bx("steel", x - 0.35, x + 0.35, 0, 4.0, z - 0.35, z + 0.35, ALU * 0.6, "xXzZ")


cur, groups = [], []
for x, z in OUTLINE + OUTLINE[:1]:
    sd = 1 if z > -27.4 and x > 200 else -1 if x > X0 + 0.5 and z < -94.8 else 0
    if sd:
        cur.append((x, z, sd))
    elif cur:
        groups.append(cur); cur = []
for g in groups:
    sd = g[0][2]
    xs, zs = [p[0] for p in g], [p[1] for p in g]
    face, far = (-27.5, max(zs)) if sd > 0 else (-94.6, min(zs))
    sx0, sx1 = sorted((g[0][0], g[-1][0]))
    head = far - sd * 3.6
    corridor(sx0, sx1, face - sd * 8.6, head)
    corridor(min(xs), max(xs), head, far)
    legs([(min(xs) + 1.5, (head + far) / 2), (max(xs) - 1.5, (head + far) / 2), ((sx0 + sx1) / 2, (face + head) / 2)])
for q in ((-599.8, -591.7, -188.2, -76.6), (-599.3, -591.4, -39.1, 12.0), (-593.7, X0 + 8, -80.2, -76.7), (-593.5, X0 + 8, -39.1, -35.1)):
    corridor(*q)
legs([(-595.6, z) for z in np.arange(-180.0, 12.0, 14.0) if not -76 < z < -40])
save("Q166276", vary=0.05, freq=0.02, look={"steel": {"metallic": 0.1, "roughness": 0.55}, "glass": {"roughness": 0.25}})
