"""
Puerta de Elvira (Q2452989), Granada — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Bab Ilbira, the main gate of Muslim Granada, on the road to Madinat Ilbira. Built by the Zirids in
the 11th century in the city wall, made into an independent fortress in the 14th century (Yusuf I) with towers,
barbicans and inner gates; the barbicans were pulled down in 1612. What stands today: the Nasrid outer horseshoe
arch, of sandstone voussoirs with an archivolt and chamfered jambs, in a tall flat front of rammed earth (tapial)
crowned with merlons, flanked by two tapial towers, and the stretch of wall on the north side whose wall-walk is
carried by three tall brick arches. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 197145021 (barrier=city_wall, the gate block with its north wing) and way 877866023 (building:part
  «Puerta de Elvira», the arch: 6.2 m across and 3.0 m deep). The front faces the Plaza del Triunfo to the west: its
  line runs at 1.8° (19.6 m long: the north tower 8.3 m, the arch 6.2 m, the south block 5.1 m), so it faces 271.8°.
  The north tower goes back 10.4 m, the south block 5.5 m; the wing runs east 12 m behind the tower, 3.3 m thick,
  and ends in a second tower 4.8 × 5.5 m. The PNOA orthophoto shows the same plan, the merlons and the wall-walk.
- Heights measured on «Granada Puerta de Elvira 2025.jpg» and «Vista frontal de la Puerta de Elvira.jpg»
  (near-frontal, scaled by the 19.6 m of the front, ±7 %): wall head 14.3 m, merlons to 15.5 m (13 across the front);
  the horseshoe arch 5.0 m wide between the jambs, springing at about 6 m, crown 9.7 m, the archivolt to 10.4 m.
- From «Vista desde lejos de la Puerta de Elvira desde atrás.jpg» (the city side): the arch set back between the
  tower and the south block, a lower round inner arch, the wing a little lower than the tower, the second tower.

Axes (docs/MODEL_SPEC.md): +Y up, the front faces +Z (271.8°, west), +X to the south; origin on the ground in the
middle of the arch passage (the centroid of way 877866023).

    python model_sources/Q2452989_puerta_de_elvira.py   -> models/Q2452989/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, triangulate, fbm, write_glb  # noqa: E402

TAPIAL = np.array((0.84, 0.57, 0.35))     # rammed earth with its lime render, orange-ochre
TAPIAL_D = np.array((0.70, 0.50, 0.35))   # the weathered faces behind
BRICK = np.array((0.62, 0.38, 0.25))
SAND = np.array((0.80, 0.71, 0.55))       # sandstone voussoirs and jambs
DARK = np.array((0.16, 0.13, 0.11))
PAVING = np.array((0.55, 0.52, 0.48))
WALK = np.array((0.66, 0.58, 0.48))       # the wall-walks and tower tops (earth and mortar)
FOUND = -3.0

ZF = 1.48                                 # the front (west) face
H = 14.3                                  # wall head of the front, the arch and the towers
MER_H = 1.2


def tint(c, v, seed, amp=0.12, freq=0.35):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.12):
    m.c = tint(c, m.v, seed, amp)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def prism_xy(poly, z0, z1, c):
    """A prism from an outline drawn in the (x, y) plane (an elevation), from z0 to z1."""
    pts, tris = triangulate([(x, y) for x, y in poly])
    n = len(pts)
    ring = [tuple(p) for p in pts]
    area = sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n))
    side = []
    for i in range(n):
        j = (i + 1) % n
        (xa, ya), (xb, yb) = ring[i], ring[j]
        q = [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]
        f = [(0, 1, 2), (0, 2, 3)] if area > 0 else [(0, 2, 1), (0, 3, 2)]
        side.append(Mesh(q, f, c))
    cap0 = Mesh([(x, y, z0) for x, y in pts], tris if area > 0 else tris[:, ::-1], c)
    cap1 = Mesh([(x, y, z1) for x, y in pts], tris[:, ::-1] if area > 0 else tris, c)
    return merge(side + [cap0, cap1])


def prism_zy(poly, x0, x1, c):
    """The same, drawn in the (z, y) plane and extruded along x."""
    m = prism_xy(poly, -x1, -x0, c)
    v = m.v.copy()
    m.v = np.stack([-v[:, 2], v[:, 1], v[:, 0]], 1)
    m.f = m.f[:, ::-1]
    return m


def horseshoe(w, ys, R, yc, n=20):
    """Horseshoe arch: jambs w apart up to the circle of radius R centred at yc (R > w/2), from bottom-left round
    to bottom-right."""
    a = w / 2
    t0 = math.acos(a / R)
    # the arc runs from the left jamb (angle π + t0 below the centre) over the top to the right one (−t0)
    ang = np.linspace(math.pi + t0, -t0, n + 1)
    arc = [(R * math.cos(t), yc + R * math.sin(t)) for t in ang]
    ys_j = yc - R * math.sin(t0)
    return [(-a, ys)] + [(-a, ys_j)] + arc[1:-1] + [(a, ys_j), (a, ys)]


def round_arch(w, ys, n=14):
    a = w / 2
    return [(-a, 0.0), (-a, ys)] + [(a * math.cos(t), ys + a * math.sin(t)) for t in np.linspace(math.pi, 0, n + 1)][1:-1] + [(a, ys), (a, 0.0)]


def pierced(x0, x1, y0, y1, z0, z1, hole, c, seed):
    """A block pierced along z by an opening whose outline starts and ends on y = 0 (a U-shaped elevation)."""
    hole = [(x, max(y, 0.0)) for x, y in hole]
    poly = [(x0, y0), (hole[0][0], y0)] + [(x, y) for x, y in hole[1:-1]] + [(hole[-1][0], y0), (x1, y0), (x1, y1), (x0, y1)]
    return paint(prism_xy(poly, z0, z1, c), c, seed)


def merlons(p0, p1, y0, c, w=0.9, h=MER_H, t=0.6, pitch=1.5):
    """Flat-topped merlons along the segment p0 -> p1 (points (x, z)), centred on it."""
    (xa, za), (xb, zb) = p0, p1
    L = math.hypot(xb - xa, zb - za)
    n = max(1, int(round(L / pitch)))
    out = []
    along_x = abs(xb - xa) >= abs(zb - za)
    for k in range(n):
        f = (k + 0.5) / n
        x, z = xa + (xb - xa) * f, za + (zb - za) * f
        if along_x:
            out.append(B(x - w / 2, x + w / 2, y0, y0 + h, z - t / 2, z + t / 2, c))
        else:
            out.append(B(x - t / 2, x + t / 2, y0, y0 + h, z - w / 2, z + w / 2, c))
    return out


def crown(x0, x1, z0, z1, y, c, seed, sides="nsew", walk_c=WALK):
    """Merlons round the top of a rectangular block (x0..x1, z0..z1) and its flat top."""
    out = [B(x0 + 0.05, x1 - 0.05, y - 0.02, y + 0.03, z0 + 0.05, z1 - 0.05, walk_c)]
    m = 0.3
    if "w" in sides:                        # front (+z)
        out += merlons((x0 + 0.1, z1 - m), (x1 - 0.1, z1 - m), y, c)
    if "e" in sides:                        # back (−z)
        out += merlons((x0 + 0.1, z0 + m), (x1 - 0.1, z0 + m), y, c)
    if "n" in sides:                        # −x
        out += merlons((x0 + m, z0 + 0.9), (x0 + m, z1 - 0.9), y, c)
    if "s" in sides:                        # +x
        out += merlons((x1 - m, z0 + 0.9), (x1 - m, z1 - 0.9), y, c)
    return [paint(p, c, seed + i, 0.10) for i, p in enumerate(out)]


def courses(x0, x1, z, s, y0, y1, c, step=1.7, skip=None):
    """Thin dark lines of the tapial boxes (cajones) on a face at z (s = +1 facing +z, −1 facing −z)."""
    out = []
    for y in np.arange(y0 + step, y1 - 0.2, step):
        runs = [(x0, x1)]
        if skip:
            a, b, top = skip
            if y < top:
                runs = [(x0, a), (b, x1)]
        for xa, xb in runs:
            if xb - xa > 0.2:
                out.append(B(xa, xb, y, y + 0.04, *sorted((z, z + s * 0.012)), c))
    return out


def courses_x(z0, z1, x, s, y0, y1, c, step=1.7):
    """The same on a face at x (s = +1 facing +x)."""
    return [B(*sorted((x, x + s * 0.012)), y, y + 0.04, z0, z1, c) for y in np.arange(y0 + step, y1 - 0.2, step)]


# ── The gate ─────────────────────────────────────────────────────────────────
def gate():
    parts = []
    AX0, AX1 = -3.1, 3.1                     # the arch between the north tower and the south block
    ZB = -1.48                               # back face of the arch wall
    # front part: the horseshoe arch (5.0 m between the jambs, circle R 2.75 centred at 7.0 m: springing ~5.9, crown 9.75)
    hs = horseshoe(5.4, 0.0, 2.95, 7.1)
    parts.append(pierced(AX0, AX1, FOUND, H, 0.2, ZF, hs, TAPIAL, 1))
    # back part: the passage widens behind the arch, under a lower round inner arch
    parts.append(pierced(AX0, AX1, FOUND, H, ZB, 0.2, round_arch(5.6, 6.0), TAPIAL_D, 2))
    # the archivolt (sandstone slabs) and the brick rim round the arch on the front, the chamfered stone jambs
    rim_o = horseshoe(6.9, 0.0, 3.65, 7.1)
    rim_i = horseshoe(5.4, 0.0, 2.95, 7.1)
    yj = 7.1 - 2.95 * math.sin(math.acos(2.7 / 2.95))
    ring = [p for p in rim_o if p[1] >= 5.2] + [p for p in rim_i if p[1] >= yj][::-1]
    parts.append(paint(prism_xy(ring, ZF, ZF + 0.14, SAND), SAND, 3, 0.10))
    for s in (-1, 1):
        xa, xb = sorted((s * 2.7, s * 3.05))
        parts.append(paint(B(xa, xb, 0.0, yj, ZF - 0.5, ZF + 0.08, SAND), SAND, 4 + s, 0.08))
    # the voussoir joints, radiating (thin dark lines over the archivolt)
    for t in np.linspace(math.pi + math.acos(3.4 / 3.65) - 0.05, -math.acos(3.4 / 3.65) + 0.05, 25):
        r0, r1 = 2.98, 3.62
        cx, cy = math.cos(t), math.sin(t)
        L = r1 - r0
        m = box(0.035, L, 0.03, SAND * 0.6).T(0, 0, 0)
        m.v[:, 1] += r0
        a = t - math.pi / 2
        ca, sa = math.cos(a), math.sin(a)
        v = m.v.copy()
        m.v = np.stack([v[:, 0] * ca - v[:, 1] * sa, v[:, 0] * sa + v[:, 1] * ca + 7.1, v[:, 2] + ZF + 0.15], 1)
        parts.append(m)
    # alfiz-like band of brick over the arch, and two blind niches of brick patching, as on the front
    parts.append(paint(B(-3.4, 3.4, 11.05, 11.25, ZF, ZF + 0.08, BRICK), BRICK, 6))
    # foundations and paving of the passage
    parts.append(B(-2.8, 2.8, FOUND, 0.0, ZB, ZF, TAPIAL * 0.8))
    parts.append(B(-2.8, 2.8, 0.0, 0.03, ZB - 0.3, ZF + 0.3, PAVING))
    # the doors' rebates: dark slots where the leaves were hung
    for s in (-1, 1):
        parts.append(B(s * 2.8 - 0.1, s * 2.8 + 0.06 * s, 0.0, 5.6, 0.0, 0.2, DARK))
    parts += crown(AX0, AX1, ZB, ZF, H, TAPIAL, 10, sides="")
    parts += courses(AX0, AX1, ZF, 1, 0.0, H, TAPIAL * 0.9, skip=(-3.4, 3.4, 11.0))
    parts += courses(AX0, AX1, ZB, -1, 0.0, H, TAPIAL_D * 0.92, skip=(-2.9, 2.9, 9.0))
    return parts


def blocks():
    parts = []
    # north tower (x −11.43..−3.1, z −8.9..ZF) and south block (x 3.1..8.2, z −4.0..ZF), flush with the arch
    for (x0, x1, z0, z1, seed, sides) in ((-11.43, -3.1, -8.9, ZF, 20, "nwe"), (3.1, 8.2, -4.0, ZF, 30, "swe")):
        parts.append(paint(B(x0, x1, FOUND, H, z0, z1, TAPIAL), TAPIAL, seed))
        parts += crown(x0, x1, z0, z1, H, TAPIAL, seed + 1, sides="")
        parts += courses(x0, x1, ZF, 1, 0.0, H, TAPIAL * 0.9)
        parts += courses(x0, x1, z0, -1, 0.0, H, TAPIAL_D * 0.92)
        xs = x0 if x0 < 0 else x1
        parts += courses_x(z0, z1, xs, -1 if x0 < 0 else 1, 0.0, H, TAPIAL * 0.9)
        # the brick plinth low on the faces (the base of the tapial, restored in brick)
        parts.append(paint(B(x0 - 0.05, x1 + 0.05, 0.0, 1.2, z0 - 0.05, z1 + 0.05, BRICK), BRICK, seed + 2, 0.15))
    # the merlons round the outer edge of the whole front block (towers and arch read as one mass from the square)
    m = 0.3
    runs = [((-11.43 + 0.1, ZF - m), (8.2 - 0.1, ZF - m)),                      # the front, 13 merlons
            ((-11.43 + m, -8.9 + 0.9), (-11.43 + m, ZF - 0.9)),                # north side of the tower
            ((-11.43 + 0.1, -8.9 + m), (-7.0, -8.9 + m)),                      # back of the tower, beside the wing
            ((-3.1 - m, -8.9 + 0.9), (-3.1 - m, -1.48 - 0.3)),                 # the tower over the inner arch
            ((-3.1, -1.48 + m), (3.1, -1.48 + m)),                             # back of the arch
            ((3.1 + m, -4.0 + 0.9), (3.1 + m, -1.48 - 0.3)),
            ((3.1 + 0.1, -4.0 + m), (8.2 - 0.1, -4.0 + m)),                    # back of the south block
            ((8.2 - m, -4.0 + 0.9), (8.2 - m, ZF - 0.9))]                      # south side
    for i, (a, b) in enumerate(runs):
        parts += [paint(q, TAPIAL, 70 + 7 * i + k, 0.10) for k, q in enumerate(merlons(a, b, H, TAPIAL))]
    # patches of brick on the front (repairs of the tapial seen on the photos)
    for (x0, x1, y0, y1) in ((-9.8, -8.0, 9.6, 10.4), (-6.6, -4.4, 10.1, 10.8), (-10.6, -7.2, 7.4, 8.1),
                             (-10.2, -7.6, 4.2, 4.9), (4.6, 6.2, 6.0, 6.7)):
        parts.append(paint(B(x0, x1, y0, y1, ZF, ZF + 0.05, BRICK * 1.05), BRICK, int(x0 * 10) % 97, 0.18))
    # small arrow slits on the tower
    for (x, y) in ((-7.2, 11.6), (-5.0, 7.0)):
        parts.append(B(x - 0.1, x + 0.1, y, y + 0.7, ZF, ZF + 0.03, DARK))
    return parts


def wing():
    """The north wing: a curtain on its outer (north, −x) side and three tall brick arches carrying the wall-walk,
    from the tower back to the second tower."""
    parts = []
    WX0, WX1 = -7.0, -3.7                    # 3.3 m thick
    Z0, Z1 = -21.15, -8.9
    WALK_Y = 10.4
    CUR = -5.7                               # inner face of the curtain
    parts.append(paint(B(WX0, CUR, FOUND, WALK_Y, Z0, Z1, TAPIAL_D), TAPIAL_D, 40))
    # the arches: piers at both ends and two between; brick, open below the wall-walk
    span = (Z1 - Z0)
    piers = [Z0, Z0 + span / 3, Z0 + 2 * span / 3, Z1]
    pw = 1.0
    for k, zc in enumerate(piers):
        za, zb = max(Z0, zc - pw / 2), min(Z1, zc + pw / 2)
        parts.append(paint(B(CUR, WX1, FOUND, WALK_Y, za, zb, BRICK), BRICK, 41 + k, 0.15))
    for k in range(3):
        za, zb = piers[k] + (pw / 2 if k > 0 else pw / 2), piers[k + 1] - pw / 2
        w = zb - za
        zc = (za + zb) / 2
        # a spandrel with a tall round-headed opening (springing 6.8 m)
        a = w / 2
        hole = [(zc - a, 0.0), (zc - a, 6.8)] + [(zc + a * math.cos(t), 6.8 + a * math.sin(t)) for t in np.linspace(math.pi, 0, 13)][1:-1] + [(zc + a, 6.8), (zc + a, 0.0)]
        poly = [(za, 0.0)] + hole[1:-1] + [(zb, 0.0), (zb, WALK_Y), (za, WALK_Y)]
        parts.append(paint(prism_zy(poly, CUR, WX1, BRICK), BRICK, 50 + k, 0.15))
    # the wall-walk and the curtain's parapet with merlons on the outer side, a low parapet on the city side
    parts.append(B(WX0, WX1, WALK_Y, WALK_Y + 0.25, Z0, Z1, WALK))
    parts.append(paint(B(WX0, WX0 + 0.6, WALK_Y, WALK_Y + 1.0, Z0, Z1, TAPIAL_D), TAPIAL_D, 55))
    parts += [paint(p, TAPIAL_D, 56 + i, 0.08) for i, p in enumerate(merlons((WX0 + 0.3, Z0 + 0.6), (WX0 + 0.3, Z1 - 0.6), WALK_Y + 1.0, TAPIAL_D))]
    parts.append(paint(B(WX1 - 0.45, WX1, WALK_Y, WALK_Y + 1.0, Z0, Z1, BRICK), BRICK, 57))
    parts += courses_x(Z0, Z1, WX0, -1, 0.0, WALK_Y, TAPIAL_D * 0.92)
    # paving along the foot of the arches (the archaeological enclosure is on the other side)
    parts.append(B(CUR, WX1 + 0.6, FOUND, 0.03, Z0, Z1, PAVING * 1.02))
    return parts


def east_tower():
    parts = []
    x0, x1, z0, z1 = -9.9, -5.07, -26.59, -21.15
    HT = 12.8
    parts.append(paint(B(x0, x1, FOUND, HT, z0, z1, TAPIAL), TAPIAL, 60))
    parts += crown(x0, x1, z0, z1, HT, TAPIAL, 61, sides="nsew")
    parts += courses(x0, x1, z0, -1, 0.0, HT, TAPIAL_D * 0.92)
    parts += courses_x(z0, z1, x1, 1, 0.0, HT, TAPIAL * 0.9)
    parts.append(paint(B(x0 - 0.05, x1 + 0.05, 0.0, 1.0, z0 - 0.05, z1 + 0.05, BRICK), BRICK, 62, 0.15))
    # the short piece of wall that joins it to the wing (x −7.0..−3.7 reaches z −21.15 already); the notch at x −7
    parts.append(paint(B(-5.31, -5.07, FOUND, 11.0, -22.82, -21.15, TAPIAL_D), TAPIAL_D, 63))
    return parts


def main():
    out = ROOT / "models" / "Q2452989"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(gate() + blocks() + wing() + east_tower())
    tris, size = write_glb(out / "model.glb", [("puerta_de_elvira", m)], roughness=0.92)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
