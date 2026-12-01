"""
El Bañuelo (Q97603021), Granada — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the ḥammām al-Ŷawza («baths of the walnut»), Carrera del Darro 31, opposite the Puente del Cadí,
11th century (Zirid; perhaps 12th); used as baths until the 16th century, then as a laundry and a house; restored
by Leopoldo Torres Balbás in 1927–1928. A small Andalusi bathhouse: a courtyard with a square basin (once the
roofed reception hall), the changing room and latrines beside it, then the cold, the warm and the hot rooms one
behind the other, vaulted in brick and pierced by octagonal and eight-pointed-star skylights, and the boiler
behind them, lower. The warm room, the largest, has a central vault with lower barrel vaults round three sides
on horseshoe arches. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 182781541 (the whole plot, 13 × 31 m) with its parts: way 749738166 (2 levels: the house on the
  street, 11 × 4 m) and way 749738167 (1 level: the baths, 12.5 × 19.5 m, and the strip of small rooms on the west
  side of the courtyard); the courtyard is the open rectangle between them (6.5 × 8.2 m). The street front runs
  along 60.5°/240.5° and faces 150.5° (the Darro).
- The PNOA orthophoto shows the pale lime-covered vaults of the baths, the courtyard with its green, the tiled
  roof of the house; trees of the neighbouring garden overhang the west side.
- Room sizes and heights estimated from the photos of the interior (Wikimedia Commons; the cold and hot rooms
  about 3.2 m wide with their vault crowns at about 4.2 m; the warm room about 11 × 8.4 m, its central vault the
  highest) and the plan described in Wikipedia: ±0.5 m in plan, ±0.5 m in height. The house on the street: two
  floors, brick and whitewash with a tiled roof («Granada el bañuelo.jpg»).

Axes (docs/MODEL_SPEC.md): +Y up, the street front faces +Z (150.5°), +X to the east-north-east (60.5°);
origin at the centroid of way 182781541; y = 0 is the floor of the courtyard and of the street in front.

    python model_sources/Q97603021_el_banuelo.py   -> models/Q97603021/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, triangulate, extrude, cap, walls, fbm, write_glb  # noqa: E402

LIME = np.array((0.90, 0.87, 0.80))        # lime render over the vaults
LIME_D = np.array((0.80, 0.76, 0.68))
RUBBLE = np.array((0.70, 0.60, 0.48))      # walls of rubble and brick
BRICK = np.array((0.68, 0.45, 0.32))
WHITE = np.array((0.92, 0.90, 0.85))       # whitewash
TILE = np.array((0.64, 0.38, 0.26))
WOOD = np.array((0.36, 0.24, 0.15))
GLASS = np.array((0.62, 0.70, 0.72))       # the skylights' glass covers
PEBBLE = np.array((0.50, 0.49, 0.45))
MARBLE = np.array((0.88, 0.87, 0.83))
WATER = np.array((0.25, 0.38, 0.40))
GREEN = np.array((0.28, 0.40, 0.20))
DARK = np.array((0.14, 0.12, 0.10))
FOUND = -3.5

# plans from OSM (model axes)
BATHS = [(-5.39, 5.40), (-5.65, -14.04), (5.68, -13.22), (5.62, -12.14), (7.31, -12.17), (6.18, 4.05), (6.07, 5.45)]
STRIP = [(-5.57, 13.20), (-5.39, 5.40), (-0.75, 5.42), (-0.93, 13.41)]
HOUSE = [(5.33, 13.73), (5.18, 17.18), (-5.63, 17.22), (-5.57, 13.20), (-0.93, 13.41)]
YARD = [(-0.75, 5.42), (5.69, 5.37), (5.67, 5.69), (5.33, 13.73), (-0.93, 13.41)]

ROOF = 4.4                                 # the flat lime roof round the vaults' humps


def tint(c, v, seed, amp=0.10, freq=0.4):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.10):
    m.c = tint(c, m.v, seed, amp)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def prism_xy(poly, z0, z1, c):
    """A prism from an outline drawn in the (x, y) plane, from z0 to z1."""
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
    """Drawn in the (z, y) plane and extruded along x."""
    m = prism_xy(poly, -x1, -x0, c)
    v = m.v.copy()
    m.v = np.stack([-v[:, 2], v[:, 1], v[:, 0]], 1)
    m.f = m.f[:, ::-1]
    return m


def hump_x(x0, x1, zc, half, y0, rise, c, seed, n=12):
    """The extrados of a barrel vault running along x: a low segmental hump on the flat roof."""
    pts = [(zc - half, y0 - 0.05)] + [(zc + half * math.cos(t), y0 + rise * math.sin(t)) for t in np.linspace(math.pi, 0, n + 1)] + [(zc + half, y0 - 0.05)]
    pts = [pts[0]] + pts[1:-1] + [pts[-1]]
    return paint(prism_zy(pts, x0, x1, c), c, seed, 0.06)


def hump_z(z0, z1, xc, half, y0, rise, c, seed, n=12):
    pts = [(xc - half, y0 - 0.05)] + [(xc + half * math.cos(t), y0 + rise * math.sin(t)) for t in np.linspace(math.pi, 0, n + 1)] + [(xc + half, y0 - 0.05)]
    m = prism_xy(pts, z0, z1, c)
    return paint(m, c, seed, 0.06)


def star_poly(r, k=8, ratio=0.62, rot=0.0):
    return [((r if i % 2 == 0 else r * ratio) * math.cos(rot + i * math.pi / k), (r if i % 2 == 0 else r * ratio) * math.sin(rot + i * math.pi / k))
            for i in range(2 * k)]


def skylight(x, y, z, kind):
    """A skylight seen from above: a small lime collar with its star- or octagon-shaped glass cover."""
    if kind == "star":
        P = star_poly(0.24, 8, 0.62, math.pi / 8)
    else:
        P = [(0.19 * math.cos(math.pi / 8 + i * math.pi / 4), 0.19 * math.sin(math.pi / 8 + i * math.pi / 4)) for i in range(8)]
    collar = [(px * 1.35, pz * 1.35) for px, pz in P]
    out = [extrude([(x + px, z + pz) for px, pz in collar], y - 0.1, y + 0.16, LIME_D),
           extrude([(x + px, z + pz) for px, pz in P], y + 0.16, y + 0.24, GLASS)]
    return out


def lattice_x(x0, x1, zc, half, y0, rise, nx, rows, seed):
    """Skylights over a barrel-vault hump along x: rows across the vault at fractions of its half-width."""
    out = []
    xs = np.linspace(x0 + 0.9, x1 - 0.9, nx)
    for r in rows:
        zz = zc + r * half
        yy = y0 + rise * math.sqrt(max(0.0, 1 - r * r))
        for i, x in enumerate(xs):
            out += skylight(x, yy, zz, "star" if (i + seed) % 2 == 0 else "oct")
    return out


def baths():
    parts = []
    # the whole block: outer walls up to the flat roof, set into the hillside (foundations below 0)
    parts.append(paint(extrude(BATHS, FOUND, ROOF, RUBBLE, top=True, top_c=LIME_D), RUBBLE, 1))
    # the flat lime roof slightly over it, lighter
    parts.append(paint(cap(BATHS, ROOF + 0.02, LIME_D), LIME_D, 2, 0.08))
    X0, X1 = -5.1, 6.0
    # the changing room (front, west side) and the cold room: barrel vaults along x
    parts.append(hump_x(X0, X1, 3.15, 1.85, ROOF, 0.55, LIME, 3))
    parts += lattice_x(X0, X1, 3.15, 1.85, ROOF, 0.55, 6, (-0.45, 0.45), 0)
    # the warm room: a front gallery (barrel along x), two side galleries (barrels along z), the central vault
    parts.append(hump_x(X0, X1, -0.6, 1.2, ROOF, 0.4, LIME, 4))
    parts += lattice_x(X0, X1, -0.6, 1.2, ROOF, 0.4, 7, (0.0,), 1)
    for xc in (-3.85, 5.0):
        parts.append(hump_z(-8.1, -1.8, xc, 1.15, ROOF, 0.4, LIME, 5 + int(xc)))
        for k, zz in enumerate(np.linspace(-7.2, -2.6, 4)):
            parts += skylight(xc, ROOF + 0.4, zz, "star" if k % 2 else "oct")
    # central vault: a square drum with a domical vault, the biggest skylit cover (stars in rings)
    cx, cz = 0.6, -4.95
    parts.append(paint(B(cx - 2.9, cx + 2.9, ROOF, ROOF + 0.55, cz - 2.9, cz + 2.9, LIME_D), LIME_D, 8, 0.06))
    dome = lathe([(3.05 * math.cos(t), ROOF + 0.55 + 1.15 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 7)], LIME, 8)
    dome.v[:, 0] *= 0.95; dome.v[:, 2] *= 0.95
    dome.R(0, math.pi / 8, 0).T(cx, 0, cz)
    parts.append(paint(dome, LIME, 9, 0.06))
    for ring, (rr, n) in enumerate(((2.2, 8), (1.25, 6))):
        for i in range(n):
            a = 2 * math.pi * (i + 0.5 * ring) / n
            x, z = cx + rr * math.cos(a), cz + rr * math.sin(a)
            yy = ROOF + 0.55 + 1.15 * math.sqrt(max(0.0, 1 - (rr / 2.9) ** 2))
            parts += skylight(x, yy, z, "star" if (i + ring) % 2 == 0 else "oct")
    parts += skylight(cx, ROOF + 1.7, cz, "star")
    # the hot room: barrel along x, with its two end alcoves (lower humps)
    parts.append(hump_x(X0 + 1.3, X1 - 1.3, -10.25, 1.7, ROOF, 0.5, LIME, 10))
    parts += lattice_x(X0 + 1.3, X1 - 1.3, -10.25, 1.7, ROOF, 0.5, 5, (-0.45, 0.45), 1)
    for xa, xb in ((X0, X0 + 1.3), (X1 - 1.3, X1)):
        parts.append(hump_z(-11.6, -8.9, (xa + xb) / 2, 0.65, ROOF, 0.3, LIME, 11))
    # the boiler at the back: lower, a flat brick-and-rubble roof and a chimney
    parts.append(paint(B(-5.5, 7.1, ROOF - 1.6, ROOF + 0.06, -13.4, -12.25, RUBBLE * 0.95), RUBBLE, 12))
    parts.append(paint(B(2.2, 2.9, ROOF, ROOF + 1.9, -13.3, -12.6, BRICK), BRICK, 13, 0.15))
    # a low parapet round the flat roof
    for (a, b) in zip(BATHS, BATHS[1:] + BATHS[:1]):
        L = math.dist(a, b)
        if L < 0.5:
            continue
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        m = B(0, L, ROOF, ROOF + 0.35, -0.2, 0.2, LIME_D)
        v = m.v.copy()
        m.v = np.stack([a[0] + v[:, 0] * math.cos(ang) - v[:, 2] * math.sin(ang), v[:, 1],
                        a[1] + v[:, 0] * math.sin(ang) + v[:, 2] * math.cos(ang)], 1)
        parts.append(paint(m, LIME_D, 14, 0.06))
    # the doorway from the courtyard (dark) into the changing room, on its front wall
    parts.append(B(1.4, 2.6, 0.0, 2.4, 5.43, 5.5, DARK))
    return parts


def yard():
    parts = []
    # floor: a mosaic of river pebbles, the square basin with its marble kerb in the middle
    parts.append(paint(extrude(YARD, FOUND, 0.0, PEBBLE, top=True, top_c=PEBBLE), PEBBLE, 20, 0.25))
    cx, cz = 2.35, 9.5
    parts.append(B(cx - 1.75, cx + 1.75, 0.0, 0.18, cz - 1.25, cz + 1.25, MARBLE))
    parts.append(B(cx - 1.45, cx + 1.45, 0.18, 0.19, cz - 0.95, cz + 0.95, WATER))
    # the neighbour's wall on the east side and the whitewashed walls round it, with brick pilasters
    parts.append(paint(B(5.6, 6.0, FOUND, 4.0, 5.45, 13.7, WHITE), WHITE, 21, 0.06))
    for z in np.linspace(6.3, 12.8, 4):
        parts.append(paint(B(5.3, 5.62, 0.0, 3.6, z - 0.3, z + 0.3, BRICK), BRICK, 22, 0.15))
        parts.append(paint(B(-0.75, -0.43, 0.0, 3.2, z - 0.3, z + 0.3, BRICK), BRICK, 23, 0.15))
    # some plants in pots at the corners (the green of the orthophoto)
    for (x, z) in ((0.2, 6.2), (4.8, 6.2), (4.8, 12.8)):
        parts.append(cyl(0.3, 0.35, 0.5, BRICK, 10).T(x, 0.0, z))
        b = lathe([(0.0, 0.0), (0.5, 0.2), (0.55, 0.6), (0.35, 1.0), (0.0, 1.15)], GREEN, 9)
        parts.append(paint(b.T(x, 0.45, z), GREEN, 24, 0.25))
    return parts


def strip():
    """Changing room, latrines and small rooms on the west side of the courtyard: one floor, flat lime roof."""
    parts = [paint(extrude(STRIP, FOUND, 3.7, WHITE, top=True, top_c=LIME_D), WHITE, 30, 0.06)]
    parts.append(paint(B(-5.45, -0.85, 3.7, 3.95, 5.5, 13.3, LIME_D), LIME_D, 31, 0.06))
    for z in (7.0, 9.6, 12.0):
        parts += skylight(-3.2, 3.95, z, "oct")
    parts.append(B(-0.98, -0.9, 0.0, 2.3, 7.8, 8.9, WOOD))
    return parts


def house():
    """The house on the Carrera del Darro: two floors, brick in courses with whitewash, a tiled gabled roof."""
    parts = []
    EAVE, RIDGE = 6.6, 8.2
    parts.append(paint(extrude(HOUSE, FOUND, EAVE, WHITE, top=False), WHITE, 40, 0.05))
    # the façade's brick courses (bands of three courses between whitewashed stripes), the plinth
    for y in np.arange(0.9, EAVE - 0.4, 0.9):
        parts.append(B(-5.6, 5.15, y, y + 0.1, 17.2, 17.24, BRICK))
    for x in (-5.6, 5.0):
        parts.append(paint(B(x, x + 0.45, 0.6, EAVE, 17.2, 17.25, BRICK), BRICK, 44, 0.12))
    parts.append(paint(B(-5.65, 5.2, 0.0, 0.6, 17.18, 17.28, RUBBLE), RUBBLE, 41))
    # doors and windows on the street
    for x, y0, y1, w in ((-3.6, 0.0, 2.4, 1.2), (1.8, 0.0, 2.5, 1.3), (-3.6, 3.7, 5.2, 0.9), (-0.8, 3.7, 5.2, 0.9),
                         (1.8, 3.7, 5.2, 0.9), (4.0, 3.7, 5.2, 0.8), (-0.8, 1.0, 2.0, 0.7), (4.0, 1.0, 2.0, 0.7)):
        parts.append(B(x - w / 2, x + w / 2, y0, y1, 17.24, 17.30, WOOD if y0 == 0 else DARK))
    # the roof: gabled along x, ridge in the middle of the 4 m depth, eaves overhanging
    z0, z1 = 13.1, 17.5
    zm = (z0 + z1) / 2
    for zs, ze in ((z0, zm), (z1, zm)):
        P = np.array([(-5.9, EAVE, zs), (5.5, EAVE, zs), (5.5, RIDGE, ze), (-5.9, RIDGE, ze)])
        f = [(0, 1, 2), (0, 2, 3)] if zs < zm else [(0, 2, 1), (0, 3, 2)]
        roof = Mesh(P, f, TILE)
        parts.append(paint(roof, TILE, 42, 0.12))
        th = Mesh(P - np.array([0, 0.12, 0]), [t[::-1] for t in f], TILE * 0.8)
        parts.append(th)
    for x in (-5.63, 5.3):
        g = prism_zy([(z0 + 0.3, EAVE), (z1 - 0.3, EAVE), (zm, RIDGE - 0.1)], x - 0.1, x + 0.1, WHITE)
        parts.append(g)
    # tile courses (lines down the slopes)
    for x in np.arange(-5.7, 5.4, 0.45):
        for zs in (z0, z1):
            p0 = np.array([x, EAVE + 0.02, zs]); p1 = np.array([x, RIDGE + 0.02, zm])
            d = p1 - p0
            m = B(-0.04, 0.04, 0, 0.05, 0, float(np.linalg.norm(d[[1, 2]])), TILE * 0.78)
            ang = math.atan2(d[1], abs(d[2]))
            sgn = 1 if zm > zs else -1
            v = m.v.copy()
            m.v = np.stack([v[:, 0] + x, p0[1] + v[:, 2] * math.sin(ang) + v[:, 1], zs + sgn * v[:, 2] * math.cos(ang)], 1)
            if sgn < 0:
                m.f = m.f[:, ::-1]
            parts.append(m)
    parts.append(B(-5.9, 5.5, RIDGE - 0.05, RIDGE + 0.15, zm - 0.15, zm + 0.15, TILE * 0.9))
    return parts


def main():
    out = ROOT / "models" / "Q97603021"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(baths() + yard() + strip() + house())
    tris, size = write_glb(out / "model.glb", [("el_banuelo", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
