"""
Sinagoga de Córdoba (Q2643179) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the small Mudéjar synagogue of the Jewish quarter, built in 1315 (5075) by the master builder Isaac
Moheb, as its foundation inscription says; after 1492 a hospital (Santa Quiteria), from 1588 the hermitage of San
Crispín, then a school; its Hebrew inscriptions found again in 1884; Monumento Nacional in 1885. Public domain.

Plan (Wikipedia es, «Sinagoga de Córdoba»): from the street (calle Judíos, on the east) a door leads into a small
trapezoidal courtyard of a little more than 25 m² (walls 5.5, 5.5, 3.5 and 6 m); on its north side the façade, with
a door and two windows, opens into the vestibule (7 × 3–3.4 m, wooden ceiling at 2.3 m) with the stair to the women's
gallery above it, which looks into the hall through three arches; then the prayer hall, almost square, 6.95 × 6.37 m,
very high (11.5 m to the gable, a wooden ceiling), with the hejal (Torah niche) in its east wall under a lobed arch in
an alfiz, Mudéjar plasterwork on all the walls above about 2 m, and high windows.

Measurements (see meta.json for the sources):
- OpenStreetMap way 1393104957 (disused:building=synagogue): the whole building, 7.4 m wide (x −4.15 to 3.2) and
  12.6 m long (z −6.25 to 6.4), the long axis at 147°; a narrow wing (the stair, 2.8 m) on its east side following the
  street. So the hall is x −4.1 to 3.0, z −6.25 to 1.2 (6.4 × 6.95 m inside walls of about 0.5 m), the vestibule and
  the gallery z 1.2 to 6.4. The courtyard: south of it, between the street wall (way 1393104925) and the next houses
  (ways 1393104949, 1393104960): z 6.4 to 9.0–11.5, about 25 m².
- PNOA orthophoto: a hipped tiled roof over the hall, a lower roof over the vestibule wing.
- Heights from Wikipedia (11.5 m to the gable inside) and the photos on Commons (±10 %): the hall's walls 10 m to the
  eaves with a ring of small arched windows near the top, the ridge at 12.2 m; the vestibule wing 7–8.2 m; the
  courtyard walls about 4.5 m; the façade door 1.5 × 3.0 m (round arch with a wooden lattice), two small windows.
Brick and rubble masonry, plain outside.

Axes (docs/MODEL_SPEC.md): +Y up, the façade on the courtyard faces +Z (147°, south-south-east); +X to 57° (the
street); origin on the ground at the centroid of the OSM outline.

    python model_sources/Q2643179_sinagoga_de_cordoba.py   -> models/Q2643179/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, extrude, offset, triangulate, fbm, write_glb  # noqa: E402

WALL = np.array((0.80, 0.72, 0.58))       # rubble and brick, limewashed long ago
BRICK = np.array((0.68, 0.46, 0.32))
TILE = np.array((0.64, 0.37, 0.26))
WOOD = np.array((0.30, 0.19, 0.12))
DARK = np.array((0.13, 0.11, 0.10))
FLOOR = np.array((0.70, 0.66, 0.60))      # the courtyard's pebble and tile paving
PLANT = np.array((0.33, 0.45, 0.24))
FOUND = -2.5

HALL = [(-4.14, 1.2), (-4.14, -5.11), (-4.06, -6.25), (3.22, -6.16), (2.93, -3.77), (2.9, 1.2)]
WING = [(-4.14, 1.2), (4.45, 1.2), (3.11, 5.17), (2.81, 6.37), (-3.33, 6.39), (-3.27, 5.78), (-4.15, 5.65)]
STAIR = [(2.93, -3.77), (5.73, -2.59), (4.45, 1.2), (2.9, 1.2)]
PATIO = [(-3.33, 6.39), (2.81, 6.37), (1.13, 11.46), (-1.83, 11.17), (-1.53, 9.0), (-3.41, 8.69)]
EAVES, RIDGE = 10.0, 12.2
ZF = 6.38                                  # the façade on the courtyard


def tint(c, v, seed, amp=0.10, freq=0.5):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.10):
    m.c = tint(c, m.v, seed, amp)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def prism_xy(poly, z0, z1, c):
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
    m = prism_xy(poly, x0, x1, c)
    m.v = m.v[:, [2, 1, 0]]
    m.f = m.f[:, ::-1]
    return m


def arch_shape(w, y0, h, n=8):
    a = w / 2
    return [(-a, y0)] + [(a * math.cos(t), y0 + h - a + a * math.sin(t)) for t in np.linspace(math.pi, 0, n + 1)] + [(a, y0)]


def z_plate(x, z, y0, w, h, c, d, arched=True):
    """A thin plate on a face normal to +z (an opening, a frame), centred on x."""
    pts = arch_shape(w, y0, h) if arched else [(-w / 2, y0), (-w / 2, y0 + h), (w / 2, y0 + h), (w / 2, y0)]
    return prism_xy([(px + x, py) for px, py in pts], z, z + d, c)


def x_plate(x, sg, z, y0, w, h, c, d=0.05):
    """The same on a face normal to x (sg = +1 for a +x face), centred on z."""
    pts = arch_shape(w, y0, h)
    xa, xb = sorted((x, x + sg * d))
    return prism_zy([(pz + z, py) for pz, py in pts], xa, xb, c)


def sloped(plan, y_lo, fn, c, seed):
    """A body on plan from y_lo whose top follows fn(x, z) (a lean-to)."""
    m = extrude(plan, y_lo, 1.0, c)
    top = m.v[:, 1] > 0.5
    m.v[top, 1] = fn(m.v[top, 0], m.v[top, 2])
    return paint(m, c, seed)


def hip_roof(x0, x1, z0, z1, y0, h, c, over=0.4):
    x0, x1, z0, z1 = x0 - over, x1 + over, z0 - over, z1 + over
    half = abs((z1 - z0) - (x1 - x0)) / 2
    xm, zm = (x0 + x1) / 2, (z0 + z1) / 2
    if z1 - z0 >= x1 - x0:
        r0, r1 = (xm, zm - half), (xm, zm + half)
    else:
        r0, r1 = (xm - half, zm), (xm + half, zm)
    E = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    near = lambda p: r0 if math.dist(p, r0) <= math.dist(p, r1) else r1
    V, F = [], []
    for i in range(4):
        a, b = E[i], E[(i + 1) % 4]
        ra, rb = near(a), near(b)
        o = len(V)
        V += [(a[0], y0, a[1]), (b[0], y0, b[1]), (rb[0], y0 + h, rb[1])]
        F.append((o, o + 1, o + 2))
        if ra != rb:
            o = len(V)
            V += [(a[0], y0, a[1]), (rb[0], y0 + h, rb[1]), (ra[0], y0 + h, ra[1])]
            F.append((o, o + 1, o + 2))
    m = Mesh(V, F, c)
    a, b, cc = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    down = np.cross(b - a, cc - a)[:, 1] < 0
    m.f[down] = m.f[down][:, ::-1]
    under = Mesh([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], [(0, 1, 2), (0, 2, 3)], c)
    return merge([m, under])


def tile_rows(m, pitch=0.35, k=0.85):
    """Darker lines along the eaves on a roof (rows of tiles), by height."""
    band = (np.floor(m.v[:, 1] / pitch) % 2) == 0
    m.c[band] *= k
    return m


def synagogue():
    parts = []
    # the prayer hall: high walls, a hipped tiled roof
    parts.append(paint(extrude(HALL, FOUND, EAVES, WALL), WALL, 1))
    parts.append(paint(extrude(offset(HALL, 0.12), EAVES - 0.35, EAVES - 0.1, BRICK), BRICK, 2))       # brick eaves course
    roof = hip_roof(-4.14, 3.1, -6.22, 1.2, EAVES - 0.1, RIDGE - EAVES + 0.1, TILE, 0.45)
    parts.append(tile_rows(paint(roof, TILE, 3, 0.12)))
    # the vestibule and women's-gallery wing: a lean-to from the hall's south wall down to the courtyard
    wing_top = lambda x, z: 8.2 - (z - 1.2) / (ZF - 1.2) * 1.2
    parts.append(sloped(WING, FOUND, wing_top, WALL * 0.98, 4))
    r = sloped(offset(WING, 0.35), 0.0, lambda x, z: wing_top(x, np.minimum(z, ZF)) + 0.2 - 0.12 * np.clip(z - ZF, 0, 1), TILE, 5)
    r.v[r.v[:, 1] < 1.0, 1] = wing_top(r.v[r.v[:, 1] < 1.0, 0], np.minimum(r.v[r.v[:, 1] < 1.0, 2], ZF)) - 0.05
    parts.append(tile_rows(r))
    # the stair wing along the street, a lean-to falling to the street
    stair_top = lambda x, z: 7.0 - (x - 2.9) / 2.8 * 0.9
    parts.append(sloped(STAIR, FOUND, stair_top, WALL * 0.96, 6))
    r = sloped(offset(STAIR, 0.25), 0.0, lambda x, z: stair_top(x, z) + 0.18, TILE, 7)
    r.v[r.v[:, 1] < 1.0, 1] = stair_top(r.v[r.v[:, 1] < 1.0, 0], r.v[r.v[:, 1] < 1.0, 2]) - 0.05
    parts.append(tile_rows(r))

    # brick lacing courses on the hall's walls above the wing roofs (seen from the courtyard and the street)
    for y in np.arange(8.6, EAVES - 0.4, 0.45):
        parts.append(B(-4.18, -4.14, y, y + 0.05, -6.2, 1.2, BRICK))
        parts.append(B(-4.06, 3.22, y, y + 0.05, -6.29, -6.25, BRICK))

    # the high arched windows of the hall (restored in 2018), on its west, north and east walls
    for z in np.linspace(-5.3, 0.3, 5):
        parts.append(x_plate(-4.14, -1, z, 8.3, 0.55, 1.15, DARK))
        parts.append(x_plate(-4.14, -1, z, 8.2, 0.8, 1.35, BRICK, 0.03))
        parts.append(x_plate(2.92, 1, z + 0.2, 8.3, 0.55, 1.15, DARK))
    for x in np.linspace(-3.0, 2.0, 4):
        parts.append(z_plate(x, -6.3, 8.3, 0.55, 1.15, DARK, 0.05).S(1, 1, 1))
    # the façade on the courtyard: the arched door with its wooden lattice, two windows, a small lattice window above
    parts.append(z_plate(0.3, ZF, 0.0, 2.0, 3.45, BRICK, 0.08))
    parts.append(z_plate(0.3, ZF, 0.0, 1.5, 3.0, DARK, 0.1))
    parts.append(z_plate(0.3, ZF, 2.35, 1.5, 0.65, WOOD, 0.11))
    for x in (-2.0, 2.0):
        parts.append(z_plate(x, ZF, 1.25, 0.9, 1.1, BRICK, 0.06, arched=False))
        parts.append(z_plate(x, ZF, 1.35, 0.7, 0.9, DARK, 0.08, arched=False))
    parts.append(z_plate(0.3, ZF, 4.5, 0.9, 1.3, WOOD, 0.08, arched=False))
    parts.append(B(-3.3, 2.8, 3.7, 3.78, ZF, ZF + 0.12, BRICK))                                       # a brick string course
    return parts


def courtyard():
    parts = []
    # paving
    parts.append(paint(extrude(PATIO, -0.3, 0.04, FLOOR), FLOOR, 20, 0.15))
    # its walls: the street wall with the entrance (east), the walls of the houses (south and west)
    H = 4.5
    (xa, za), (xb, zb) = (2.81, 6.37), (1.13, 11.46)
    L = math.hypot(xb - xa, zb - za)
    ux, uz = (xb - xa) / L, (zb - za) / L
    nx, nz = uz, -ux                                                # outward (to the street)
    ang = math.atan2(-uz, ux)

    def seg(t0, t1, y0, y1, d0, d1, c):
        tm, dm = (t0 + t1) / 2, (d0 + d1) / 2
        return box((t1 - t0) * L, y1 - y0, d1 - d0, c).R(0, ang, 0).T(xa + ux * L * tm + nx * dm, y0, za + uz * L * tm + nz * dm)

    g0, g1 = 0.33, 0.70                                             # the gate, about 2 m wide
    parts.append(paint(seg(0.0, g0, FOUND, H, -0.5, 0.0, WALL), WALL, 21))
    parts.append(paint(seg(g1, 1.0, FOUND, H, -0.5, 0.0, WALL), WALL, 22))
    parts.append(paint(seg(g0, g1, 3.2, H, -0.5, 0.0, WALL), WALL, 23))
    parts.append(seg(g0 - 0.06, g1 + 0.06, 0.0, 3.4, 0.0, 0.1, BRICK))                      # brick jambs and lintel
    parts.append(seg(g0, g1, 0.0, 3.2, -0.05, 0.12, WOOD))                                  # the wooden gate (shut)
    parts.append(seg(0.0, 1.0, H, H + 0.15, -0.6, 0.1, BRICK))                              # coping
    for (pa, pb) in (((1.13, 11.46), (-1.83, 11.17)), ((-1.83, 11.17), (-1.53, 9.0)), ((-1.53, 9.0), (-3.41, 8.69)),
                     ((-3.41, 8.69), (-3.33, 6.39))):
        (x0, z0), (x1, z1) = pa, pb
        Lw = math.hypot(x1 - x0, z1 - z0)
        a = math.atan2(-(z1 - z0), x1 - x0)
        m = box(Lw + 0.4, H - FOUND, 0.45, WALL * 0.95).R(0, a, 0)
        # the wall stands outside the courtyard: shift it half its thickness outwards (to the right of a -> b)
        ox, oz = (z1 - z0) / Lw * 0.22, -(x1 - x0) / Lw * 0.22
        parts.append(paint(m.T((x0 + x1) / 2 + ox, FOUND, (z0 + z1) / 2 + oz), WALL * 0.95, 24))
    # potted plants along the walls
    for x, z in ((-2.9, 7.2), (-2.9, 8.0), (2.2, 7.0), (-1.2, 10.6), (0.6, 10.9)):
        parts.append(B(x - 0.18, x + 0.18, 0.04, 0.4, z - 0.18, z + 0.18, BRICK * 1.1))
        parts.append(paint(box(0.6, 0.8, 0.6, PLANT).T(x, 0.4, z), PLANT, 25, 0.3))
    return parts


def main():
    out = ROOT / "models" / "Q2643179"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(synagogue() + courtyard())
    tris, size = write_glb(out / "model.glb", [("sinagoga_de_cordoba", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
