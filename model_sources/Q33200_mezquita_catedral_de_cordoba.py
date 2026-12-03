"""
Mezquita-catedral de Córdoba, the Great Mosque and Cathedral of Córdoba (Q33200) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the mosque of ʿAbd al-Raḥmān I (786) with the extensions of ʿAbd al-Raḥmān II (833–848),
al-Ḥakam II (962–966, the mihrab and its domes) and al-Manṣūr (987–991); the Renaissance cathedral inserted in its
middle from 1523 (Hernán Ruiz I, Hernán Ruiz II, Juan de Ochoa…, finished 1607) and the bell tower that wraps the
old minaret (Hernán Ruiz III, 1593–1617). Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 12617845 and its 137 building:parts, saved in Q33200_osm.json in the model's axes: outline
  178.8 × 129.0 m with its buttresses, the Patio de los Naranjos (courtyard), the 19 aisle roofs (eaves 10 m, ridges
  13 m), the cathedral (crossing, coro with its gable roof to 34 m, side aisles, flying buttresses), the chapels on
  the Villaviciosa axis, the octagonal chapel on the qibla wall, the patio galleries, the bell tower and the Puerta
  del Perdón; the orange trees (96, 5 m), palms, cypresses and fountains of the patio, and the named doors.
  Long axis at 150.6°: the qibla wall faces 150.6°, the patio and the Puerta del Perdón 330.6°.
- PNOA orthophoto (IGN): the roofs (hipped ends of the aisles, the octagonal roof of the crossing, the hipped roofs of
  the capilla mayor and the transept arms, the three small octagonal roofs over the domes before the mihrab), the
  buttresses of the east wall (not in OSM), five more palms of the patio.
- Wikipedia: bell tower 54 m on the 47 m minaret (base 8.5 m, encased); patio 130 × 50 m with galleries on three
  sides; 19 naves. Photos on Wikimedia Commons for the tower storeys, the doors and the stepped merlons.
- IGN MDT05: the streets fall from about +1.5 m (north, Calle Cardenal Herrero) to −7 m (south-west corner, towards
  the river) around the patio floor, so the walls go down to −9.5 m and the doors sit on their street.

Axes (docs/MODEL_SPEC.md): +Y up, the north façade (patio, bell tower, Puerta del Perdón) faces +Z (330.6°),
+X to the west-south-west (240.6°, Calle Torrijos, Puerta de San Esteban), origin at the centroid of the outline;
y = 0 is the floor of the Patio de los Naranjos and of the prayer hall.

    python model_sources/Q33200_mezquita_catedral_de_cordoba.py   -> models/Q33200/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import (Mesh, merge, box, cyl, lathe, tube, cap, walls, extrude, triangulate, crumple, noise3,  # noqa: E402
                     write_glb)

rng = np.random.default_rng(786)
D = json.loads((Path(__file__).resolve().parent / "Q33200_osm.json").read_text("utf-8"))
P = D["parts"]

SAND = np.array((0.80, 0.665, 0.455))      # golden calcarenite of the walls
CATH = np.array((0.86, 0.745, 0.53))       # the cathedral, cleaner stone
TOWER = np.array((0.85, 0.73, 0.51))
TILE = np.array((0.63, 0.46, 0.35))        # old Arab tiles, weathered brown-red (they read grey in flight)
TILE_C = (0.31, 0.335, 0.35)               # glazed grey tiles of the coro
SLATE = (0.22, 0.24, 0.27)
OCHRE = (0.87, 0.70, 0.34)                 # galleries of the patio
WHITE = (0.94, 0.93, 0.89)
DARK = (0.13, 0.11, 0.10)
LATTICE = (0.30, 0.25, 0.20)
BRICK = (0.64, 0.30, 0.21)
CREAM = (0.92, 0.86, 0.71)
BRONZE = (0.45, 0.36, 0.17)
EARTH = (0.72, 0.63, 0.51)
COBBLE = (0.60, 0.57, 0.52)
PIT = (0.40, 0.31, 0.23)
WATER = (0.28, 0.40, 0.44)
FOUND = -9.5
EAVE, RIDGE, WALL = 10.0, 13.0, 10.5        # hall roofs and the parapet of the outer walls
BUTT = 11.4                                 # top of the buttress towers
RIM = (-61.95, 61.6, -85.8, 86.3)           # inside face of the outer walls (x0, x1, z0, z1)


def col(c, k=1.0, s=0.02):
    return tuple(np.clip(np.asarray(c, float) * k * (1 + rng.normal(0, s)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def bbox(ring):
    a = np.asarray(ring, float)
    return a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()


def part(pid):
    return P[str(pid)]


def stone_paint(m, base, amp=0.07, seed=1):
    """Weathered stone: the colour varies slowly over the walls."""
    def f(v):
        k = 0.93 + amp * 2 * (noise3(v, (0.09, 0.15, 0.09), seed) - 0.5) - 0.04 * np.clip(-v[:, 1] / 9, 0, 1)
        return np.clip(np.outer(k, base), 0, 1)
    return m.paint(f)


def outward(m, center):
    """Turn every triangle of a convex piece so that it faces away from center."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    g = (a + b + c) / 3 - np.asarray(center, float)
    bad = np.einsum("ij,ij->i", n, g) < 0
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def flat_xy(poly, z, c, front=True):
    """A flat polygon drawn in the (x, y) plane at depth z, facing +z (or −z)."""
    pts, tris = triangulate(poly)
    v = np.stack([pts[:, 0], pts[:, 1], np.full(len(pts), float(z))], 1)
    return Mesh(v, tris if front else tris[:, ::-1], c)


def prism_xy(poly, z0, z1, c):
    """A prism of an outline in the (x, y) plane, from z0 to z1."""
    pts, tris = triangulate(poly)
    n = len(pts)
    ms = [Mesh(np.stack([pts[:, 0], pts[:, 1], np.full(n, z1)], 1), tris, c),
          Mesh(np.stack([pts[:, 0], pts[:, 1], np.full(n, z0)], 1), tris[:, ::-1], c)]
    ring = [tuple(p) for p in pts]
    for i in range(n):
        (xa, ya), (xb, yb) = ring[i], ring[(i + 1) % n]
        ms.append(Mesh([(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)], [(0, 1, 2), (0, 2, 3)], c))
    m = merge(ms)
    return outward(m, (np.mean(pts[:, 0]), np.mean(pts[:, 1]), (z0 + z1) / 2)) if len(poly) <= 8 else m


def hroof(x0, x1, z0, z1, y0, y1, c, axis="z", hip=(True, True), wall_c=None):
    """A gabled or hipped roof over a rectangle, ridge along axis; hip=(at the low end, at the high end)."""
    if axis == "x":
        m = hroof(z0, z1, x0, x1, y0, y1, c, "z", hip, wall_c)
        m.v = m.v[:, [2, 1, 0]]
        m.f = m.f[:, ::-1]
        return outward(m, ((x0 + x1) / 2, y0, (z0 + z1) / 2))
    xm, hw = (x0 + x1) / 2, (x1 - x0) / 2
    ra = z0 + (hw if hip[0] else 0); rb = z1 - (hw if hip[1] else 0)
    if ra > rb:
        ra = rb = (z0 + z1) / 2
    A, Bv, C, Dv = (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)
    R0, R1 = (xm, y1, ra), (xm, y1, rb)
    slopes = Mesh([A, Dv, R1, R0, Bv, R0, R1, C], [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)], c)
    e0 = Mesh([A, R0, Bv], [(0, 1, 2)], c if hip[0] else (wall_c or c))
    e1 = Mesh([C, R1, Dv], [(0, 1, 2)], c if hip[1] else (wall_c or c))
    return outward(merge([slopes, e0, e1]), (xm, y0, (z0 + z1) / 2))


def tiles(m, base=TILE, seed=3):
    """Tile roofs: a little patchy, lighter on the ridges."""
    def f(v):
        k = 0.9 + 0.2 * noise3(v, (0.12, 0.3, 0.05), seed)
        return np.clip(np.outer(k, base), 0, 1)
    return m.paint(f)


def pyramid(cx, cz, r, y0, y1, c, n=4, rot=None):
    m = cyl(r, 0.0, y1 - y0, c, seg=n, caps=False)
    m.R(0, math.pi / n if rot is None else rot, 0)
    return m.T(cx, y0, cz)


def octagon(cx, cz, apothem, y0, y1, c, caps=True):
    r = apothem / math.cos(math.pi / 8)
    return cyl(r, r, y1 - y0, c, seg=8, caps=caps).R(0, math.pi / 8, 0).T(cx, y0, cz)


def octa_roof(cx, cz, apothem, y0, y1, c):
    r = apothem / math.cos(math.pi / 8) + 0.3
    return cyl(r, 0.0, y1 - y0, c, seg=8, caps=False).R(0, math.pi / 8, 0).T(cx, y0, cz)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def to_wall(m, side, x, z, y=0.0):
    """Move a piece built facing +z (width along x) onto a wall facing side ('+x', '-x', '+z', '-z')."""
    a = {"+z": 0.0, "+x": math.pi / 2, "-z": math.pi, "-x": -math.pi / 2}[side]
    return m.R(0, a, 0).T(x, y, z)


# ── Arches and doors (built facing +z, sill at y = 0, wall face at z = 0) ───
def horseshoe(w, ys, y_bot, phi=24, n=14):
    """Outline of a horseshoe arch opening: jambs ±w/2 from y_bot, springing at ys."""
    f = math.radians(phi)
    R = w / 2 / math.cos(f)
    yc = ys + R * math.sin(f)
    pts = [(R * math.cos(a), yc + R * math.sin(a)) for a in np.linspace(math.pi + f, -f, n)]
    return [(-w / 2, y_bot)] + pts + [(w / 2, y_bot)], R, yc


def round_arch(w, ys, y_bot, n=10):
    r = w / 2
    return [(-r, y_bot)] + [(r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi, 0, n)] + [(r, y_bot)]


def voussoirs(R, yc, depth, z, phi=24, n=13, k=0.0):
    """Alternating red brick and cream stone voussoirs around a horseshoe arch."""
    f = math.radians(phi)
    out = []
    ang = np.linspace(math.pi + f, -f, n + 1)
    for i in range(n):
        a0, a1 = ang[i], ang[i + 1]
        q = [(R * math.cos(a0), yc + R * math.sin(a0)), ((R + depth) * math.cos(a0), yc + (R + depth) * math.sin(a0)),
             ((R + depth) * math.cos(a1), yc + (R + depth) * math.sin(a1)), (R * math.cos(a1), yc + R * math.sin(a1))]
        c = BRICK if i % 2 else CREAM
        out.append(Mesh([(x, y, z) for x, y in q], [(0, 2, 1), (0, 3, 2)], c))
    return out


def frame(x0, x1, y0, y1, t, z0, z1, c):
    return [B(x0, x1, y0, y0 + t, z0, z1, c), B(x0, x1, y1 - t, y1, z0, z1, c),
            B(x0, x0 + t, y0, y1, z0, z1, c), B(x1 - t, x1, y0, y1, z0, z1, c)]


def caliphal_door(W=6.6, H=8.6, big=1.0):
    """A door of the mosque: a stone panel with the alfiz, a horseshoe arch with red and cream voussoirs over a
    lintel and the door leaves, blind arches on each side, lattice windows and a frieze of small arches on top."""
    s = big
    st = col(SAND, 1.07)
    out = [B(-W / 2, W / 2, -0.5, H, 0, 0.32, st)]
    z = 0.33
    w = 2.5 * s
    poly, R, yc = horseshoe(w + 0.5 * s, 4.9 * s, 4.9 * s)
    out.append(flat_xy(poly, z, col(CREAM, 0.96)))                   # the tympanum
    out += voussoirs(R, yc, 0.75 * s, z + 0.01)
    out += frame(-(R + 1.05 * s), R + 1.05 * s, 4.6 * s, yc + R + 1.0 * s, 0.22, 0.32, 0.45, col(CREAM))   # alfiz
    out.append(flat_xy(rect_xy(-w / 2, w / 2, 0.0, 4.5 * s), z, BRONZE))                                    # leaves
    out.append(B(-w / 2 - 0.25, w / 2 + 0.25, 4.5 * s, 4.95 * s, 0.30, 0.42, col(CREAM, 0.95)))            # lintel
    for sx in (-1, 1):
        xc = sx * (W / 2 - 0.62 * s)
        p2, R2, yc2 = horseshoe(0.95 * s, 5.4 * s, 4.2 * s, n=10)
        out.append(flat_xy([(x + xc, y) for x, y in p2], z, LATTICE))
        out.append(flat_xy(rect_xy(xc - 0.45 * s, xc + 0.45 * s, 1.6 * s, 3.6 * s), z, col(SAND, 0.9)))
    yf = H - 1.35
    for i in range(5):
        xc = -W / 2 + W * (i + 0.5) / 5
        p3 = round_arch(0.75, yf + 0.55, yf, n=7)
        out.append(flat_xy([(x + xc, y) for x, y in p3], z, LATTICE))
    out.append(B(-W / 2 - 0.2, W / 2 + 0.2, H - 0.35, H, 0, 0.55, col(SAND, 1.02)))                     # cornice
    return merge(out)


def rect_xy(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def renaissance_door(W=5.6, H=9.5):
    """A Christian door of the patio or the cathedral: round arch between pilasters, entablature, an upper body
    with a niche and a pediment."""
    st = col(CATH, 1.0)
    out = [B(-W / 2, W / 2, -0.5, H - 2.6, 0, 0.35, st)]
    z = 0.36
    out.append(flat_xy(round_arch(2.6, 3.9, 0.0), z, DARK))
    out.append(flat_xy(rect_xy(-1.2, 1.2, 0.0, 3.6), z + 0.01, BRONZE))
    for sx in (-1, 1):
        out.append(B(sx * 2.0 - 0.3, sx * 2.0 + 0.3, 0, 5.6, 0.35, 0.62, st))           # pilasters
    out.append(B(-W / 2 - 0.15, W / 2 + 0.15, 5.6, 6.4, 0.2, 0.75, col(CATH, 1.04)))   # entablature
    out.append(B(-1.6, 1.6, 6.4, H - 0.9, 0.0, 0.4, st))                                # upper body
    out.append(flat_xy(round_arch(1.0, 7.6, 6.7, n=8), 0.41, col(CATH, 0.7)))          # niche
    out.append(prism_xy([(-1.9, H - 0.9), (1.9, H - 0.9), (0, H)], 0.0, 0.5, col(CATH, 1.04)))   # pediment
    return merge(out)


# ── Stepped merlons ──────────────────────────────────────────────────────────
def merlon(c):
    """The stepped merlon of the mosque: a block, a smaller one and a little point."""
    out = [box(0.95, 0.75, 0.45, c, bottom=True), box(0.58, 0.4, 0.45, c).T(0, 0.75, 0),
           pyramid(0, 0, 0.29, 1.15, 1.42, c, n=4)]
    return merge(out)


MERLON = merlon(col(SAND, 1.02))


def merlons_along(p0, p1, y, inset, step=1.55, c=None):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    e = p1 - p0
    L = float(np.linalg.norm(e))
    if L < 1.1:
        return []
    e /= L
    inn = np.array([-e[1], e[0]])
    n = max(1, int(L / step))
    a = math.atan2(-e[1], e[0])
    out = []
    for i in range(n):
        s = (i + 0.5) * L / n
        p = p0 + e * s + inn * inset
        m = MERLON.copy()
        if c is not None:
            m.c[:] = c
        out.append(m.R(0, a, 0).T(p[0], y, p[1]))
    return out


def ccw(ring):
    a = np.asarray(ring, float)
    area = 0.5 * np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1])
    return [tuple(p) for p in (a if area > 0 else a[::-1])]


# ── The data ─────────────────────────────────────────────────────────────────
OUT = ccw(D["outline"])
COURT = ccw(D["courtyard"])

AISLES = sorted(bbox(part(k)["ring"])[:2] for k, v in P.items()
                if v["tags"].get("roof:shape") == "gabled" and v["tags"].get("height") == "13")

BUTTS = []
for k, v in P.items():
    x0, x1, z0, z1 = bbox(v["ring"])
    small = (x1 - x0) <= 4.2 and (z1 - z0) <= 4.6
    edge = x0 > 61.5 or x1 < -62.8 or z1 < -86.0
    if small and edge and v["tags"].get("height") == "10":
        BUTTS.append((x0, x1, z0, z1))
# buttress towers of the east wall seen on the orthophoto (between the doors of al-Manṣūr; not in OSM)
EAST_BUTTS = [(-64.3, -63.1, zc - 1.3, zc + 1.3) for zc in (-66.3, -52.7, -39.4, -26.2, -13.0, 0.2, 13.0, 26.3, 52.0, 64.5, 77.0)]


def street_y(side, s):
    prof = D["street_profile"][side]
    xs = [a for a, b in prof]; ys = [b for a, b in prof]
    return float(np.interp(s, xs, ys))


# ── The walls of the mosque and the patio ───────────────────────────────────
def enclosure():
    out = []
    body = walls(OUT, FOUND, WALL, SAND)
    out.append(stone_paint(body, SAND, seed=11))
    court = walls(COURT, FOUND, EAVE, OCHRE, hole=True)
    out.append(court)
    out.append(cap(OUT, EAVE, col(SAND, 0.82), holes=[COURT]))                       # terraces under the roofs
    rim = rect(*RIM[:2], *RIM[2:])
    out.append(walls(rim, EAVE, WALL, col(SAND, 0.95), hole=True))
    out.append(cap(OUT, WALL, col(SAND, 0.98), holes=[rim]))
    # buttress towers: their lower body is part of the outline; the top stands above the parapet
    bt = []
    for x0, x1, z0, z1 in BUTTS:
        bt.append(B(x0, x1, WALL - 0.02, BUTT, z0, z1, col(SAND, 1.0)))
    for x0, x1, z0, z1 in EAST_BUTTS:
        bt.append(stone_paint(B(x0 - 0.02, x1, FOUND, BUTT, z0, z1, col(SAND)), SAND, seed=5))
    out += bt
    # merlons along the parapet and on the buttresses
    allb = BUTTS + EAST_BUTTS
    n = len(OUT)
    for i in range(n):
        p0, p1 = OUT[i], OUT[(i + 1) % n]
        mx, mz = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        if 17.0 < mx < 37.8 and mz > 86:                 # the Perdón and the tower
            continue
        onb = any(x0 - 0.05 <= mx <= x1 + 0.05 and z0 - 0.05 <= mz <= z1 + 0.05 for x0, x1, z0, z1 in BUTTS)
        out += merlons_along(p0, p1, BUTT if onb else WALL, 0.3)
    for x0, x1, z0, z1 in EAST_BUTTS:
        out += merlons_along((x0, z1), (x0, z0), BUTT, 0.3)
    # the parapet of the prayer hall towards the patio
    out += merlons_along((54.8, 26.95), (-55.6, 26.95), EAVE, 0.0, step=1.5)
    # lattice windows high on the outer walls, one in each bay between buttresses
    out += wall_windows()
    return merge(out)


def wall_windows():
    out = []
    doors = [(e["x"], e["z"]) for e in D["entrances"]]

    def near_door(x, z):
        return any(abs(x - dx) + abs(z - dz) < 5.5 for dx, dz in doors)
    # west wall (+x), bays between the buttresses
    wz = sorted((z0 + z1) / 2 for x0, x1, z0, z1 in BUTTS if x0 > 61.5)
    for a, b in zip(wz[:-1], wz[1:]):
        if b - a < 6:
            continue
        zc = (a + b) / 2
        if zc > 26 or near_door(63, zc):
            continue
        out.append(to_wall(flat_xy(round_arch(1.1, 7.0, 5.7, n=7), 0, LATTICE), "+x", 62.85, zc))
    ez = sorted((z0 + z1) / 2 for x0, x1, z0, z1 in EAST_BUTTS) + [-79.7]
    ez = sorted(ez)
    for a, b in zip(ez[:-1], ez[1:]):
        zc = (a + b) / 2
        if zc > 26 or near_door(-63.5, zc):
            continue
        out.append(to_wall(flat_xy(round_arch(1.1, 7.0, 5.7, n=7), 0, LATTICE), "-x", -63.25, zc))
    sx = sorted((x0 + x1) / 2 for x0, x1, z0, z1 in BUTTS if z1 < -86.0)
    for a, b in zip(sx[:-1], sx[1:]):
        if b - a < 3:
            continue
        xc = (a + b) / 2
        if -1.0 < xc < 13.6 or 21.0 < xc < 27.5:
            continue
        out.append(to_wall(flat_xy(round_arch(1.1, 7.0, 5.7, n=7), 0, LATTICE), "-z", xc, -87.05))
        out.append(to_wall(flat_xy(round_arch(1.0, 1.6, 0.3, n=7), 0, LATTICE), "-z", xc, -87.05,
                           street_y("south", xc) + 1.8))
    return out


def doors():
    out = []
    plain = {"Puerta de Santa Catalina", "Postigo de la Leche", "Puerta de los Deanes", "Puerta de Nuestra Señora del Pilar",
             "Puerta de la Grada Redonda", "Puerta del Caño Gordo"}
    big = {"Puerta de San Esteban": 1.0, "Puerta de San Miguel": 1.0, "Puerta del Espíritu Santo": 0.95,
           "Puerta de San Ildefonso": 1.05, "Postigo de Palacio": 0.85, "Puerta del Sabat": 0.8}
    for e in D["entrances"]:
        nm, x, z = e["name"], e["x"], e["z"]
        nx, nz = e["n"]
        if nm in ("Puerta del Perdón", "Puerta de las Palmas") or (nx == 0 and nz == 0):
            continue
        y = e["street_y"]
        if nx == 1:
            side, px, pz = "+x", 62.82, z
        elif nx == -1:
            side, px, pz = "-x", -63.2, z
        elif nz == 1:
            side, px, pz = "+z", x, 87.6
        else:
            side, px, pz = "-z", x, -87.0
        if nm in plain:
            m = renaissance_door()
        else:
            s = big.get(nm, 0.92)
            m = caliphal_door(W=8.0 * s, H=9.4 * s + 0.3, big=s * 1.08)
        out.append(to_wall(m, side, px, pz, y))
    # the Puerta de las Palmas: the main door of the prayer hall from the patio
    out.append(to_wall(renaissance_door(W=6.4, H=10.0), "+z", 24.6, 27.0, 0.0))
    return merge(out)


# ── Patio galleries and the façade of the prayer hall ──────────────────────
def arcade(side, fixed, a0, a1, bumps, y_top=EAVE):
    """Arches between the pilasters of a gallery face: white arches on ochre piers, three to a bay."""
    out = []
    edges = [a0] + [b for b in bumps] + [a1]
    for s0, s1 in zip(edges[:-1], edges[1:]):
        L = s1 - s0 - 1.1
        if L < 2.5:
            continue
        n = max(1, round(L / 4.1))
        pitch = L / n
        for i in range(n):
            sc = s0 + 0.55 + pitch * (i + 0.5)
            w = pitch - 1.0
            surround = flat_xy(round_arch(w + 0.6, 4.0, 0.0, n=9) + [], 0, WHITE)
            hole = flat_xy(round_arch(w, 3.9, 0.0, n=9), 0.02, (0.33, 0.27, 0.20))
            band = flat_xy(rect_xy(-pitch / 2, pitch / 2, 6.3, 7.0), 0, WHITE)
            m = merge([surround, hole, band])
            if side == "-x":
                out.append(to_wall(m, "-x", fixed - 0.04, sc))
            elif side == "+x":
                out.append(to_wall(m, "+x", fixed + 0.04, sc))
            elif side == "+z":
                out.append(to_wall(m, "+z", sc, fixed + 0.04))
            else:
                out.append(to_wall(m, "-z", sc, fixed - 0.04))
    return out


def patio_buildings():
    out = []
    # gallery faces (they look into the patio: east gallery faces +x, west −x, north −z)
    out += arcade("+x", -56.4, 30.3, 80.1, [43.5, 55.7, 68.2])
    out += arcade("-x", 55.6, 28.6, 79.1, [42.2, 55.1, 67.1])
    out += arcade("-z", 80.6, -55.0, 17.3, [-43.6, -31.4, -19.0, -6.7, 5.6])
    out += arcade("-z", 80.2, 37.3, 54.5, [])
    # gallery roofs
    gr = [hroof(-62.0, -55.8, 26.8, 80.0, EAVE, RIDGE, TILE, "z", (False, False), col(OCHRE)),
          hroof(-62.0, 19.0, 79.9, 86.4, EAVE, RIDGE, TILE, "x", (True, False), col(OCHRE)),
          hroof(54.95, 61.6, 27.1, 79.6, EAVE, RIDGE, TILE, "z", (False, False), col(OCHRE)),
          hroof(37.3, 61.6, 79.5, 86.4, EAVE, RIDGE, TILE, "x", (False, True), col(OCHRE))]
    out += [tiles(m, seed=21 + i) for i, m in enumerate(gr)]
    # the north façade of the prayer hall: an arch at the end of each nave
    for x0, x1 in AISLES:
        xc = (x0 + x1) / 2
        if not -55 < xc < 55:
            continue
        w = min(4.2, x1 - x0 - 2.2)
        poly, R, yc = horseshoe(w, 4.6, 0.0, n=12)
        m = merge([flat_xy(poly, 0.0, LATTICE)] + voussoirs(R, yc, 0.55, 0.01, n=11))
        out.append(to_wall(m, "+z", xc, 27.0 if xc > -55.6 else 26.8))
    # Puerta del Perdón: the gate under the tower (mudéjar, 1377)
    out.append(perdon())
    return merge(out)


def perdon():
    x0, x1, z0, z1 = 17.6, 25.8, 77.7, 89.2
    st = col(SAND, 1.05)
    out = [stone_paint(B(x0, x1, FOUND, 14.6, z0, z1, st), SAND * 1.05, seed=7)]
    xc = (x0 + x1) / 2
    for side, z, y in (("+z", z1, 1.74), ("-z", z0, 0.0)):
        w = 4.3
        poly, R, yc = horseshoe(w, 7.6, y - 7.6 + 7.6, phi=18, n=14)
        poly = [(px, py) for px, py in poly]
        m = [flat_xy([(px, py - y) for px, py in poly], 0.02, DARK)]
        m += voussoirs(R, yc - y, 0.6, 0.03, phi=18, n=15)
        m += frame(-R - 1.2, R + 1.2, -0.5, yc - y + R + 1.3, 0.25, 0.0, 0.18, col(CREAM))
        # sebka panels and a gallery of small blind arches over the alfiz
        for i in range(5):
            xa = -3.4 + i * 1.7
            m.append(flat_xy([(x + xa, yy) for x, yy in round_arch(1.0, 12.3 - y, 11.2 - y, n=7)], 0.03, LATTICE))
        mm = merge(m)
        out.append(to_wall(mm, side, xc, z, y))
    for p0, p1 in ((x0, z1), (x1, z1)), ((x1, z1), (x1, z0)), ((x1, z0), (x0, z0)), ((x0, z0), (x0, z1)):
        out += merlons_along(p0, p1, 14.6, 0.3, step=1.45)
    return merge(out)


# ── The roofs of the prayer hall ─────────────────────────────────────────────
GAPS = [  # (x0, x1, z0, z1): what the cathedral and the chapels take out of the aisle roofs
    (-14.3, 28.95, -41.45, -1.4),       # transept, coro and its aisles
    (-29.6, -14.3, -31.05, -13.4),      # capilla mayor
    (6.2, 56.0, -52.45, -41.1),         # chapels of the Villaviciosa axis
    (49.4, 62.0, -13.7, -6.6),
    (55.6, 61.6, -33.9, -27.3),
]


def hall_roofs():
    out = []
    zlo, zhi = RIM[2], 26.35
    for i, (x0, x1) in enumerate(AISLES):
        x0, x1 = max(x0, RIM[0]), min(x1, RIM[1])
        cuts = sorted((g[2], g[3]) for g in GAPS if g[0] < (x0 + x1) / 2 + 1.0 and g[1] > (x0 + x1) / 2 - 1.0
                      and min(g[1], x1) - max(g[0], x0) > 1.5)
        segs, z = [], zlo
        for c0, c1 in cuts:
            if c0 > z:
                segs.append((z, c0))
            z = max(z, c1)
        if z < zhi:
            segs.append((z, zhi))
        for s0, s1 in segs:
            if s1 - s0 < 2:
                continue
            m = hroof(x0, x1, s0, s1, EAVE, RIDGE, TILE, "z", (True, True))
            out.append(tiles(m, seed=40 + i))
        # skylights of the naves: small hipped lanterns on the ridges
        xc = (x0 + x1) / 2
        for zl in (-62.0, -18.0, 10.0):
            if any(g[0] - 1 < xc < g[1] + 1 and g[2] - 2 < zl < g[3] + 2 for g in GAPS):
                continue
            if zl == -62.0 and xc > -14:
                continue
            out.append(B(xc - 1.3, xc + 1.3, RIDGE - 1.6, RIDGE + 0.4, zl - 1.3, zl + 1.3, col(SAND, 0.95)))
            out.append(tiles(hroof(xc - 1.6, xc + 1.6, zl - 1.6, zl + 1.6, RIDGE + 0.4, RIDGE + 1.6, TILE, "z", (True, True)), seed=90 + i))
    return merge(out)


# ── The cathedral ────────────────────────────────────────────────────────────
def cathedral():
    out = []
    st = lambda k=1.0: col(CATH, k)       # noqa: E731
    base = 9.9
    # crossing: square body, octagonal drum, slate pyramid and lantern
    cx, cz = -6.95, -22.15
    out.append(stone_paint(B(-14.25, 0.35, base, 32.0, -30.95, -13.35, st()), CATH, seed=31))
    out.append(B(-14.6, 0.7, 31.6, 32.2, -31.3, -13.0, st(1.05)))
    out.append(octagon(cx, cz, 7.0, 32.0, 35.2, st()))
    out.append(octa_roof(cx, cz, 7.0, 35.2, 40.0, SLATE))
    out.append(octagon(cx, cz, 1.2, 40.0, 42.0, st()))
    out.append(sphere(1.25, st(), 8, 4).S(1, 0.8, 1).T(cx, 42.0, cz))
    out.append(cyl(0.12, 0.12, 2.2, (0.2, 0.2, 0.2), 4).T(cx, 42.8, cz))
    for sx in (-14.25, 0.35):
        for sz in (-30.95, -13.35):
            out.append(pyramid(sx, sz, 0.55, 32.2, 34.6, st(1.03), n=4))
    # coro: high nave to the west with its gable and oculus
    out.append(stone_paint(B(0.6, 28.9, base, 26.0, -29.1, -15.05, st()), CATH, seed=32))
    out.append(B(0.6, 29.2, 25.6, 26.2, -29.4, -14.75, st(1.05)))
    out.append(hroof(0.6, 29.25, -29.5, -14.65, 26.2, 34.0, TILE_C, "x", (False, False), tuple(CATH)))
    out.append(to_wall(merge([flat_xy(round_arch(3.6, 29.2, 28.0, n=12), 0, DARK)]), "+x", 29.27, -22.1, 0))
    out.append(to_wall(flat_xy(round_arch(2.6, 20.5, 16.5, n=10), 0, DARK), "+x", 28.95, -22.1, 0))
    for zc in (-29.12, -15.03):
        for xw in (4.0, 10.0, 16.5, 23.5):
            side = "-z" if zc < -20 else "+z"
            out.append(to_wall(flat_xy(round_arch(2.2, 22.0, 18.5, n=9), 0, DARK), side, xw, zc + (-0.02 if zc < -20 else 0.02)))
    # side aisles of the coro, with lean-to roofs
    for zi, zo in ((-15.05, -1.45), (-29.1, -41.4)):
        z0, z1 = min(zi, zo), max(zi, zo)
        out.append(stone_paint(B(0.6, 28.0, base, 11.0, z0, z1, st(0.97)), CATH, seed=33))
        out.append(lean_to(0.6, 28.0, zi, zo, 17.0, 11.0, TILE))
    # flying buttresses with pinnacles
    for xb in (6.55, 13.4, 20.35, 28.15):
        for zi, zo in ((-15.05, -1.3), (-29.1, -41.2)):
            out.append(flyer(xb, zi, zo, st()))
    for xb, zi, zo in ((-13.6, -1.45, 8.3), (-0.45, -1.45, 8.0), (-13.5, -41.4, -50.8), (-0.4, -41.4, -51.3)):
        out.append(flyer(xb, zi, zo, st(), top_out=17.5, top_in=22.5))
    # transept arms and capilla mayor: hipped roofs
    out.append(stone_paint(B(-14.25, 0.4, base, 24.0, -41.4, -30.95, st()), CATH, seed=34))
    out.append(stone_paint(B(-14.25, 0.35, base, 24.0, -13.35, -1.45, st()), CATH, seed=35))
    out.append(tiles(hroof(-14.55, 0.7, -41.7, -30.9, 24.0, 28.6, TILE, "z", (True, False)), seed=36))
    out.append(tiles(hroof(-14.55, 0.65, -13.4, -1.15, 24.0, 28.6, TILE, "z", (False, True)), seed=37))
    out.append(stone_paint(B(-29.55, -14.2, base, 22.0, -31.0, -13.45, st()), CATH, seed=38))
    out.append(tiles(hroof(-29.85, -14.2, -31.3, -13.15, 22.0, 26.5, TILE, "x", (True, False)), seed=39))
    for zc, side in ((-41.42, "-z"), (-1.43, "+z")):
        out.append(to_wall(flat_xy(round_arch(3.0, 18.5, 14.0, n=10), 0, DARK), side, -6.95, zc))
        out.append(to_wall(flat_xy(round_arch(1.6, 22.2, 21.4, n=10), 0, DARK), side, -6.95, zc))
    out.append(to_wall(flat_xy(round_arch(2.4, 18.0, 14.5, n=10), 0, DARK), "-x", -29.57, -22.2))
    return merge(out)


def lean_to(x0, x1, zi, zo, yi, yo, c):
    """A lean-to roof from the wall at zi (height yi) down to zo (height yo), with its gable walls."""
    V = [(x0, yi, zi), (x1, yi, zi), (x1, yo, zo), (x0, yo, zo)]
    m = Mesh(V, [(0, 1, 2), (0, 2, 3)], c)
    s0 = Mesh([(x0, yo, zi), (x0, yi, zi), (x0, yo, zo)], [(0, 1, 2)], tuple(CATH))
    s1 = Mesh([(x1, yo, zi), (x1, yi, zi), (x1, yo, zo)], [(0, 1, 2)], tuple(CATH))
    yb = min(yi, yo)
    m = outward(m, ((x0 + x1) / 2, yb - 5, (zi + zo) / 2))
    s0 = outward(s0, (x0 + 1, yb, (zi + zo) / 2)); s1 = outward(s1, (x1 - 1, yb, (zi + zo) / 2))
    return merge([tiles(m, np.asarray(c), seed=int(abs(zi) * 7)), s0, s1])


def flyer(xb, zi, zo, c, top_out=19.0, top_in=24.5):
    """A buttress pier with a flying arch leaning on the high wall (at zi) and a pinnacle; 1.4 m thick."""
    d = 1 if zo > zi else -1
    L = abs(zo - zi)
    poly = [(0.0, 9.9), (0.0, top_in), (L - 1.6, top_out), (L, top_out), (L, 9.9), (L - 1.6, 9.9),
            (L - 1.6, top_out - 3.5), (1.2, top_in - 4.5), (1.2, 9.9)]
    m = prism_xy(poly, -0.7, 0.7, c)
    m.v = m.v[:, [2, 1, 0]]                       # (s, y, x) -> along z
    m.f = m.f[:, ::-1]
    m.v[:, 2] = zi + d * m.v[:, 2]
    if d < 0:
        m.f = m.f[:, ::-1]
    m.v[:, 0] += xb
    pin = pyramid(xb, zo - d * 0.8, 0.6, top_out, top_out + 3.0, c, n=4)
    return merge([m, pin])


# ── The chapels and domes inside the prayer hall ─────────────────────────────
def chapels():
    out = []
    st = col(SAND, 1.02)
    # the Villaviciosa axis (Capilla de Villaviciosa, Capilla Real…)
    out.append(stone_paint(B(6.2, 56.0, EAVE - 0.1, 15.0, -52.4, -41.15, st), SAND, seed=51))
    out.append(tiles(hroof(6.0, 12.8, -52.6, -41.0, 15.0, 18.0, TILE, "z", (False, False), tuple(SAND)), seed=52))
    out.append(stone_paint(B(12.8, 20.8, 15.0, 19.0, -50.3, -42.3, st), SAND, seed=53))
    out.append(tiles(pyramid(16.8, -46.3, 5.9, 19.0, 22.0, TILE), seed=54))
    out.append(stone_paint(B(20.8, 28.3, 15.0, 16.0, -50.3, -42.3, st), SAND, seed=55))
    out.append(tiles(hroof(20.6, 28.5, -50.5, -42.1, 16.0, 19.0, TILE, "x", (False, False), tuple(SAND)), seed=56))
    out.append(tiles(hroof(28.3, 56.2, -52.6, -40.9, 15.0, 19.0, TILE, "x", (False, False), tuple(SAND)), seed=57))
    # buildings by the west wall
    out.append(stone_paint(B(49.4, 61.6, EAVE - 0.1, 13.0, -13.7, -6.6, st), SAND, seed=58))
    out.append(tiles(hroof(49.2, 61.6, -13.9, -6.4, 13.0, 16.0, TILE, "x", (True, False), tuple(SAND)), seed=59))
    out.append(stone_paint(B(55.6, 61.3, EAVE - 0.1, 13.0, -33.9, -27.3, st), SAND, seed=60))
    out.append(tiles(pyramid(58.45, -30.6, 4.4, 13.0, 16.0, TILE), seed=61))
    # the octagonal chapel on the qibla wall (Capilla de Santa Teresa, the old sacristy)
    ocx, ocz = 6.3, -80.95
    out.append(stone_paint(octagon(ocx, ocz, 7.25, FOUND, 21.0, st), SAND, seed=62))
    out.append(octagon(ocx, ocz, 7.45, 20.6, 21.2, col(SAND, 1.06)))
    out.append(tiles(octa_roof(ocx, ocz, 7.25, 21.2, 26.0, TILE), seed=63))
    out.append(octagon(ocx, ocz, 0.9, 26.0, 27.0, st))
    out.append(sphere(0.9, st, 8, 4).T(ocx, 27.0, ocz))
    # the domes before the mihrab of al-Ḥakam II (maqsura), and the mihrab chamber behind the qibla wall
    for x, a in ((17.65, 2.7), (24.6, 3.3), (31.55, 2.7)):
        out.append(stone_paint(octagon(x, -79.3, a, EAVE - 0.1, 14.4, st), SAND, seed=64))
        out.append(tiles(octa_roof(x, -79.3, a, 14.4, 14.4 + a * 0.75, TILE), seed=65))
    out.append(stone_paint(B(21.4, 27.1, WALL - 0.02, 11.3, -89.6, -86.6, st), SAND, seed=66))
    out.append(tiles(pyramid(24.25, -88.1, 2.3, 11.3, 12.7, TILE, n=8), seed=67))
    # Villaviciosa lantern
    out.append(tiles(pyramid(24.55, -46.3, 2.6, 19.0, 20.6, TILE, n=8), seed=68))
    return merge(out)


# ── The bell tower (Hernán Ruiz III, around the minaret of ʿAbd al-Raḥmān III) ─
def balustrade(cx, cz, half, y, c, h=0.95):
    out = []
    for a in range(4):
        rot = a * math.pi / 2
        b = box(2 * half, h, 0.22, c).T(0, y, half - 0.11).R(0, rot, 0)
        out.append(b.T(cx, 0, cz))
    return out


def tower():
    cx, cz = 31.5, 83.45
    t = lambda k=1.0: col(TOWER, k)      # noqa: E731
    out = []

    def body(half, y0, y1, k=1.0, pil=True):
        m = [stone_paint(B(cx - half, cx + half, y0, y1, cz - half, cz + half, t(k)), TOWER * k, seed=int(y0) + 70)]
        if pil:
            for sx in (-1, 1):
                for sz in (-1, 1):
                    px, pz = cx + sx * (half - 0.45), cz + sz * (half - 0.45)     # corner pilasters, 0.2 m proud
                    m.append(B(px - 0.65, px + 0.65, y0, y1, pz - 0.65, pz + 0.65, t(k * 1.04)))
        m.append(B(cx - half - 0.35, cx + half + 0.35, y1 - 0.5, y1, cz - half - 0.35, cz + half + 0.35, t(1.06)))
        return m
    # first body (the old minaret wrapped in stone), from the street
    out += body(5.8, FOUND, 22.0)
    for zz, side in ((cz + 5.8, "+z"), (cz - 5.8, "-z")):
        for yy in (9.0, 15.0):
            out.append(to_wall(flat_xy(round_arch(1.0, yy + 1.2, yy, n=7), 0, DARK), side, cx, zz + (0.03 if side == "+z" else -0.03)))
    for xx, side in ((cx + 5.8, "+x"), (cx - 5.8, "-x")):
        out.append(to_wall(flat_xy(round_arch(1.0, 16.2, 15.0, n=7), 0, DARK), side, xx + (0.03 if side == "+x" else -0.03), cz))
    out += balustrade(cx, cz, 5.85, 22.0, t(1.05))
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(pyramid(cx + sx * 5.2, cz + sz * 5.2, 0.45, 22.0, 27.0, t(1.02), n=4))
    # second body
    out += body(4.9, 22.0, 31.0)
    out += balustrade(cx, cz, 4.95, 31.0, t(1.05))
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(pyramid(cx + sx * 4.4, cz + sz * 4.4, 0.35, 31.0, 34.0, t(1.02), n=4))
    # third body with the coat of arms
    out += body(4.35, 31.0, 38.0)
    for side, px, pz in (("+z", cx, cz + 4.38), ("-z", cx, cz - 4.38), ("+x", cx + 4.38, cz), ("-x", cx - 4.38, cz)):
        out.append(to_wall(flat_xy(rect_xy(-0.7, 0.7, 34.5, 36.3), 0, t(0.8)), side, px, pz))
    out += balustrade(cx, cz, 4.4, 38.0, t(1.05))
    # the bells
    out += body(4.05, 38.0, 45.0)
    for side, px, pz in (("+z", cx, cz + 4.08), ("-z", cx, cz - 4.08), ("+x", cx + 4.08, cz), ("-x", cx - 4.08, cz)):
        m = [flat_xy([(x, y) for x, y in round_arch(1.7, 42.0, 39.0, n=9)], 0, DARK)]
        for xo in (-2.5, 2.5):
            m.append(flat_xy([(x + xo, y) for x, y in round_arch(1.15, 41.6, 39.0, n=7)], 0, DARK))
            m.append(flat_xy([(xo + 0.55 * math.cos(a), 43.4 + 0.35 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]], 0, DARK))
        out.append(to_wall(merge(m), side, px, pz))
    out += balustrade(cx, cz, 4.1, 45.0, t(1.05), h=0.8)
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(pyramid(cx + sx * 3.7, cz + sz * 3.7, 0.25, 45.0, 47.0, t(1.02), n=4))
    # the top: clock body with pediments, lantern, dome and San Rafael
    out += body(2.8, 45.0, 48.3, pil=False)
    for a in range(4):
        pd = prism_xy([(-2.4, 48.3), (2.4, 48.3), (0, 49.4)], 2.4, 2.95, t(1.05))
        out.append(pd.R(0, a * math.pi / 2, 0).T(cx, 0, cz))
    out.append(octagon(cx, cz, 2.1, 48.3, 50.6, t()))
    out.append(octagon(cx, cz, 2.3, 50.4, 50.8, t(1.05)))
    out.append(lathe([(2.2, 0), (2.0, 0.5), (1.5, 1.0), (0.8, 1.35), (0.01, 1.5)], t(0.95), 10).T(cx, 50.8, cz))
    out.append(cyl(0.4, 0.3, 0.6, t(), 6).T(cx, 52.2, cz))
    out.append(cyl(0.32, 0.22, 1.6, (0.62, 0.52, 0.30), 6).T(cx, 52.8, cz))          # San Rafael
    out.append(sphere(0.2, (0.62, 0.52, 0.30), 6, 3).T(cx, 54.55, cz))
    out.append(box(1.4, 0.7, 0.12, (0.62, 0.52, 0.30)).T(cx, 53.7, cz - 0.2))        # wings
    return merge(out)


# ── The Patio de los Naranjos ────────────────────────────────────────────────
def blob(cx, cy, cz, r, flat, c, seed, seg=8, rings=5):
    m = sphere(r, c, seg, rings).S(1, flat, 1)
    crumple(m, r * 0.28, 1.3 / r, seed)
    m.T(cx, cy, cz)
    cc = np.asarray(c, float)
    lo = cy - r * flat

    def tint(v):
        t = np.clip((v[:, 1] - lo) / (2 * r * flat + 1e-6), 0, 1)
        k = 0.66 + 0.44 * t + 0.16 * (noise3(v, 0.9, seed) - 0.5)
        return np.clip(np.outer(k, cc), 0, 1)
    return m.paint(tint)


def orange_tree(x, z, h, crown, seed):
    rr = np.random.default_rng(seed)
    r = 0.4 * min(crown, 5.6)
    out = [cyl(0.13, 0.09, 1.5, (0.36, 0.29, 0.22), 5, caps=False).T(x, 0, z)]
    cy = h - r * 0.85
    out.append(blob(x + rr.normal(0, 0.15), cy, z + rr.normal(0, 0.15), r, 0.86, (0.19, 0.34, 0.14), seed))
    out.append(blob(x + rr.normal(0, 0.5), cy + 0.5, z + rr.normal(0, 0.5), r * 0.62, 0.9, (0.21, 0.37, 0.15), seed + 1, seg=7, rings=4))
    pit = cyl(0.85, 0.85, 0.06, PIT, 6, caps=True).T(x, 0, z)
    out.append(pit)
    return out


def palm(x, z, h, seed):
    rr = np.random.default_rng(seed)
    lean = rr.normal(0, 0.35, 2)
    top = np.array([x + lean[0], h, z + lean[1]])
    out = [tube([(x, 0, z), (x + lean[0] * 0.3, h * 0.5, z + lean[1] * 0.3), tuple(top)], 0.32, (0.47, 0.40, 0.31), 6)]
    FR = (0.32, 0.45, 0.20)
    for k in range(11):
        a = k * 2 * math.pi / 11 + rr.normal(0, 0.15)
        d = np.array([math.cos(a), 0, math.sin(a)])
        side = np.array([-d[2], 0, d[0]])
        L = 3.4 + rr.normal(0, 0.3)
        p0 = top
        p1 = top + d * L * 0.5 + np.array([0, 0.7, 0])
        p2 = top + d * L + np.array([0, -0.7 - rr.random() * 0.6, 0])
        w0, w1 = 0.15, 0.55
        V = [p0 - side * w0, p0 + side * w0, p1 - side * w1, p1 + side * w1, p2]
        out.append(Mesh(V, [(0, 2, 1), (1, 2, 3), (2, 4, 3)], col(FR, 1.0, 0.06)))
        out.append(Mesh(V, [(0, 1, 2), (1, 3, 2), (2, 3, 4)], col(FR, 0.8, 0.06)))
    out.append(blob(top[0], top[1] + 0.1, top[2], 0.7, 0.9, (0.38, 0.40, 0.22), seed + 5, seg=6, rings=4))
    return out


def cypress(x, z, h, seed):
    r = 1.15
    prof = [(0.25, 0), (0.25, 1.0), (r * 0.9, 1.6), (r, h * 0.35), (r * 0.85, h * 0.6), (r * 0.5, h * 0.85), (0.05, h)]
    m = lathe(prof, (0.13, 0.25, 0.14), 8)
    crumple(m, 0.25, 0.8, seed)
    m.T(x, 0, z)
    return [m.paint(lambda v: np.clip(np.outer(0.75 + 0.3 * v[:, 1] / h, (0.13, 0.25, 0.14)), 0, 1))]


# palms seen on the orthophoto and not mapped (Wikipedia counts ten in the patio)
EXTRA_PALMS = [(-45.9, 56.4), (-27.5, 65.0), (10.3, 54.2), (30.9, 65.0), (-35.6, 42.6)]


def patio():
    out = [cap(COURT, 0.0, EARTH)]
    # cobbled walks: the axis from the Puerta del Perdón to the Puerta de las Palmas, the walk before the north
    # gallery and the channel between the first two groves
    out.append(B(22.9, 25.3, 0.0, 0.05, 27.1, 77.7, COBBLE))
    out.append(B(-55.5, 24.0, 0.0, 0.05, 73.8, 76.2, COBBLE))
    out.append(B(-21.2, -19.4, 0.0, 0.05, 27.0, 73.8, COBBLE))
    for i, (x, z, kind, h, crown) in enumerate(D["trees"]):
        if kind == "orange":
            out += orange_tree(x, z, h, crown or 5.0, 1000 + i)
        elif kind == "palm":
            out += palm(x, z, max(h, 9.0), 2000 + i)
        else:
            out += cypress(x, z, h, 3000 + i)
    for i, (x, z) in enumerate(EXTRA_PALMS):
        out += palm(x, z, 12.0, 2500 + i)
    # fountains
    for f in D["fountains"]:
        if f.get("way") == "301598472":                                  # Fuente de Santa María: a long pool
            x0, x1, z0, z1 = f["bbox"]
            ring = rect(x0, x1, z0, z1)
            out.append(extrude(ring, -0.3, 0.55, col(SAND, 1.05), holes=[rect(x0 + 0.45, x1 - 0.45, z0 + 0.45, z1 - 0.45)]))
            out.append(cap(rect(x0 + 0.45, x1 - 0.45, z0 + 0.45, z1 - 0.45), 0.4, WATER))
            xc = (x0 + x1) / 2
            out.append(cyl(0.35, 0.3, 1.6, col(SAND, 1.05), 8).T(xc, 0.4, (z0 + z1) / 2))
            out.append(lathe([(0.01, 0), (0.6, 0.15), (0.8, 0.4), (0.7, 0.45)], col(SAND, 1.05), 10).T(xc, 2.0, (z0 + z1) / 2))
        elif f.get("way") in ("558642091", "558642092", "558642093"):
            r = max(f["r"], 1.0)
            out.append(cyl(r, r, 0.6, col(SAND, 1.05), 12).T(f["cx"], 0, f["cz"]))
            out.append(cyl(r - 0.25, r - 0.25, 0.02, WATER, 12).T(f["cx"], 0.6, f["cz"]))
            out.append(cyl(0.2, 0.2, 1.1, col(SAND, 1.05), 6).T(f["cx"], 0.6, f["cz"]))
            out.append(lathe([(0.01, 0), (0.5, 0.1), (0.6, 0.3)], col(SAND, 1.05), 8).T(f["cx"], 1.7, f["cz"]))
        elif f.get("name") == "Fuente del Cinamomo":
            out.append(octagon(f["cx"], f["cz"], 1.0, 0, 0.55, col(SAND, 1.05)))
            out.append(octagon(f["cx"], f["cz"], 0.8, 0.55, 0.57, WATER))
    # Fuente de Santa Catalina and Caño Gordo: troughs against the outer walls
    out.append(B(-65.6, -63.1, street_y("east", 43.0) - 0.2, street_y("east", 43.0) + 0.7, 41.2, 44.9, col(SAND, 1.05)))
    out.append(B(-42.6, -38.9, street_y("north", -40.7) - 0.2, street_y("north", -40.7) + 0.7, 87.5, 88.8, col(SAND, 1.05)))
    return merge(out)


def footprint():
    """Outline seen from above plus 1 m, the patio included (the whole monument is walled)."""
    x0, x1, z0, z1 = bbox(OUT)
    return [[round(x0 - 2.5, 1), round(z0 - 1.0, 1)], [round(x1 + 1.0, 1), round(z0 - 1.0, 1)],
            [round(x1 + 1.0, 1), round(z1 + 1.0, 1)], [round(x0 - 2.5, 1), round(z1 + 1.0, 1)]]


def main():
    out = ROOT / "models" / "Q33200"
    out.mkdir(parents=True, exist_ok=True)
    parts = [("enclosure", enclosure()), ("doors", doors()), ("patio_buildings", patio_buildings()),
             ("hall_roofs", hall_roofs()), ("cathedral", cathedral()), ("chapels", chapels()),
             ("bell_tower", tower()), ("patio", patio())]
    for n, m in parts:
        print(f"  {n}: {m.tris:,}")
    tris, size = write_glb(out / "model.glb", parts, roughness=0.9)
    allv = np.vstack([m.v for _, m in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")
    print("footprint", footprint())


if __name__ == "__main__":
    main()
