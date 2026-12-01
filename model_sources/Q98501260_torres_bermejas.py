"""
Torres Bermejas (Q98501260), Granada — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the «red towers», the fortress (Hisn Mawror) on the Mauror hill, the western spur of the Sabika in
front of the Alhambra, on the old eastern wall of the city: three towers of lime-and-earth concrete (argamasa) of
different sizes in a line along the crest — the central one the largest, with three floors — a gate between two of
them, and a bastion on the side that looks to the Albaicín with a cistern under it. Begun perhaps in the 9th century,
rebuilt in Nasrid times and again in the 16th and 20th centuries. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 42675279 (the three towers and the piece of wall with the gate between the central and the
  south-west one): 51.8 m long along the crest (42.5°/222.5°). The bastion (not in OSM) is drawn from the PNOA
  orthophoto: a terrace in front of the towers on the north-west, 18–27 m deep, with a rounded salient towards the
  Albaicín and a sunken yard behind its parapet.
- Heights estimated on «Castillo del Mauror.JPG» and «ES Granada 1106 (179) (17058133358).jpg» (from the Albaicín,
  scaled by the 17.5 m of the central tower, ±10 %): the central tower about 19 m over the crest, with a taller
  narrow part at its north-east end (21.5 m); the north-east tower about 5 m lower (14 m); the south-west tower and
  the walls lower still. «Torres Bermejas.jpg» (from the Alhambra) shows the north-east tower standing on the slope
  that falls towards the north-east, and the terrace of the bastion with its steps.
- Ground (IGN MDT05): the towers stand on the crest; the hill falls 6–14 m to the north-west under the bastion and
  4–9 m towards both ends.

Axes (docs/MODEL_SPEC.md): +Y up, the front towards the city and the Albaicín (the bastion) faces +Z (312.5°), +X to
the south-west (222.5°); origin at the centroid of way 42675279, y = 0 the ground on the crest (the esplanade on the
south-east side).

    python model_sources/Q98501260_torres_bermejas.py   -> models/Q98501260/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, triangulate, extrude, cap, walls, offset, fbm, write_glb  # noqa: E402

RED = np.array((0.74, 0.52, 0.40))        # argamasa with its reddish render
RED_D = np.array((0.66, 0.46, 0.36))
BRICK = np.array((0.66, 0.42, 0.30))
TOP = np.array((0.70, 0.64, 0.55))        # tower tops and terraces (lime mortar)
DARK = np.array((0.13, 0.11, 0.10))
EARTH = np.array((0.60, 0.52, 0.40))      # the yard
FOUND = -10.0
DEEP = -16.0


def tint(c, v, seed, amp=0.12, freq=0.3):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.12):
    m.c = tint(c, m.v, seed, amp)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def ring_rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def parapet(ring, y, h, t, c, seed):
    """A parapet wall t thick standing on the top edge of an outline (inside it)."""
    inner = offset(ring, -t)
    return paint(extrude(ring, y, y + h, c, holes=[inner], top=True), c, seed, 0.08)


def battered(ring, y0, y1, batter, c, seed):
    """Walls with a batter (talus): the outline grown by `batter` metres at the bottom."""
    lo = offset(ring, batter)
    P = [tuple(p) for p in offset(ring, 0.0)]
    Q = [tuple(p) for p in lo]
    n = len(P)
    ms = []
    area = sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n))
    for i in range(n):
        j = (i + 1) % n
        v = [(Q[i][0], y0, Q[i][1]), (Q[j][0], y0, Q[j][1]), (P[j][0], y1, P[j][1]), (P[i][0], y1, P[i][1])]
        f = [(0, 2, 1), (0, 3, 2)] if area > 0 else [(0, 1, 2), (0, 2, 3)]
        ms.append(Mesh(v, f, c))
    return paint(merge(ms), c, seed)


def windows_z(x0, x1, z, s, rows, c=DARK):
    """Small round-headed windows (dark slots) on a face at z (s = +1 facing +z)."""
    out = []
    for y, xs in rows:
        for x in xs:
            out.append(B(x - 0.4, x + 0.4, y, y + 1.3, *sorted((z, z + s * 0.05)), c))
            out.append(B(x - 0.28, x + 0.28, y + 1.3, y + 1.5, *sorted((z, z + s * 0.05)), c))
    return out


def windows_x(z0, z1, x, s, rows, c=DARK):
    out = []
    for y, zs in rows:
        for z in zs:
            out.append(B(*sorted((x, x + s * 0.05)), y, y + 1.3, z - 0.4, z + 0.4, c))
    return out


def courses(ring, y0, y1, c, step=1.0):
    """Thin dark lines of the concrete lifts (cajones) round an outline."""
    out = []
    for y in np.arange(y0 + step, y1 - 0.3, step):
        g = offset(ring, 0.015)
        out.append(walls(g, y, y + 0.05, c))
    return out


def tower(x0, x1, z0, z1, h, seed, found=FOUND, steps=None):
    R = ring_rect(x0, x1, z0, z1)
    parts = [paint(extrude(R, found, h, RED, top=True, top_c=TOP), RED, seed)]
    parts.append(parapet(offset(R, 0.0), h, 1.0, 0.55, RED_D, seed + 1))
    parts += [paint(p, RED * 0.88, seed + 2, 0.05) for p in courses(R, 0.0, h, RED * 0.88, 1.1)]
    # the battered base where the tower meets the rock of the hill
    parts.append(battered(R, found, 0.6, 0.6, RED_D, seed + 3))
    return parts


def towers():
    parts = []
    # central tower (the largest, three floors), with its taller narrow block at the north-east end
    parts += tower(-9.0, 8.5, -6.7, 4.0, 19.0, 10)
    parts += tower(-9.0, -4.6, -6.7, 4.0, 21.5, 20)
    parts += windows_z(-4.0, 8.0, 4.0, 1, [(5.0, (-1.0, 4.5)), (10.0, (-2.5, 2.0, 6.5)), (14.6, (0.0, 5.0))])
    parts += windows_z(-4.0, 8.0, -6.7, -1, [(1.0, (2.0,)), (9.5, (-1.0, 5.0)), (14.6, (2.0,))])
    parts += windows_x(-6.0, 3.0, 8.5, 1, [(6.0, (-1.5,)), (12.0, (0.5,))])
    parts += windows_x(-6.0, 3.0, -9.0, -1, [(13.0, (-2.0,)), (17.5, (-1.0,))])
    # north-east tower (lower; it stands where the hill starts to fall, its base goes further down)
    parts += tower(-25.4, -10.4, -0.4, 4.6, 14.2, 30, found=FOUND - 4)
    parts += windows_z(-24.0, -12.0, 4.6, 1, [(6.0, (-21.0, -15.0)), (10.0, (-18.0,))])
    parts += windows_x(-0.4, 4.6, -25.4, -1, [(8.0, (2.0,))])
    # south-west tower (the smallest), at the other end
    parts += tower(15.8, 26.4, -1.1, 4.6, 11.5, 40, found=FOUND - 2)
    parts += windows_z(16.0, 26.0, 4.6, 1, [(5.5, (19.0, 23.0))])
    # the curtains between the towers (wall-walk with a parapet), and the gate between the central and the SW tower
    for (xa, xb, za, zb, h, seed) in ((-10.4, -9.0, -0.4, 3.2, 9.5, 50), (8.5, 15.8, -0.4, 2.2, 9.0, 51)):
        R = ring_rect(xa, xb, za, zb)
        parts.append(paint(extrude(R, FOUND, h, RED_D, top=True, top_c=TOP), RED_D, seed))
        parts.append(parapet(R, h, 1.0, 0.45, RED_D, seed + 1))
    # the gate: a pointed arch in a brick frame on the south-east face of the curtain, and its outlet on the other side
    gx = 12.2
    parts.append(paint(B(gx - 1.7, gx + 1.7, 0.0, 5.4, -0.52, -0.4, BRICK), BRICK, 52, 0.12))
    for z, s in ((-0.58, -1), (2.26, 1)):
        parts.append(B(gx - 1.2, gx + 1.2, 0.0, 3.6, z - 0.02, z + 0.02, DARK))
        tri = [(0, 1, 2)] if s > 0 else [(0, 2, 1)]
        parts.append(Mesh([(gx - 1.2, 3.6, z), (gx + 1.2, 3.6, z), (gx, 4.8, z)], tri, DARK))
    return parts


def bastion():
    """The bastion towards the Albaicín: a terrace at the foot of the towers, its battered retaining walls going
    down the slope, a rounded salient, a sunken yard behind its parapet."""
    parts = []
    YT = -1.0                                # level of the terrace
    salient = [(3.0 + 5.6 * math.cos(t), 21.0 + 5.6 * math.sin(t)) for t in np.linspace(math.pi, 0, 13)]
    outline = ([(-14.6, 1.5), (-14.6, 16.0), (-11.0, 18.6), (-2.6, 18.6)] + salient[1:-1] +
               [(8.6, 21.0), (9.6, 16.6), (27.2, 14.2), (28.8, 7.0), (26.6, 4.0), (26.6, 1.5)])
    # the walls are battered (wider at the foot) and go down into the hill
    parts.append(paint(extrude(outline, DEEP, YT, RED_D, top=False), RED_D, 60))
    parts.append(battered(outline, DEEP, YT - 3.5, 1.4, RED_D, 61))
    # the terrace (lime mortar floor), with the sunken yard cut out of it
    yard = ring_rect(-9.7, 8.7, 9.7, 14.3)
    parts.append(paint(cap(outline, YT, TOP, holes=[yard]), TOP, 62, 0.08))
    parts.append(paint(extrude(yard, YT - 2.5, YT, RED_D, top=False), RED_D, 63))
    parts[-1].f = parts[-1].f[:, ::-1]                  # the yard's walls face inwards
    parts.append(paint(cap(yard, YT - 2.5, EARTH), EARTH, 64, 0.15))
    # the parapet round the outer edge (not along the towers)
    edge = outline[1:-1]
    for a, b in zip(edge, edge[1:]):
        L = math.dist(a, b)
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        m = B(0, L + 0.3, YT, YT + 1.1, -0.5, 0.0, RED)
        v = m.v.copy()
        m.v = np.stack([a[0] + v[:, 0] * math.cos(ang) - v[:, 2] * math.sin(ang), v[:, 1],
                        a[1] + v[:, 0] * math.sin(ang) + v[:, 2] * math.cos(ang)], 1)
        parts.append(paint(m, RED, 65, 0.08))
    # a string course of brick under the parapet, and the steps up from the terrace to the central tower's door
    parts.append(walls(offset(outline, 0.03), YT - 0.6, YT - 0.4, BRICK))
    for k in range(6):
        parts.append(B(-1.0, 1.0, YT + k * 0.2, YT + (k + 1) * 0.2, 4.0 + (5 - k) * 0.3, 4.0 + (6 - k) * 0.3, TOP * 0.95))
    parts.append(B(-0.6, 0.6, YT + 1.2, YT + 3.2, 4.0, 4.06, DARK))
    # the cistern's door on the yard
    parts.append(B(-0.6, 0.6, YT - 2.5, YT - 0.6, 9.66, 9.72, DARK))
    return parts


def main():
    out = ROOT / "models" / "Q98501260"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(towers() + bastion())
    tris, size = write_glb(out / "model.glb", [("torres_bermejas", m)], roughness=0.92)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
