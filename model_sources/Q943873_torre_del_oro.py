"""
Torre del Oro (Q943873), Sevilla — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the Almohad albarrana tower on the east bank of the Guadalquivir, built in 617 AH (1220–1221) at the
river end of the coracha that ran from the Alcázar past the Torre de la Plata; the second body and the merlons of the
first are Mudéjar, of Pedro I's time (14th century); the top cylindrical body with its dome of golden tiles was built in
1760 by Sebastián van der Borcht after the 1755 Lisbon earthquake, when six big openings with iron balconies were
also cut in the first body. The wall joining it to the city was pulled down in 1830. Naval museum since 1944. Public
domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 28112279 (catastro): a regular dodecagon, circumradius 8.08 m (15.6 m across the flats;
  Wikipedia gives 15.20 m), one face turned 2° from the river face.
- Heights measured on «Torre del Oro, Guadalquivir, Sevilla.jpg» (taken from a distance along the river, near-frontal,
  scaled by the 15.6 m width of the first body, ±4 %) and checked against the 36.75 m of Wikipedia: first body wall
  head 23.0 m with a Mudéjar band of blind twin arches with small windows at 19.2–21.6 m, a moulded cornice and
  pyramid-capped merlons up to 25.0 m; arched windows at 17.3–18.4 m on every other face, the six 1760 openings with
  their balconies at 10.0–12.6 m on the others, slits between them; second body 5.8 m across, up to 31.2 m, with tall
  blind arches at 25.8–28.6 m, a band of green tiles, a cornice and small square merlons; the 1760 lantern 2.7 m
  across with pilasters and oculi up to 34.5 m, a moulded cornice, the dome of golden tiles, the small square
  lantern on it at 36.75 m and the finial and lightning rod above.
- The site (PNOA orthophoto, OSM): the tower stands on a paved terrace (about 26 × 22 m, its long sides along the
  river) at the level of the riverside walk, a step above it; on the land side (north-east) a brick retaining wall
  holds the Paseo de Colón about 2.7 m higher, and a short raised stub where the old wall met the tower, with the two
  cannons OSM maps on it (nodes 12697153906, 12697156323).

Axes (docs/MODEL_SPEC.md): +Y up, the river face faces +Z (233.3°, south-west, square to the quay's axis 143.3°), +X
to 143.3° (south-east, downstream), origin at the centre of the dodecagon; y = 0 is the floor of the terrace.

    python model_sources/Q943873_torre_del_oro.py   -> models/Q943873/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, extrude, offset, triangulate, fbm, write_glb  # noqa: E402

STONE = np.array((0.83, 0.74, 0.58))     # the Almohad ashlar and rendered rubble
BAND = np.array((0.86, 0.79, 0.65))      # the plastered Mudéjar band
BRICK = np.array((0.74, 0.61, 0.48))     # second body and lantern brickwork
RED = np.array((0.62, 0.36, 0.26))       # brick string courses and arch rims
TILE = np.array((0.25, 0.52, 0.47))      # the band of green tiles
GOLD = np.array((0.88, 0.66, 0.22))      # the golden-tiled dome
DARK = np.array((0.12, 0.10, 0.09))
WOOD = np.array((0.38, 0.24, 0.15))      # the balcony lattices
IRON = np.array((0.10, 0.10, 0.11))
PAVE = np.array((0.70, 0.67, 0.61))
FOUND = -3.0

R1, H1 = 8.08, 23.0                       # first body: circumradius, wall head
R2, H2 = 3.0, 31.2                        # second body
RL, HL = 1.35, 34.5                       # the 1760 lantern
A0 = math.radians(2.0)                    # normal of face 0 (atan2(z, x)); face 3 faces +Z (the river)


def tint(c, v, seed, amp=0.10, freq=0.35):
    n = fbm(v, freq, seed, 3)
    return np.clip(np.asarray(c)[None, :] * (1 - amp / 2 + amp * n[:, None]), 0, 1)


def paint(m, c, seed, amp=0.10, freq=0.35):
    m.c = tint(c, m.v, seed, amp, freq)
    return m


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def dodec(r):
    return [(r * math.cos(A0 + math.pi / 12 + k * math.pi / 6), r * math.sin(A0 + math.pi / 12 + k * math.pi / 6))
            for k in range(12)]


def face_frame(k):
    """Angle of face k's normal, and the yaw that turns a local +Z onto it."""
    a = A0 + k * math.pi / 6
    return a, math.pi / 2 - a


def on_face(m, k, apothem, u=0.0):
    """Put a piece built facing +Z (its back at z = 0) on face k, u metres along the face (to the right)."""
    a, ry = face_frame(k)
    m.R(0, ry, 0)
    nx, nz = math.cos(a), math.sin(a)
    tx, tz = -nz, nx
    return m.T(nx * apothem + tx * u, 0, nz * apothem + tz * u)


def prism_xy(poly, z0, z1, c):
    """A prism from an outline in the (x, y) plane (a window, an arch), from z0 to z1."""
    pts, tris = triangulate([(x, y) for x, y in poly])
    n = len(pts)
    rg = [tuple(p) for p in pts]
    area = sum(rg[i][0] * rg[(i + 1) % n][1] - rg[(i + 1) % n][0] * rg[i][1] for i in range(n))
    side = []
    for i in range(n):
        j = (i + 1) % n
        (xa, ya), (xb, yb) = rg[i], rg[j]
        q = [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]
        f = [(0, 1, 2), (0, 2, 3)] if area > 0 else [(0, 2, 1), (0, 3, 2)]
        side.append(Mesh(q, f, c))
    cap0 = Mesh([(x, y, z0) for x, y in pts], tris if area > 0 else tris[:, ::-1], c)
    cap1 = Mesh([(x, y, z1) for x, y in pts], tris[:, ::-1] if area > 0 else tris, c)
    return merge(side + [cap0, cap1])


def arch(w, y0, y1, n=7):
    """A round-headed opening w wide from y0 to y1 (outline in x, y)."""
    r = w / 2
    yc = y1 - r
    return [(-r, y0)] + [(r * math.cos(t), yc + r * math.sin(t)) for t in np.linspace(math.pi, 0, n)] + [(r, y0)]


def plate(poly, d, c, k, apothem, u=0.0, z0=-0.05):
    return on_face(prism_xy(poly, z0, d, c), k, apothem, u)


def merlon(w, h, t, cap_h, c):
    """A square merlon with a pyramid cap (the Almohad type), standing on y = 0, centred."""
    body = box(w, h, t, c)
    top = cyl(w * 0.7071, 0.0, cap_h, c, 4).R(0, math.pi / 4, 0).S(1, 1, t / w).T(0, h, 0)
    return merge([body, top])


# ── First body (Almohad, 1220–1221) ─────────────────────────────────────────
def first_body():
    parts = []
    P = dodec(R1)
    ap = R1 * math.cos(math.pi / 12)
    body = paint(extrude(P, FOUND, H1, STONE), STONE, 1, 0.14, 0.25)
    k = np.clip(0.90 + 0.10 * (body.v[:, 1] - FOUND) / 8.0, 0.90, 1.0)[:, None]
    body.c = np.clip(body.c * k, 0, 1)
    parts.append(body)
    # a low plinth course at the foot
    parts.append(paint(extrude(offset(P, 0.12), FOUND, 0.45, STONE * 0.93), STONE * 0.93, 2))
    # the Mudéjar band: plastered frame, brick string course under it, moulded cornice over it
    parts.append(paint(extrude(offset(P, 0.04), 19.0, 22.2, BAND, top=False), BAND, 3, 0.08))
    parts.append(extrude(offset(P, 0.09), 19.0, 19.14, RED * 1.05))
    parts.append(paint(extrude(offset(P, 0.18), 22.2, 22.6, BAND * 1.02), BAND * 1.02, 4, 0.06))
    parts.append(extrude(offset(P, 0.10), 22.6, H1, BAND))
    side = 2 * R1 * math.sin(math.pi / 12)
    for f in range(12):
        # two blind arches with a small window in each, inside a recessed frame
        parts.append(plate([(-1.85, 19.3), (-1.85, 21.75), (1.85, 21.75), (1.85, 19.3)], 0.02, STONE * 0.97, f, ap))
        for u in (-0.92, 0.92):
            parts.append(plate(arch(1.45, 19.45, 21.55, 9), 0.09, RED, f, ap, u))
            parts.append(plate(arch(1.2, 19.45, 21.35, 9), 0.11, BAND * 0.92, f, ap, u))
            parts.append(plate(arch(0.48, 19.75, 20.85, 7), 0.13, DARK, f, ap, u))
        if f % 2 == 0:
            # arched windows high up, slits lower down
            parts.append(plate(arch(0.78, 17.3, 18.45, 7), 0.07, DARK, f, ap))
            for y in (6.0, 13.6):
                parts.append(plate([(-0.09, y), (-0.09, y + 1.0), (0.09, y + 1.0), (0.09, y)], 0.07, DARK, f, ap))
        else:
            # the six openings of 1760 with their balconies
            parts.append(plate(arch(1.6, 9.9, 12.9, 9), 0.06, STONE * 0.9, f, ap))
            parts.append(plate(arch(1.3, 10.0, 12.65, 9), 0.08, DARK, f, ap))
            parts.append(on_face(B(-0.8, 0.8, 9.85, 10.8, 0.0, 0.42, WOOD), f, ap))
            parts.append(on_face(B(-0.85, 0.85, 9.75, 9.88, 0.0, 0.5, IRON), f, ap))
            for y in (3.0, 15.6):
                parts.append(plate([(-0.09, y), (-0.09, y + 1.0), (0.09, y + 1.0), (0.09, y)], 0.07, DARK, f, ap))
        if f in (1, 7):
            parts.append(plate(arch(0.7, 2.2, 3.4, 7), 0.07, DARK, f, ap, -1.1))
        # stone spouts under the cornice
        parts.append(on_face(box(0.16, 0.16, 0.7, STONE * 0.95).T(0, 21.95, 0.35), f, ap, side / 2 - 0.15))
        # merlons, two on each face
        for u in (-1.0, 1.0):
            m = merlon(0.95, 1.45, 0.55, 0.6, BAND * 1.03)
            parts.append(on_face(m.T(0, H1, -0.38), f, ap, u))
    # the roof terrace
    parts.append(extrude(offset(P, -0.7), H1 - 0.05, H1 + 0.05, PAVE * 0.95))
    return parts


# ── Second body (Mudéjar, 14th century) ─────────────────────────────────────
def second_body():
    parts = []
    P = dodec(R2)
    ap = R2 * math.cos(math.pi / 12)
    body = paint(extrude(P, H1 - 0.5, H2, BRICK), BRICK, 11, 0.10, 0.6)
    parts.append(body)
    parts.append(extrude(offset(P, 0.05), 29.55, 29.8, TILE))
    parts.append(paint(extrude(offset(P, 0.14), 30.25, 30.6, BRICK * 1.08), BRICK * 1.08, 12, 0.06))
    parts.append(extrude(offset(P, 0.22), 23.0, 23.45, BAND * 0.98))      # its foot on the terrace
    for f in range(12):
        if f % 2 == 0:
            parts.append(plate(arch(1.05, 25.7, 28.75, 9), 0.05, RED, f, ap))
            parts.append(plate(arch(0.85, 25.8, 28.55, 9), 0.07, BRICK * 0.78, f, ap))
            for u in (-0.2, 0.2):
                parts.append(plate(arch(0.24, 26.0, 27.6, 5), 0.09, DARK, f, ap, u))
        else:
            parts.append(plate(arch(0.6, 25.9, 28.0, 7), 0.05, BRICK * 0.82, f, ap))
        for u in (-0.36, 0.36):
            parts.append(on_face(box(0.4, 0.6, 0.3, BRICK * 1.05).T(0, H2, -0.2), f, ap, u))
    parts.append(extrude(offset(P, -0.4), H2 - 0.05, H2 + 0.05, PAVE * 0.9))
    return parts


# ── The 1760 lantern and its golden dome ────────────────────────────────────
def lantern():
    parts = []
    parts.append(paint(lathe([(RL + 0.12, H2), (RL + 0.12, H2 + 0.3), (RL, H2 + 0.4), (RL, HL - 0.1), (RL, HL)],
                              BRICK * 1.04, 20), BRICK * 1.04, 21, 0.08, 0.8))
    for i in range(8):                                                     # pilasters
        a = 2 * math.pi * i / 8 + math.pi / 8
        parts.append(box(0.22, HL - H2 - 0.4, 0.14, BAND).R(0, math.pi / 2 - a, 0)
                     .T(RL * math.cos(a), H2 + 0.4, RL * math.sin(a)))
    for i in range(4):                                                     # oculi
        a = 2 * math.pi * i / 4 + math.pi / 2
        ring = cyl(0.36, 0.36, 0.1, BAND, 12).R(math.pi / 2, 0, 0)
        hole = cyl(0.24, 0.24, 0.14, DARK, 12).R(math.pi / 2, 0, 0)
        for m, d in ((ring, 0.04), (hole, 0.07)):
            parts.append(m.R(0, math.pi / 2 - a + math.pi, 0).T((RL + d) * math.cos(a), 33.4, (RL + d) * math.sin(a)))
    # the moulded cornice, flaring out
    parts.append(lathe([(RL, HL), (RL + 0.25, HL + 0.08), (1.85, HL + 0.25), (1.85, HL + 0.42), (1.6, HL + 0.48),
                        (1.38, HL + 0.5)], BAND, 24))
    # the dome of golden tiles
    prof = [(1.38 * math.cos(t), HL + 0.5 + 1.2 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 7)]
    parts.append(paint(lathe(prof, GOLD, 20), GOLD, 22, 0.12, 2.0))
    top = HL + 1.7                                                          # 36.2
    parts.append(paint(box(0.56, 0.55, 0.56, GOLD * 0.95).T(0, top - 0.02, 0), GOLD * 0.95, 23))
    parts.append(box(0.72, 0.1, 0.72, BAND).T(0, top + 0.53, 0))
    parts.append(cyl(0.45, 0.0, 0.2, DARK * 2, 4).R(0, math.pi / 4, 0).T(0, top + 0.63, 0))
    for y, r in ((top + 0.95, 0.13), (top + 1.25, 0.09)):                  # the iron balls of the finial
        parts.append(lathe([(r * math.sin(t), y - r * math.cos(t)) for t in np.linspace(0, math.pi, 6)], IRON, 8))
    parts.append(cyl(0.035, 0.02, 1.5, IRON, 5).T(0, top + 0.8, 0))         # lightning rod
    return parts


# ── The terrace, the retaining wall to the Paseo de Colón and the wall stub ─
def site():
    parts = []
    X0, X1, Z0, Z1 = -13.8, 12.5, -10.0, 12.0
    # the terrace with a step down to the riverside walk on three sides
    T = [(X0, Z0), (X1, Z0), (X1, Z1), (X0, Z1)]
    parts.append(paint(extrude(T, FOUND, 0.0, PAVE), PAVE, 31, 0.08, 0.5))
    S = [(X0 - 0.45, Z0), (X1 + 0.45, Z0), (X1 + 0.45, Z1 + 0.45), (X0 - 0.45, Z1 + 0.45)]
    parts.append(extrude(S, FOUND, -0.22, PAVE * 0.96))
    S2 = [(X0 - 0.9, Z0), (X1 + 0.9, Z0), (X1 + 0.9, Z1 + 0.9), (X0 - 0.9, Z1 + 0.9)]
    parts.append(extrude(S2, FOUND, -0.45, PAVE * 0.93))
    # the brick retaining wall on the land side, with a parapet and railing at the street level
    WT = 2.7
    parts.append(paint(B(X0 - 0.9, X1 + 0.9, FOUND, WT + 0.55, Z0 - 0.7, Z0, BRICK), BRICK, 32, 0.12, 0.5))
    parts.append(B(X0 - 0.9, X1 + 0.9, WT + 0.55, WT + 0.67, Z0 - 0.75, Z0 + 0.05, BAND))
    parts.append(paint(B(X0 - 0.9, X1 + 0.9, FOUND, WT, Z0 - 3.0, Z0 - 0.7, PAVE * 0.97), PAVE * 0.97, 33, 0.06))
    for x in np.arange(X0 - 0.6, X1 + 0.9, 2.2):                            # pillars of the parapet
        parts.append(B(x - 0.22, x + 0.22, WT + 0.55, WT + 1.05, Z0 - 0.68, Z0 - 0.02, BAND))
    # the stub where the old wall met the tower: a raised walk from the street to the tower, with the cannons
    SX0, SX1 = -3.2, 3.8
    parts.append(paint(B(SX0, SX1, FOUND, WT, Z0 - 0.7, -6.0, BRICK * 0.97), BRICK * 0.97, 34, 0.12, 0.5))
    parts.append(B(SX0 + 0.3, SX1 - 0.3, WT, WT + 0.06, Z0 - 0.4, -6.4, PAVE * 0.95))
    for x in (SX0, SX1 - 0.45):
        parts.append(B(x, x + 0.45, WT, WT + 0.75, Z0 - 0.7, -6.6, BRICK))
        parts.append(B(x - 0.05, x + 0.5, WT + 0.75, WT + 0.85, Z0 - 0.75, -6.6, BAND))
    for x in (-0.3, 1.45):
        parts.append(B(x - 0.35, x + 0.35, WT, WT + 0.45, -9.4, -8.2, WOOD))
        parts.append(cyl(0.2, 0.13, 2.0, IRON, 8).R(math.pi / 2, 0, 0).T(x, WT + 0.6, -9.6))
    return parts


def main():
    out = ROOT / "models" / "Q943873"
    out.mkdir(parents=True, exist_ok=True)
    m = merge(first_body() + second_body() + lantern() + site())
    tris, size = write_glb(out / "model.glb", [("torre_del_oro", m)], roughness=0.9)
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
