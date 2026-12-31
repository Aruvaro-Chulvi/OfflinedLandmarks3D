"""
Torres de Colón (Q2919969), Plaza de Colón, Madrid — built by code, as they are after the 2020–2024 reform.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Antonio Lamela (1926–2017), 1967–1976, a hung structure by Carlos Fernández Casado, Leonardo Fernández
Troyano and Javier Manterola; rebuilt 2020–2024 by Luis Vidal + Architects, who replaced the green crown of the 1990s
with a double prismatic volume. Protected.

Measurements (see meta.json for the sources):
- OpenStreetMap way 336755231 and its parts: two towers of 17.5 × 19.4 m, one turned 90° to the other, 7 m apart and
  9.6 m out of line; 18 hangers per tower (es.wikipedia); a concrete core in each; the podium covers the plot.
- Heights: 116–117 m (es.wikipedia, press on the reform); head beams 86 m (El Mundo 2024). From photos of 2024–2026
  (Wikimedia Commons «Torres de Colón - Madrid - 004/010.jpg»): podium 13 m, hung glass 15–82.5 m with cut corners, an
  open gap under the coffered head slab, frosted parapet to 92 m, dark set-back floor, glass cubes 96.5–116.5 m.

Axes (docs/MODEL_SPEC.md): +Y up, +Z faces 197.5° (Calle de Génova), +X 107.5° (Paseo de la Castellana and the square).
Origin = centroid of the podium, on the ground.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import add, bx, deck, rect, save, side, sides  # noqa: E402
from meshkit import offset  # noqa: E402

CONC = np.array((0.735, 0.685, 0.63))     # the hangers, a warm concrete
SOF = np.array((0.72, 0.67, 0.61))
FROST = np.array((0.68, 0.75, 0.76))
DARK = np.array((0.145, 0.14, 0.145))
GL = np.array((0.22, 0.29, 0.34))         # glass of the shafts
CU = np.array((0.215, 0.26, 0.325))       # glass of the cubes
LINE = np.array((0.13, 0.14, 0.16))
ROOF = np.array((0.50, 0.50, 0.50))
FND = -4.0
rng = np.random.default_rng(1976)
TOWERS = [(-19.2, 0.2, 1.2, 18.7), (7.3, 24.8, -8.2, 11.2)]                       # west and east: x0, x1, z0, z1
SITE = [(4.6, 12.5), (4.6, 19.2), (-27.8, 19.2), (-24.1, 6.2), (-21.2, -3.6), (-21.1, -4.0), (-18.1, -3.2),
        (-13.0, -21.5), (13.4, -17.3), (18.9, -16.4), (25.0, -15.5), (25.0, 11.2)]


def box(x0, x1, z0, z1, d=0.0, ch=0.0):
    """A rectangular plan grown by d, with its corners cut by ch."""
    x0, x1, z0, z1 = x0 - d, x1 + d, z0 - d, z1 + d
    if not ch:
        return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    return [(x0 + ch, z0), (x1 - ch, z0), (x1, z0 + ch), (x1, z1 - ch), (x1 - ch, z1), (x0 + ch, z1), (x0, z1 - ch), (x0, z0 + ch)]


def ringwall(mat, ring, y0, y1, c, w=0.0):
    for a, b, L in sides(ring):
        with side(a, b):
            rect(mat, -L / 2 - w, L / 2 + w, y0, y1, c, w)


def curtain(ring, y0, y1, c, step, rows, line=0.1, mull=True):
    """A glass wall in panels of slightly different tone, with its floor lines and thin posts."""
    for a, b, L in sides(ring):
        n = max(1, round(L / step))
        U, Y = np.linspace(-L / 2, L / 2, n + 1), np.linspace(y0, y1, rows + 1)
        with side(a, b):
            for i in range(n):
                f0 = rng.uniform(0.93, 1.07)
                j = 0
                while j < rows:                                     # some panels show a lit or blind room
                    k = min(rows, j + int(rng.integers(2, 6)))
                    q = rng.random()
                    rect("glass", U[i], U[i + 1], Y[j], Y[k], c * f0 * (1.55 if q > 0.93 else 0.8 if q < 0.1 else 1.0) * rng.uniform(0.95, 1.05))
                    j = k
            for y in Y[1:-1]:
                rect("steel", -L / 2, L / 2, y - line, y + line, LINE, 0.04)
            if mull:
                for u in U[1:-1]:
                    bx("steel", u - 0.05, u + 0.05, y0, y1, 0.0, 0.14, LINE * 1.5, "xXZ")


def tower(x0, x1, z0, z1):
    R = (x0, x1, z0, z1)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    # the core and the hung glass, open under the head
    ringwall("hormigon", box(cx - 4, cx + 4, cz - 4, cz + 4), 12.6, 15.0, SOF * 0.8)
    ringwall("hormigon", box(cx - 4, cx + 4, cz - 4, cz + 4), 82.4, 86.0, SOF * 0.9)
    G = box(*R, -0.55, 1.7)
    add("steel", [(x, 14.2, z) for x, z in G], DARK, (0, -1, 0))
    ringwall("steel", G, 14.2, 15.4, DARK)
    curtain(G, 15.4, 82.6, GL, 3.6, 19, 0.16, False)
    deck("lead", G, 82.4, ROOF * 0.8)
    ringwall("glass", box(*R, -0.62, 1.7), 82.6, 83.5, FROST * 0.8)
    # hangers: 5 on the long faces, 4 on the short ones
    for a, b, L in sides(box(*R)):
        with side(a, b):
            n = 5 if L > 18.5 else 4
            for k in range(n):
                u = (k - (n - 1) / 2) * 3.6
                bx("hormigon", u - 0.32, u + 0.32, 14.0, 86.0, -0.62, 0.2, CONC, "xXzZy")
                for y in np.arange(18.9, 82, 7.07):
                    bx("steel", u - 0.45, u + 0.45, y - 0.12, y + 0.12, -0.5, -0.2, LINE, "Zy")
    # the head: coffered slab, frosted glass parapet
    H = box(*R, 2.4)
    for a, b, L in sides(H):
        with side(a, b):
            rect("hormigon", -L / 2, L / 2, 86.0, 88.6, SOF)
            n = round(L / 2.0)
            for k in range(n):
                u0, u1 = -L / 2 - 0.25 + (L + 0.5) * k / n, -L / 2 - 0.25 + (L + 0.5) * (k + 1) / n
                bx("glass", u0 + 0.03, u1 - 0.03, 87.0, 91.6, 0.1, 0.25, FROST * rng.uniform(0.94, 1.06), "xXzZY")
    nx, nz = 6, 6
    X, Z = np.linspace(x0 - 2.4, x1 + 2.4, nx + 1), np.linspace(z0 - 2.4, z1 + 2.4, nz + 1)
    for i in range(nx):                                             # coffers: panels set up between the ribs
        for j in range(nz):
            bx("hormigon", X[i] + 0.22, X[i + 1] - 0.22, 86.45, 87, Z[j] + 0.22, Z[j + 1] - 0.22, SOF * 0.62, "y")
    for x in X:
        bx("hormigon", max(x - 0.22, X[0]), min(x + 0.22, X[-1]), 86.0, 86.5, Z[0], Z[-1], SOF, "xXy")
    for z in Z:
        bx("hormigon", X[0], X[-1], 86.02, 86.5, max(z - 0.22, Z[0]), min(z + 0.22, Z[-1]), SOF, "zZy")
    deck("lead", H, 88.6, ROOF)
    # the dark set-back floor and the cube
    ringwall("steel", box(*R, -2.2), 88.6, 96.6, DARK * 1.2)
    C = box(*R, 0.8)
    bx("steel", C[0][0], C[1][0], 96.2, 97.0, C[0][1], C[2][1], DARK, "xXzZy")
    curtain(C, 97.0, 116.4, CU, 1.45, 5, 0.09)
    ringwall("steel", box(*R, 0.86), 116.3, 116.9, LINE * 1.5)
    deck("lead", box(*R, 0.86), 116.6, ROOF * 0.9)
    for a, b, L in sides(box(*R, 0.7)):
        with side(b, a):
            rect("steel", -L / 2, L / 2, 116.6, 116.9, LINE * 1.5)
    for u, v, w, d in ((-4.5, -3, 5.5, 4.5), (3.4, 2.4, 6, 5), (3.6, -4.6, 4, 3)):
        bx("steel", cx + u - w / 2, cx + u + w / 2, 116.6, 118.4, cz + v - d / 2, cz + v + d / 2, ROOF * rng.uniform(0.9, 1.25), "xXzZY")


for t in TOWERS:
    tower(*t)
# the glass link between the two towers, darker and set back
A, B = TOWERS
L0 = (A[1] - 0.5, B[0] + 0.5, 1.8, 10.6)
for y0, y1, r, d in ((13.0, 86.0, 21, 0.0), (86.0, 97.0, 3, -0.6), (97.0, 115.6, 5, 0.2)):
    ring = box(L0[0], L0[1], L0[2] - d, L0[3] + d)
    for a, b, L in sides(ring):
        if abs(a[1] - b[1]) < 1e-6:
            with side(a, b):
                Y = np.linspace(y0, y1, r + 1)
                for j in range(r):
                    rect("glass", -L / 2, L / 2, Y[j], Y[j + 1], CU * 0.66 * rng.uniform(0.85, 1.2))
                    rect("steel", -L / 2, L / 2, Y[j] - 0.1, Y[j] + 0.1, LINE, 0.05)
                for u in np.linspace(-L / 2, L / 2, 6)[1:-1]:
                    bx("steel", u - 0.05, u + 0.05, y0, y1, 0, 0.12, LINE, "xXZ")
deck("lead", box(L0[0], L0[1], L0[2] - 0.2, L0[3] + 0.2), 115.6, ROOF * 0.8)

# the podium: set-back ground floor, band of dark glass behind close fins, glass rail on the roof
IN = offset(SITE, -1.6)
for a, b, L in sides(IN):
    with side(a, b):
        rect("glass", -L / 2, L / 2, FND, 5.4, (0.13, 0.15, 0.16))
        rect("sillares", -L / 2, L / 2, FND, 0.9, (0.45, 0.44, 0.43), 0.08)
        n = max(1, round(L / 4.2))
        for k in range(n + 1):
            u = -L / 2 + L * k / n
            bx("hormigon", u - 0.35, u + 0.35, FND, 5.4, 0, 0.5, SOF * 0.85, "xXZ")
for a, b, L in sides(SITE):
    with side(a, b):
        add("hormigon", [(-L / 2, 5.4, 0), (L / 2, 5.4, 0), (L / 2, 5.4, -2.6), (-L / 2, 5.4, -2.6)], SOF * 0.7, (0, -1, 0))
        rect("steel", -L / 2, L / 2, 5.4, 6.0, LINE * 1.3)
        n = max(1, round(L / 2.4))
        for k in range(n):
            u0, u1 = -L / 2 + L * k / n, -L / 2 + L * (k + 1) / n
            for y0, y1 in ((6.0, 9.0), (9.3, 12.4)):
                rect("glass", u0, u1, y0, y1, np.array((0.20, 0.25, 0.25)) * rng.uniform(0.8, 1.35))
            for u in (u0, (u0 + u1) / 2):
                bx("steel", u - 0.06, u + 0.06, 6.0, 12.4, 0, 0.35, LINE * 1.2, "xXZ")
        rect("steel", -L / 2, L / 2, 9.0, 9.3, LINE * 1.2)
        rect("steel", -L / 2, L / 2, 12.4, 13.0, LINE * 1.5, 0.1)
        bx("glass", -L / 2, L / 2, 13.0, 14.0, -0.3, -0.2, FROST, "zZY")
deck("lead", offset(SITE, 0.1), 13.0, ROOF)
save("Q2919969", vary=0.05, look={"glass": {"roughness": 0.2}})
