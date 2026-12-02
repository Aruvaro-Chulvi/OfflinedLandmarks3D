"""
Archivo General de Indias (Q477051), Sevilla — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: the Casa Lonja de Mercaderes, designed by Juan de Herrera (died 1597) for Philip II, begun in 1583–1584
under Juan de Minjares (died 1599), continued by Alonso de Vandelvira, Miguel de Zumárraga and Pedro Sánchez
Falconete, finished in 1646; the Archive of the Indies since 1785 (marble staircase 1787). Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 18536017 (wikidata Q477051): a square of 55.2 × 55.2 m, sides at 152.2° / 62.2°; the main
  door (Avenida de la Constitución 3, the entrance of the archive) is on the side facing 242.2° (west-south-west).
  OSM way 225661634 (barrier=chain): the ring of old columns with chains round the stepped platform (gradas).
- PNOA orthophoto (IGN, CC BY 4.0): the courtyard opening 21.8 × 20.7 m, a little behind the centre; the ring of
  roofs over the courtyard galleries (x −18.0…16.4, z −18.5…15.6) and the outer ranges with the low domed
  extrados of their vaults; in the front range the staircase block, two larger domes and the small square lantern;
  the platform edge about 2.5 m outside the chain ring.
- Heights measured on a near-frontal photo of the main façade (Commons «Fachada del Archivo General de Indias.
  Sevilla..JPG», scaled by the 4.2 m bay of the centre, itself from the oblique aerial «Cathedral and Archivo de
  Indias - Seville.jpg» scaled by the 55.2 m of OSM, ±6 %): platform 1.2 m over the avenue, lower storey with its
  entablature to 7.95, upper storey to 14.0, cornice with modillions 15.45, balustrade 16.45 with balls on
  pedestals, the corner obelisks (rusticated pyramids with a ball and a vane) to about 23.8 m.
- Each façade: 11 bays (2 + 1 + 5 + 1 + 2): brick panels framed by stone pilasters; the wide piers beside the
  doors of 1611 hold a brick strip between two pilasters; small stone tablets over every window; three doors
  (centre and the two of 1611). Courtyard: five bays a side, glazed arches on Tuscan half-columns below, arched
  windows on Ionic half-columns behind a balustrade above, a balustrade with balls on top.
Stone of the Puerto de Santa María / Martelilla (cream), brick, flat roof terraces (azoteas).

Axes (docs/MODEL_SPEC.md): +Y up, the main façade (Avenida de la Constitución) faces +Z, +X points to 152.2°
(south-south-east, Calle Santo Tomás), origin on the ground at the centroid of the OSM outline; y = 0 is the
pavement of the avenue at the foot of the front steps.

    python model_sources/Q477051_archivo_general_de_indias.py   -> models/Q477051/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, quad, tube, extrude, offset, cap, walls, write_glb  # noqa: E402

rng = np.random.default_rng(1584)

# ── Colours ──────────────────────────────────────────────────────────────────
STONE = (0.85, 0.79, 0.67)
STONE_L = (0.90, 0.86, 0.76)
STONE_D = (0.74, 0.69, 0.60)
BRICK = (0.72, 0.42, 0.33)
MARBLE = (0.93, 0.92, 0.89)
GLASS = (0.17, 0.19, 0.21)
WOOD = (0.30, 0.19, 0.12)
IRON = (0.10, 0.10, 0.11)
ROOF_OUT = (0.63, 0.58, 0.52)
ROOF_IN = (0.81, 0.72, 0.59)
DOME = (0.75, 0.60, 0.49)
TILE = (0.70, 0.52, 0.42)
PAVING = (0.72, 0.70, 0.66)
STEP = (0.77, 0.75, 0.70)
POST = (0.71, 0.67, 0.58)
CHAIN = (0.24, 0.17, 0.13)
FLOOR_W, FLOOR_B = (0.90, 0.89, 0.86), (0.26, 0.27, 0.29)
RED, YELLOW, GREEN, WHITE = (0.75, 0.10, 0.10), (0.95, 0.75, 0.10), (0.05, 0.50, 0.25), (0.95, 0.95, 0.93)

FOUND = -3.0
PT = 1.2                    # top of the platform (gradas) over the avenue
H = 27.6                    # half side of the square
ROOF = 15.45                # flat roof / top of the cornice, above the platform
COURT = (-11.1, 10.7, -11.3, 9.4)          # courtyard opening x0, x1, z0, z1
RING = (-18.0, 16.4, -18.5, 15.6)          # roofs of the courtyard galleries
BAYS = [-24.2, -20.0, -14.2, -8.4, -4.2, 0.0, 4.2, 8.4, 14.2, 20.0, 24.2]
PH = 1.45                   # half width of a bay's brick panel
DOORS = (-14.2, 0.0, 14.2)


def tint(c, k=0.012):
    return tuple(np.clip(np.array(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=8, rings=5):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def flat(pts, w, c):
    n = len(pts)
    m = Mesh([(u, y, w) for u, y in pts], [(0, i, i + 1) for i in range(1, n - 1)], c)
    if sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)) < 0:
        m.f = m.f[:, ::-1]
    return m


def arch_pts(u, y0, ys, half, seg=10):
    pts = [(u - half, y0), (u + half, y0)]
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
    return pts


def arc_line(u, ys, r, w, seg=10):
    return [(u + r * math.cos(a), ys + r * math.sin(a), w) for a in np.linspace(0, math.pi, seg + 1)]


def put(m, ang, x, z):
    """Local façade frame (u along, y up, w outwards) -> model: rotate so +w points to ang, then move."""
    return m.R(0, ang, 0).T(x, 0, z)


# ── The outer façades ────────────────────────────────────────────────────────
def pilaster(u, y0, y1, w=0.9, d=0.16, cap_y=0.3):
    return [B(u - w / 2, u + w / 2, y0, y1, -0.05, d, STONE),
            B(u - w / 2 - 0.1, u + w / 2 + 0.1, y1, y1 + cap_y, -0.05, d + 0.1, STONE_L)]


def pier_layout():
    """[(u, kind)] of the piers between the bays: 'n' one pilaster, 'w' pilaster + brick strip + pilaster."""
    out = []
    for a, b in zip(BAYS[:-1], BAYS[1:]):
        out.append(((a + b) / 2, "w" if b - a > 5 else "n", (b - a) - 2 * PH))
    return out


def lower_window(u):
    out = [quad(u, 2.68, 0.0, 1.4, 2.75, "+z", GLASS, eps=0.02)]
    out += [B(u - 0.95, u - 0.7, 1.15, 4.3, -0.05, 0.1, STONE_L), B(u + 0.7, u + 0.95, 1.15, 4.3, -0.05, 0.1, STONE_L),
            B(u - 0.95, u + 0.95, 4.05, 4.3, -0.05, 0.1, STONE_L), B(u - 1.0, u + 1.0, 1.05, 1.3, -0.05, 0.16, STONE_L)]
    for k in range(6):                                         # the iron grille
        out.append(quad(u - 0.6 + k * 0.24, 2.68, 0.05, 0.04, 2.75, "+z", IRON, eps=0.0))
    out += [quad(u, 2.0, 0.05, 1.4, 0.05, "+z", IRON, eps=0.0), quad(u, 3.4, 0.05, 1.4, 0.05, "+z", IRON, eps=0.0)]
    out.append(B(u - 0.85, u + 0.85, 4.9, 5.7, -0.05, 0.06, STONE_L))          # tablet
    return out


def door(u, main=False):
    out = [quad(u, 2.0, 0.0, 2.0, 4.0, "+z", WOOD, eps=0.02),
           B(u - 1.3, u - 1.0, 0.0, 4.3, -0.05, 0.12, MARBLE), B(u + 1.0, u + 1.3, 0.0, 4.3, -0.05, 0.12, MARBLE),
           B(u - 1.3, u + 1.3, 4.0, 4.6, -0.05, 0.12, MARBLE), B(u - 1.5, u + 1.5, 4.6, 4.85, -0.05, 0.3, STONE_L)]
    if main:                                                   # the tapering tablet over the entrance
        out.append(flat([(u - 1.25, 4.85), (u + 1.25, 4.85), (u + 0.95, 6.5), (u - 0.95, 6.5)], 0.06, STONE_L))
        out.append(B(u - 1.1, u + 1.1, 6.5, 6.75, -0.05, 0.2, STONE_L))
        out.append(quad(u, 4.3, 0.13, 1.8, 0.14, "+z", IRON, eps=0.0))        # the lettering
    else:
        out.append(B(u - 0.85, u + 0.85, 5.1, 5.9, -0.05, 0.06, STONE_L))
    return out


def upper_window(u):
    out = [quad(u, 10.28, 0.0, 1.35, 2.45, "+z", GLASS, eps=0.02),
           quad(u, 10.28, 0.03, 0.06, 2.45, "+z", WOOD, eps=0.0), quad(u, 10.6, 0.03, 1.35, 0.06, "+z", WOOD, eps=0.0)]
    out += [B(u - 0.9, u - 0.67, 9.0, 11.72, -0.05, 0.12, STONE_L), B(u + 0.67, u + 0.9, 9.0, 11.72, -0.05, 0.12, STONE_L),
            B(u - 0.9, u + 0.9, 11.5, 11.72, -0.05, 0.12, STONE_L), B(u - 1.0, u + 1.0, 8.85, 9.05, -0.05, 0.2, STONE_L),
            B(u - 0.95, u + 0.95, 11.72, 12.0, -0.05, 0.06, STONE),
            B(u - 1.2, u + 1.2, 12.0, 12.3, -0.05, 0.32, STONE_L)]             # hood cornice
    out.append(B(u - 0.85, u + 0.85, 12.75, 13.5, -0.05, 0.06, STONE_L))       # tablet
    for s in (-1, 1):                                                          # the iron candle brackets
        out.append(B(u + s * 1.15 - 0.03, u + s * 1.15 + 0.03, 9.2, 10.0, 0.0, 0.3, IRON))
    return out


def brick(u, y0, y1, w):
    return quad(u, (y0 + y1) / 2, 0.0, w, y1 - y0, "+z", tint(BRICK, 0.03), eps=0.015)


def facade(main=False):
    out = []
    # brick panels and windows / doors
    for u in BAYS:
        out.append(brick(u, 0.95, 6.45, 2 * PH))
        out.append(brick(u, 8.95, 13.95, 2 * PH))
        out += door(u, main and u == 0.0) if u in DOORS else lower_window(u)
        out += upper_window(u)
    # piers
    for u, kind, wd in pier_layout():
        if kind == "n":
            out += pilaster(u, 0.9, 6.6) + pilaster(u, 8.9, 13.7)
            out.append(B(u - 0.55, u + 0.55, 7.95, 8.9, -0.05, 0.25, STONE))
        else:
            out.append(brick(u, 0.95, 6.45, 0.8))
            out.append(brick(u, 8.95, 13.95, 0.8))
            for s in (-1, 1):
                v = u + s * 0.95
                out += pilaster(v, 0.9, 6.6, w=0.85) + pilaster(v, 8.9, 13.7, w=0.85)
                out.append(B(v - 0.5, v + 0.5, 7.95, 8.9, -0.05, 0.25, STONE))
    for s in (-1, 1):                                          # corner piers: brick strip and a broad pilaster
        out.append(brick(s * 26.0, 0.95, 6.45, 0.5))
        out.append(brick(s * 26.0, 8.95, 13.95, 0.5))
        uc = s * 26.95
        out += [B(uc - 0.65, uc + 0.65, 0.9, 6.6, -0.05, 0.18, STONE), B(uc - 0.75, uc + 0.75, 6.6, 6.9, -0.05, 0.28, STONE_L),
                B(uc - 0.65, uc + 0.65, 7.95, 8.9, -0.05, 0.28, STONE),
                B(uc - 0.65, uc + 0.65, 8.9, 13.7, -0.05, 0.18, STONE), B(uc - 0.75, uc + 0.75, 13.7, 14.0, -0.05, 0.28, STONE_L)]
    # horizontal bands
    L = H + 0.9
    out += [B(-L, L, -0.4, 0.9, -0.05, 0.22, STONE_D),
            B(-L, L, 6.9, 7.25, -0.05, 0.2, STONE_L), B(-L, L, 7.25, 7.55, -0.05, 0.14, STONE),
            B(-L, L, 7.55, 7.75, -0.05, 0.36, STONE_L), B(-L, L, 7.75, 7.95, -0.05, 0.52, STONE_L),
            B(-L, L, 8.7, 8.9, -0.05, 0.2, STONE_L),
            B(-L, L, 14.0, 14.35, -0.05, 0.2, STONE_L), B(-L, L, 14.35, 14.8, -0.05, 0.12, STONE),
            B(-L, L, 14.8, 14.95, -0.05, 0.3, STONE_L),
            B(-L, L, 15.1, 15.28, -0.05, 0.7, STONE_L), B(-L, L, 15.28, ROOF, -0.05, 0.88, STONE_L)]
    for u in np.arange(-H + 0.5, H - 0.3, 0.75):               # modillions
        out.append(B(u - 0.12, u + 0.12, 14.95, 15.1, -0.05, 0.62, STONE_L))
    for u in np.linspace(-22.0, 22.0, 6):                      # stone spouts
        out.append(cyl(0.09, 0.09, 1.0, STONE_D, 5).R(math.pi / 2, 0, 0).T(u, 15.0, 0.6))
    # balustrade with pedestals and balls over the pilasters
    ped = [v for u, kind, wd in pier_layout() for v in ((u,) if kind == "n" else (u - 0.95, u + 0.95))]
    ped += [-26.95, 26.95]
    out += [B(-H, H, ROOF, ROOF + 0.2, -0.45, 0.05, STONE_L), B(-H, H, ROOF + 0.8, ROOF + 1.0, -0.5, 0.1, STONE_L)]
    pset = sorted(ped)
    for u in np.arange(-H + 0.4, H - 0.3, 0.33):
        if min(abs(u - p) for p in pset) < 0.5:
            continue
        out.append(B(u - 0.08, u + 0.08, ROOF + 0.2, ROOF + 0.8, -0.28, -0.12, STONE_L))
    for u in pset:
        if abs(u) > 26:
            continue                                           # the corners carry the obelisks
        out += [B(u - 0.35, u + 0.35, ROOF, ROOF + 1.05, -0.55, 0.15, STONE_L),
                B(u - 0.25, u + 0.25, ROOF + 1.05, ROOF + 1.2, -0.45, 0.05, STONE_L),
                sphere(0.28, STONE_L).T(u, ROOF + 1.48, -0.2)]
    if main:                                                   # the two flags over the centre window
        for s, cols in ((-1, (RED, YELLOW, RED)), (1, (GREEN, WHITE, GREEN))):
            base = (s * 0.5, 9.4, 0.15)
            top = (s * 1.0, 12.0, 1.4)
            out.append(tube([base, top], 0.03, IRON, 4))
            h = [0.0, -0.35, -0.95, -1.3]
            for k in range(3):
                out.append(B(-0.03, 0.03, h[k + 1], h[k], 0.0, 0.85, cols[k]).T(*top).T(0, -0.05, -0.85))
    return merge(out)


# ── The courtyard ────────────────────────────────────────────────────────────
def court_face(L):
    out = []
    n = 5
    bw = L / n
    piers = [-L / 2 + bw * i for i in range(n + 1)]
    cen = [-L / 2 + bw * (i + 0.5) for i in range(n)]
    # lower arcade: glazed arches
    for u in cen:
        half = (bw - 1.3) / 2
        out.append(flat(arch_pts(u, 0.0, 4.3, half), 0.02, GLASS))
        out.append(tube(arc_line(u, 4.3, half + 0.12, 0.06), 0.13, STONE_L, 4))
        out.append(quad(u, 2.4, 0.05, 0.06, 4.6, "+z", IRON, eps=0.0))
        out.append(quad(u, 3.2, 0.05, 2 * half, 0.06, "+z", IRON, eps=0.0))
        out.append(B(u - 0.25, u + 0.25, 4.3 + half - 0.1, 4.3 + half + 0.5, -0.05, 0.2, STONE_L))   # keystone
        # upper storey: arched window behind a balustrade
        hu = (bw - 1.5) / 2
        out.append(flat(arch_pts(u, 7.95, 10.9, hu), 0.02, GLASS))
        out.append(tube(arc_line(u, 10.9, hu + 0.1, 0.05), 0.11, STONE_L, 4))
        out.append(quad(u, 9.4, 0.05, 0.05, 3.0, "+z", IRON, eps=0.0))
        out.append(B(u - bw / 2 + 0.4, u + bw / 2 - 0.4, 6.9, 7.1, -0.05, 0.4, STONE_L))
        out.append(B(u - bw / 2 + 0.4, u + bw / 2 - 0.4, 7.85, 8.0, -0.05, 0.42, STONE_L))
        for v in np.arange(u - bw / 2 + 0.65, u + bw / 2 - 0.5, 0.3):
            out.append(B(v - 0.07, v + 0.07, 7.1, 7.85, 0.12, 0.28, STONE_L))
    for i, u in enumerate(piers):
        end = i in (0, n)
        out.append(B(u - 0.65, u + 0.65, 0.0, 6.2, -0.05, 0.1, STONE))
        out.append(B(u - 0.8, u + 0.8, 4.1, 4.3, -0.05, 0.2, STONE_L) if not end else B(u - 0.65, u + 0.65, 4.1, 4.3, -0.05, 0.14, STONE_L))
        out.append(B(u - 0.45, u + 0.45, 0.0, 0.5, -0.05, 0.45, STONE_L))
        out.append(cyl(0.3, 0.27, 5.2, STONE, 8).T(u, 0.5, 0.12))                       # Tuscan half-column
        out.append(B(u - 0.42, u + 0.42, 5.7, 6.0, -0.05, 0.48, STONE_L))
        out.append(B(u - 0.45, u + 0.45, 6.9, 8.0, -0.05, 0.46, STONE))                  # pedestal
        out.append(B(u - 0.6, u + 0.6, 8.0, 13.0, -0.05, 0.1, STONE))
        out.append(cyl(0.26, 0.23, 4.6, STONE, 8).T(u, 8.1, 0.12))                       # Ionic half-column
        out.append(B(u - 0.4, u + 0.4, 12.7, 13.0, -0.05, 0.45, STONE_L))
    out += [B(-L / 2, L / 2, 6.0, 6.35, -0.05, 0.22, STONE_L), B(-L / 2, L / 2, 6.35, 6.7, -0.05, 0.14, STONE),
            B(-L / 2, L / 2, 6.7, 6.9, -0.05, 0.42, STONE_L),
            B(-L / 2, L / 2, 13.0, 13.35, -0.05, 0.2, STONE_L), B(-L / 2, L / 2, 13.35, 14.6, -0.05, 0.12, STONE),
            B(-L / 2, L / 2, 14.6, 14.9, -0.05, 0.36, STONE_L), B(-L / 2, L / 2, 14.9, ROOF, -0.05, 0.62, STONE_L)]
    # top balustrade towards the courtyard
    out += [B(-L / 2, L / 2, ROOF, ROOF + 0.2, -0.4, 0.05, STONE_L), B(-L / 2, L / 2, ROOF + 0.75, ROOF + 0.92, -0.45, 0.1, STONE_L)]
    for v in np.arange(-L / 2 + 0.6, L / 2 - 0.4, 0.33):
        if min(abs(v - p) for p in piers) < 0.45:
            continue
        out.append(B(v - 0.07, v + 0.07, ROOF + 0.2, ROOF + 0.75, -0.26, -0.12, STONE_L))
    for u in piers[1:-1]:
        out += [B(u - 0.3, u + 0.3, ROOF, ROOF + 1.0, -0.5, 0.12, STONE_L), sphere(0.25, STONE_L).T(u, ROOF + 1.25, -0.2)]
    return merge(out)


def courtyard():
    x0, x1, z0, z1 = COURT
    xm, zm = (x0 + x1) / 2, (z0 + z1) / 2
    out = [put(court_face(x1 - x0), 0.0, xm, z0), put(court_face(x1 - x0), math.pi, xm, z1),
           put(court_face(z1 - z0), math.pi / 2, x0, zm), put(court_face(z1 - z0), -math.pi / 2, x1, zm)]
    for p in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):          # corner balls
        out.append(B(p[0] - 0.45, p[0] + 0.45, ROOF, ROOF + 1.0, p[1] - 0.45, p[1] + 0.45, STONE_L))
        out.append(sphere(0.25, STONE_L).T(p[0], ROOF + 1.25, p[1]))
    # the chequered marble floor
    t = 1.25
    nx, nz = int(round((x1 - x0) / t)), int(round((z1 - z0) / t))
    tx, tz = (x1 - x0) / nx, (z1 - z0) / nz
    for i in range(nx):
        for j in range(nz):
            c = FLOOR_W if (i + j) % 2 == 0 else FLOOR_B
            out.append(quad(x0 + (i + 0.5) * tx, 0.05, z0 + (j + 0.5) * tz, tx, tz, "+y", c, eps=0.0))
    return merge(out)


# ── Roofs ────────────────────────────────────────────────────────────────────
def dome_cap(R, rise, c, seg=16, rings=5):
    prof = [(R * math.cos(a), rise * math.sin(a)) for a in np.linspace(0, math.pi / 2, rings + 1)]
    prof[-1] = (0.0, rise)
    return lathe(prof, c, seg)


def obelisk():
    """The rusticated obelisk of a corner: pedestal, six courses of a pyramid, the ball and the iron vane."""
    out = [B(-0.95, 0.95, 0.0, 1.35, -0.95, 0.95, STONE_L), B(-1.05, 1.05, 1.35, 1.55, -1.05, 1.05, STONE_L)]
    y, hw = 1.55, 0.78
    for k in range(6):
        h = 0.85
        top = hw - 0.09
        out.append(cyl(hw * math.sqrt(2), top * math.sqrt(2), h, STONE if k % 2 else STONE_L, 4).R(0, math.pi / 4, 0).T(0, y, 0))
        out.append(cyl((hw + 0.06) * math.sqrt(2), (hw + 0.06) * math.sqrt(2), 0.12, STONE_L, 4).R(0, math.pi / 4, 0).T(0, y, 0))
        y += h
        hw = top - 0.02
    out.append(cyl(hw * math.sqrt(2), 0.02, 0.5, STONE, 4).R(0, math.pi / 4, 0).T(0, y, 0))
    out.append(sphere(0.24, STONE_L).T(0, y + 0.55, 0))
    out.append(B(-0.025, 0.025, y + 0.75, y + 2.0, -0.025, 0.025, IRON))
    out.append(B(-0.3, 0.3, y + 1.6, y + 1.65, -0.02, 0.02, IRON))
    out.append(B(0.0, 0.55, y + 1.75, y + 1.95, -0.01, 0.01, IRON))
    return merge(out)


def lantern():
    """The small square lantern over the front range (seen over the main façade, right of the door)."""
    out = [B(-2.0, 2.0, ROOF, 19.2, -2.0, 2.0, STONE)]
    for ang in (0, math.pi / 2, math.pi, -math.pi / 2):
        f = [flat(arch_pts(0, 16.3, 17.9, 0.65), 0.02, GLASS), tube(arc_line(0, 17.9, 0.78, 0.06), 0.09, STONE_L, 4)]
        f += [B(-2.05, -1.55, ROOF, 19.2, -0.05, 0.12, STONE_L), B(1.55, 2.05, ROOF, 19.2, -0.05, 0.12, STONE_L)]
        out.append(put(merge(f), ang, 2.0 * math.sin(ang), 2.0 * math.cos(ang)))
    out += [B(-2.3, 2.3, 19.2, 19.6, -2.3, 2.3, STONE_L), B(-1.7, 1.7, 19.6, 20.0, -1.7, 1.7, STONE)]
    out.append(dome_cap(1.6, 0.9, DOME, 12, 4).T(0, 20.0, 0))
    out.append(sphere(0.2, STONE_L).T(0, 21.1, 0))
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(sphere(0.22, STONE_L).T(sx * 2.05, 19.85, sz * 2.05))
    return merge(out)


def roofs():
    out = []
    y = ROOF
    rx0, rx1, rz0, rz1 = RING
    x0, x1, z0, z1 = COURT
    # inner ring over the galleries (paler), a low parapet round it
    out.append(cap(rect(rx0, rx1, rz0, rz1), y + 0.03, ROOF_IN, holes=[rect(x0 - 0.4, x1 + 0.4, z0 - 0.4, z1 + 0.4)]))
    out.append(extrude(rect(rx0 - 0.15, rx1 + 0.15, rz0 - 0.15, rz1 + 0.15), y, y + 0.55, STONE,
                       holes=[rect(rx0 + 0.15, rx1 - 0.15, rz0 + 0.15, rz1 - 0.15)]))
    # the low extrados of the vaults of the outer ranges
    def caps(cx, cz, R, rise=0.3):
        out.append(dome_cap(R, rise, tint((0.66, 0.61, 0.55), 0.02), 14, 3).T(cx, y, cz))
    for cx in np.linspace(-H + 4.6, H - 4.6, 6):               # back range
        caps(cx, (-H + rz0) / 2, 4.1)
    for cz in np.linspace(rz0 + 4.2, rz1 - 4.2, 4):            # side ranges
        caps((-H + rx0) / 2, cz, 4.1)
        caps((H + rx1) / 2, cz, 4.3)
    fz = (rz1 + H) / 2 - 0.8                                   # front range: domes, staircase block, lantern
    caps(-23.6, fz, 3.6)
    caps(2.0, fz, 3.8)
    out.append(cyl(4.7, 4.7, 0.7, STONE, 20).T(-6.6, y, fz))
    out.append(dome_cap(4.6, 2.3, DOME, 20, 6).T(-6.6, y + 0.7, fz))
    out.append(cyl(4.2, 4.2, 0.4, STONE, 18).T(21.7, y, fz))
    out.append(dome_cap(4.1, 1.6, DOME, 18, 5).T(21.7, y + 0.4, fz))
    # the block over the grand staircase, with a low hipped tile roof
    bx0, bx1, bz0, bz1 = -19.7, -11.5, rz1, 25.8
    out.append(B(bx0, bx1, y, 18.6, bz0, bz1, STONE))
    out.append(B(bx0 - 0.15, bx1 + 0.15, 18.4, 18.7, bz0 - 0.15, bz1 + 0.15, STONE_L))
    out.append(quad((bx0 + bx1) / 2, 17.2, bz1, 1.2, 1.3, "+z", GLASS, eps=0.03))
    cx, cz = (bx0 + bx1) / 2, (bz0 + bz1) / 2
    hx, hz = (bx1 - bx0) / 2 + 0.2, (bz1 - bz0) / 2 + 0.2
    out.append(lathe([(1.0, 0.0), (0.0, 1.4)], TILE, 4).R(0, math.pi / 4, 0)
               .S(hx * math.sqrt(2), 1, hz * math.sqrt(2)).T(cx, 18.7, cz))
    out.append(lantern().T(9.0, 0, fz + 0.5))
    # the corner obelisks
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(obelisk().T(sx * (H - 0.75), y, sz * (H - 0.75)))
    return merge(out)


# ── Platform (gradas), columns and chains ───────────────────────────────────
CHAIN_RING = [(-33.5, 30.7), (-33.5, 0.1), (-33.4, -28.1), (-33.3, -29.9), (-32.7, -31.6), (-31.6, -33.0), (-30.2, -34.0),
              (-28.7, -34.5), (-27.0, -34.6), (31.9, -34.5), (31.6, 27.3), (30.4, 30.0), (26.7, 31.1)]


def platform():
    out = []
    top = PT
    out.append(extrude(offset(CHAIN_RING, 0.5), FOUND, top, STONE_D, top_c=PAVING))
    for k in range(1, 7):
        out.append(extrude(offset(CHAIN_RING, 0.5 + 0.35 * k), FOUND, top - 0.2 * k, STONE_D,
                           top_c=STEP if k % 2 else (0.72, 0.70, 0.65)))
    # old columns with chains, every ~3.6 m along the OSM chain ring
    P = np.array(CHAIN_RING + [CHAIN_RING[0]], float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = int(s[-1] / 3.6)
    pts = []
    for k in range(n):
        d = s[-1] * k / n
        i = min(np.searchsorted(s, d, side="right") - 1, len(seg) - 1)
        t = (d - s[i]) / seg[i]
        pts.append(P[i] + (P[i + 1] - P[i]) * t)
    for k, p in enumerate(pts):
        out.append(cyl(0.24, 0.22, 1.25, tint(POST, 0.03), 8).T(p[0], top, p[1]))
        out.append(cyl(0.27, 0.27, 0.12, CHAIN, 8).T(p[0], top + 1.05, p[1]))
        q = pts[(k + 1) % len(pts)]
        line = [(p[0] + (q[0] - p[0]) * t, top + 1.1 - 0.45 * math.sin(math.pi * t), p[1] + (q[1] - p[1]) * t)
                for t in np.linspace(0, 1, 6)]
        out.append(tube(line, 0.035, CHAIN, 3))
    return merge(out)


# ── The building ─────────────────────────────────────────────────────────────
def building():
    x0, x1, z0, z1 = COURT
    sq = rect(-H, H, -H, H)
    parts = [extrude(sq, FOUND, PT + ROOF, STONE, holes=[rect(x0, x1, z0, z1)], top_c=ROOF_OUT)]
    fac = [put(facade(main=True), 0.0, 0, H), put(facade(), math.pi / 2, H, 0),
           put(facade(), math.pi, 0, -H), put(facade(), -math.pi / 2, -H, 0)]
    parts += [f.T(0, PT, 0) for f in fac]
    parts.append(courtyard().T(0, PT, 0))
    parts.append(roofs().T(0, PT, 0))
    return merge(parts)


def main():
    out = ROOT / "models" / "Q477051"
    out.mkdir(parents=True, exist_ok=True)
    bld = building()
    plat = platform()
    tris, size = write_glb(out / "model.glb", [("archivo_general_de_indias", bld), ("gradas", plat)], roughness=0.9)
    allv = np.vstack([bld.v, plat.v])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
