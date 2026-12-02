"""
Real Casa de Correos (Q9067027), Puerta del Sol, Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Jacques (Jaime) Marquet (died 1782), 1766–1768, after the first project of Ventura Rodríguez
(died 1785); sculpture by Antonio Primo. The clock tower with the clock of José Rodríguez Losada (died 1870)
was inaugurated on 19 November 1866. Today the seat of the President of the Community of Madrid. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 4098953 (wikidata Q9067027): outline 69.8 × 50.3 m, long axis at 83.1°, so the main
  façade on the Puerta del Sol faces 353.1°. The outline has corner pavilions standing out 0.3 m on every side
  with rounded corners (radius ~1 m), a central body 13.1 m wide standing out 0.3 m on the main façade, and the
  courtyard area 41.1 × 21.7 m in the middle — the two courtyards of Marquet, separated by the central range,
  covered in the 1996–1998 works by one glass roof of ten hipped strips (the building:parts of the relation,
  confirmed by the PNOA orthophoto). building:parts also give the raised attic of the central body (13.1 × 8.3 m)
  and the clock tower (5.1 × 5.1 m) with its round lantern (Ø ~4 m).
- Heights measured on a near-frontal photo of the main façade (Wikimedia Commons «Spain-32 - Casa de Correos
  (2218072087).jpg», scaled by the 13.1 m of the central body, ±5 %): granite plinth 0.7 m, ground floor windows
  0.9–3.3, door arch 5.9, mezzanine windows 4.9–6.4, main floor balcony 8.0 and windows to 11.5, main cornice
  14.4, frieze with brick panels and top cornice 16.3 m; pediment apex 17.5; attic of the central body 20.0;
  clock tower cornice 26.4, its small pediments 27.3, the iron lantern with the bells and the time ball, dome top
  31.0, weather vane 32.7 m. Tile roof: eave 16.3, ridge ~19 m (orthophoto: ridge 7.8 m in from the street).
- Bays: main façade 2 + 5 + 3 + 5 + 2 (stone corner pavilions, brick-panelled wings, stone central body with the
  arched door, the Hercules mask, the long balcony on lion-head corbels and the pediment with the royal arms);
  side façades 2 + 8 + 2; rear façade 2 + 13 + 2.
- The paved strip of the Puerta del Sol in front of the façade (9 m) with the Kilómetro Cero plaque (OSM node
  574669230, 6.9 m in front of the door) is included.
Brick of the Jarama and white Colmenar limestone; granite plinth; Arab tiles; iron and slate for the lantern.

Axes (docs/MODEL_SPEC.md): +Y up, the main façade (Puerta del Sol) faces +Z, +X points to 263.1° (west), origin
on the ground at the centroid of the OSM outline; y = 0 is the pavement in front of the main door.

    python model_sources/Q9067027_real_casa_de_correos.py   -> models/Q9067027/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, quad, tube, extrude, offset, write_glb  # noqa: E402

rng = np.random.default_rng(1768)

# ── Colours ──────────────────────────────────────────────────────────────────
STONE = (0.86, 0.84, 0.785)        # Colmenar limestone
STONE_L = (0.91, 0.895, 0.85)      # cornices, frames, sculpture
GRANITE = (0.62, 0.61, 0.58)       # plinth, foundations
BRICK = (0.72, 0.30, 0.17)         # Jarama brick panels
TILE = (0.64, 0.38, 0.26)          # Arab tiles, outer slopes
TILE_IN = (0.70, 0.52, 0.40)       # inner slopes (paler in the orthophoto)
GLASS = (0.24, 0.28, 0.29)
GLASS_ROOF = (0.64, 0.71, 0.74)
WHITE = (0.93, 0.93, 0.91)
IRON = (0.10, 0.10, 0.11)
SLATE = (0.22, 0.24, 0.25)         # dome of the lantern
DOOR = (0.20, 0.15, 0.11)
GOLD = (0.86, 0.68, 0.22)
BRONZE = (0.55, 0.42, 0.22)
PAVING = (0.66, 0.645, 0.61)
RED, YELLOW, BLUE, CRIMSON = (0.75, 0.10, 0.10), (0.95, 0.75, 0.10), (0.10, 0.20, 0.55), (0.78, 0.08, 0.12)

FOUND = -3.0

# ── Plan (OSM relation 4098953 in the axes of heading 353.1, squared and made symmetric, ±0.2 m) ─────────
XP, XW = 34.88, 34.56       # side faces of the pavilions / of the side wings
ZP, ZW, ZC = 25.15, 24.82, 25.10   # front of the pavilions / of the wings / of the central body
ZBW = -24.90                # rear wing
XPV, ZPV = 26.5, 16.72      # where the pavilions start, on the long and on the short façades
XC = 6.53                   # half-width of the central body
RC = 1.0                    # rounded corners of the pavilions
COURT = [(-20.43, -10.93), (20.63, -10.93), (20.63, 10.80), (-20.43, 10.80)]

# ── Heights ──────────────────────────────────────────────────────────────────
Y_PL = 0.7
Y_COR0, Y_COR = 13.6, 14.4         # main cornice
Y_FR = 15.8                        # top of the frieze
Y_EAVE = 16.3                      # top cornice = eave
Y_RIDGE = 19.0
Y_CIN = 17.6                       # roof edge at the courtyard
Y_GLASS0, Y_GLASS1 = 16.1, 17.2


def arc(cx, cz, a0, a1, n=5):
    return [(cx + RC * math.cos(a), cz + RC * math.sin(a)) for a in np.linspace(a0, a1, n)]


def outline():
    h = math.pi / 2
    P = [(XW, -ZPV), (XW, ZPV), (XP, ZPV)]
    P += arc(XP - RC, ZP - RC, 0, h)
    P += [(XPV, ZP), (XPV, ZW), (XC, ZW), (XC, ZC), (-XC, ZC), (-XC, ZW), (-XPV, ZW), (-XPV, ZP)]
    P += arc(-XP + RC, ZP - RC, h, 2 * h)
    P += [(-XP, ZPV), (-XW, ZPV), (-XW, -ZPV), (-XP, -ZPV)]
    P += arc(-XP + RC, -ZP + RC, 2 * h, 3 * h)
    P += [(-XPV, -ZP), (-XPV, ZBW), (XPV, ZBW), (XPV, -ZP)]
    P += arc(XP - RC, -ZP + RC, 3 * h, 4 * h)
    P += [(XP, -ZPV)]
    out = []
    for p in P:                                   # drop repeated points
        if not out or abs(out[-1][0] - p[0]) + abs(out[-1][1] - p[1]) > 1e-6:
            out.append(p)
    if abs(out[0][0] - out[-1][0]) + abs(out[0][1] - out[-1][1]) < 1e-6:
        out.pop()
    return out


OUT = outline()


def tint(c, k=0.012):
    return tuple(np.clip(np.array(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def prism(pts, w0, w1, c):
    """A convex profile pts [(u, y)] in the façade plane, extruded from w0 to w1 (outwards)."""
    n = len(pts)
    if sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)) < 0:
        pts = pts[::-1]
    V, F = [], []
    for w in (w0, w1):
        V += [(u, y, w) for u, y in pts]
    F += [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    F += [(0, i + 1, i) for i in range(1, n - 1)]
    m = Mesh(V, F, c)
    sides = []
    for i in range(n):
        (u0, y0), (u1, y1) = pts[i], pts[(i + 1) % n]
        sides.append(Mesh([(u0, y0, w0), (u1, y1, w0), (u1, y1, w1), (u0, y0, w1)], [(0, 1, 2), (0, 2, 3)], c))
    return merge([m] + sides)


def arch_pts(u, y0, ys, half, seg=10):
    pts = [(u - half, y0), (u + half, y0)]
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
    return pts


def flat(pts, w, c):
    n = len(pts)
    m = Mesh([(u, y, w) for u, y in pts], [(0, i, i + 1) for i in range(1, n - 1)], c)
    if sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)) < 0:
        m.f = m.f[:, ::-1]
    return m


# ── Façade frame: local u along the façade, y up, w outwards; F = +z (main), B = −z, R = +x, L = −x ────
def place(m, face, d):
    if face == "F":
        return m.T(0, 0, d)
    if face == "B":
        return m.R(0, math.pi, 0).T(0, 0, d)
    if face == "R":
        return m.R(0, math.pi / 2, 0).T(d, 0, 0)
    return m.R(0, -math.pi / 2, 0).T(d, 0, 0)


def local_range(face, a, b):
    return (a, b) if face in ("F", "L") else (-b, -a)


# ── Pieces of the elevations (local coordinates) ────────────────────────────
def window(u, y0, y1, w, t=0.22, depth=0.16, fc=STONE_L, glass=GLASS, sill=True):
    hw = w / 2
    out = [quad(u, (y0 + y1) / 2, 0.0, w, y1 - y0, "+z", glass, eps=0.02),
           B(u - hw - t, u - hw, y0, y1 + t, -0.05, depth, fc),
           B(u + hw, u + hw + t, y0, y1 + t, -0.05, depth, fc),
           B(u - hw, u + hw, y1, y1 + t, -0.05, depth, fc)]
    if sill:
        out.append(B(u - hw - t - 0.08, u + hw + t + 0.08, y0 - 0.16, y0, -0.05, depth + 0.08, fc))
    return out


def grille(u, y0, y1, w, n=6):
    out = [quad(u, y0 + 0.1, 0.07, w, 0.06, "+z", IRON, eps=0.0), quad(u, y1 - 0.1, 0.07, w, 0.06, "+z", IRON, eps=0.0)]
    for k in range(n):
        uu = u - w / 2 + (k + 0.5) * w / n
        out.append(quad(uu, (y0 + y1) / 2, 0.07, 0.04, y1 - y0, "+z", IRON, eps=0.0))
    return out


def balcony(u0, u1, y, depth, h=0.95, n=None, sides=True):
    """Stone slab with an iron railing (front and both ends), seen as flat strips."""
    out = [B(u0, u1, y - 0.18, y, -0.05, depth, STONE_L)]
    n = n or max(3, int((u1 - u0) / 0.22))
    wf = depth - 0.04
    out.append(quad((u0 + u1) / 2, y + h - 0.03, wf, u1 - u0, 0.06, "+z", IRON, eps=0.0))
    out.append(quad((u0 + u1) / 2, y + 0.12, wf, u1 - u0, 0.05, "+z", IRON, eps=0.0))
    for uu in np.linspace(u0 + 0.04, u1 - 0.04, n):
        out.append(quad(uu, y + h / 2, wf, 0.035, h, "+z", IRON, eps=0.0))
    if sides:
        for uu, nrm in ((u0 + 0.03, "-x"), (u1 - 0.03, "+x")):
            out.append(quad(uu, y + h - 0.03, wf / 2, wf, 0.06, nrm, IRON, eps=0.0))
            out.append(quad(uu, y + h / 2, wf / 2, 0.04, h, nrm, IRON, eps=0.0))
    return out


def brick(u, y0, y1, w):
    return quad(u, (y0 + y1) / 2, 0.0, w, y1 - y0, "+z", tint(BRICK, 0.03), eps=0.025)


def bay(u, bw, bricks=True):
    """One bay of the wings and pavilions: barred ground-floor window, mezzanine and main floor with balconies."""
    out = []
    out += window(u, 0.9, 3.3, 1.5) + grille(u, 0.9, 3.3, 1.5)
    out += window(u, 4.95, 6.4, 1.3, t=0.18)
    out += balcony(u - 0.9, u + 0.9, 4.95, 0.42, h=0.75, n=8)
    out += window(u, 8.15, 11.5, 1.6)
    out += balcony(u - 1.05, u + 1.05, 8.1, 0.55, h=0.95, n=10)
    out.append(B(u - 1.15, u + 1.15, 11.72, 11.95, -0.05, 0.3, STONE_L))          # hood moulding
    if bricks:
        out.append(brick(u, 12.15, 12.95, bw - 1.3))
        out.append(brick(u, 14.85, 15.45, min(2.4, bw - 1.4)))
    else:
        out.append(B(u - 1.2, u + 1.2, 14.8, 15.5, -0.05, 0.06, STONE_L))         # stone panel in the frieze
    return out


def bay_edges(u, bricks=True):
    """The brick strips between two windows (the stone frame is the wall itself)."""
    if not bricks:
        return []
    return [brick(u, 0.95, 3.65, 1.0), brick(u, 4.75, 6.75, 1.0), brick(u, 8.05, 12.95, 1.0)]


def run(face, d, a, b, n, kind="wing", door=None):
    ua, ub = local_range(face, a, b)
    step = (ub - ua) / n
    centres = [ua + step * (i + 0.5) for i in range(n)]
    bricks = kind == "wing"
    out = []
    for k, c in enumerate(centres):
        if door is not None and k == door:
            out += [prism(arch_pts(c, 0.0, 3.4, 1.55), -0.05, 0.14, STONE_L), flat(arch_pts(c, 0.0, 3.4, 1.25), 0.16, DOOR)]
            out += window(c, 8.15, 11.5, 1.6) + balcony(c - 1.05, c + 1.05, 8.1, 0.55, n=10)
            out.append(B(c - 1.15, c + 1.15, 11.72, 11.95, -0.05, 0.3, STONE_L))
        else:
            out += bay(c, step, bricks)
    if bricks:
        for e in [ua + step * i for i in range(n + 1)]:
            e = min(max(e, ua + 0.6), ub - 0.6)
            out += bay_edges(e)
    else:                                                                 # stone quoins of the pavilions
        for e in (ua + 0.35, ub - 0.35):
            for y in np.arange(Y_PL, Y_COR0 - 0.5, 0.9):
                out.append(B(e - 0.35, e + 0.35, y, y + 0.72, -0.05, 0.05, STONE_L))
    return place(merge(out), face, d)


# ── The central body of the main façade ──────────────────────────────────────
def central():
    out = []
    # rusticated ground floor and mezzanine: horizontal joints
    for y in np.arange(1.25, 7.6, 0.55):
        out.append(quad(0, y, 0.0, 2 * XC - 0.1, 0.06, "+z", tint((0.70, 0.68, 0.63), 0.01), eps=0.02))
    # main door: arch, voussoirs, keystone with the Hercules mask
    out += [prism(arch_pts(0, 0.0, 4.4, 1.85), -0.05, 0.12, STONE_L), flat(arch_pts(0, 0.0, 4.4, 1.5), 0.14, DOOR)]
    out.append(B(-0.45, 0.45, 5.9, 7.3, -0.05, 0.35, STONE_L))
    out.append(sphere(0.55, STONE_L, 10, 6).S(1.0, 1.25, 0.45).T(0, 6.6, 0.38))
    for s in (-1, 1):
        out += window(s * 4.25, 1.0, 3.6, 1.4) + grille(s * 4.25, 1.0, 3.6, 1.4)
        out.append(B(s * 4.25 - 1.0, s * 4.25 + 1.0, 4.85, 6.3, -0.05, 0.06, STONE_L))       # blind panel of the mezzanine
    # lion-head corbels under the balcony
    for u in (-5.6, -2.0, 2.0, 5.6):
        out.append(B(u - 0.32, u + 0.32, 5.4, 7.75, -0.05, 0.55, STONE_L))
        out.append(sphere(0.3, STONE_L, 8, 5).S(1, 1.1, 0.6).T(u, 6.9, 0.6))
    out += balcony(-6.1, 6.1, 8.0, 1.25, h=1.05, n=56)
    for u in (-4.0, 0.0, 4.0):
        out += window(u, 8.3, 11.7, 1.7)
        out.append(B(u - 1.0, u + 1.0, 12.2, 12.75, -0.05, 0.18, STONE_L))                 # garland
    # flags: Community of Madrid, Spain, European Union
    for u, cols, tilt in ((-0.75, (CRIMSON,), -0.35), (0.0, (RED, YELLOW, RED), 0.0), (0.75, (BLUE,), 0.35)):
        y0, L = 9.0, 4.2
        top = (u + L * math.sin(tilt), y0 + L * math.cos(tilt) * 0.9, 1.0 + L * 0.42)
        out.append(tube([(u, y0, 1.0), top], 0.035, (0.75, 0.72, 0.62), 5))
        fl = []
        if len(cols) == 1:
            fl.append(B(0.0, 0.06, -1.6, 0.0, 0.0, 1.1, cols[0]))
        else:
            fl += [B(0.0, 0.06, -0.4, 0.0, 0.0, 1.1, RED), B(0.0, 0.06, -1.2, -0.4, 0.0, 1.1, YELLOW),
                   B(0.0, 0.06, -1.6, -1.2, 0.0, 1.1, RED)]
        out.append(merge(fl).T(*top).T(0, -0.1, -0.2))
    # pediment over the main cornice, with the royal arms between two lions and trophies
    out.append(prism([(-XC + 0.1, Y_COR), (XC - 0.1, Y_COR), (0.0, 17.15)], -0.05, 0.25, STONE))
    for s in (-1, 1):
        out.append(prism([(0.0, 17.5), (s * (XC + 0.45), Y_COR), (s * (XC - 0.1), Y_COR + 0.05), (0.0, 17.12)],
                         -0.05, 0.75, STONE_L))
    out.append(B(-XC - 0.45, XC + 0.45, Y_COR - 0.05, Y_COR + 0.3, -0.05, 0.8, STONE_L))
    out.append(cyl(0.7, 0.7, 0.35, STONE_L, 14).R(math.pi / 2, 0, 0).S(1, 1.3, 1).T(0, 15.6, 0.6))      # shield
    out.append(cyl(0.45, 0.55, 0.4, STONE_L, 10).T(0, 16.5, 0.35))                                     # crown
    for s in (-1, 1):
        out.append(sphere(0.5, STONE_L, 8, 5).S(1.4, 0.75, 0.5).T(s * 1.7, 14.85, 0.4))                  # lions
        out.append(sphere(0.28, STONE_L, 8, 5).T(s * 1.25, 15.3, 0.45))
        for k in range(3):                                                                            # trophies
            out.append(tube([(s * (2.6 + 0.6 * k), 14.55, 0.35), (s * (2.9 + 0.6 * k), 15.4 - 0.25 * k, 0.35)], 0.06, STONE_L, 5))
    return place(merge(out), "F", ZC)


# ── Attic and clock tower ───────────────────────────────────────────────────
AZ0, AZ1 = 16.8, 24.75     # attic
TZ0, TZ1 = 19.95, 24.55    # tower
TX = 2.55
TCZ = (TZ0 + TZ1) / 2


def clock():
    """A dial facing +z at the origin: white face, black ring, hands at twelve o'clock."""
    return [cyl(0.95, 0.95, 0.08, IRON, 24).R(math.pi / 2, 0, 0).T(0, 0, 0.08),
            cyl(0.85, 0.85, 0.1, WHITE, 24).R(math.pi / 2, 0, 0).T(0, 0, 0.12),
            B(-0.04, 0.04, -0.05, 0.75, 0.23, 0.26, IRON), B(-0.06, 0.06, -0.05, 0.55, 0.23, 0.27, IRON),
            cyl(0.08, 0.08, 0.06, IRON, 8).R(math.pi / 2, 0, 0).T(0, 0, 0.23)]


def attic_tower():
    out = []
    # attic of the central body
    out.append(B(-XC, XC, Y_COR - 0.5, 18.6, AZ0, AZ1, STONE))
    out.append(B(-XC - 0.3, XC + 0.3, 18.6, 18.95, AZ0 - 0.3, AZ1 + 0.3, STONE_L))
    out.append(B(-XC + 0.05, XC - 0.05, 18.95, 19.85, AZ0 + 0.05, AZ1 - 0.05, STONE))
    out.append(B(-XC - 0.12, XC + 0.12, 19.85, 20.05, AZ0 - 0.12, AZ1 + 0.12, STONE_L))
    for s in (-1, 1):
        out.append(quad(s * 4.35, 17.4, AZ1, 2.5, 0.8, "+z", BRICK, eps=0.025))
        out.append(quad(s * 4.35, 19.4, AZ1, 1.3, 0.38, "+z", BRICK, eps=0.06))
        out.append(quad(s * XC, 17.4, (AZ0 + AZ1) / 2, 4.0, 0.8, "+x" if s > 0 else "-x", BRICK, eps=0.025))
        out.append(quad(s * XC, 19.4, (AZ0 + AZ1) / 2, 2.0, 0.38, "+x" if s > 0 else "-x", BRICK, eps=0.06))
    # tower shaft
    out.append(B(-TX, TX, 19.9, 25.9, TZ0, TZ1, STONE))
    out.append(B(-TX - 0.15, TX + 0.15, 21.25, 21.55, TZ0 - 0.15, TZ1 + 0.15, STONE_L))
    out.append(B(-TX - 0.35, TX + 0.35, 25.9, 26.4, TZ0 - 0.35, TZ1 + 0.35, STONE_L))
    for k in range(4):                                                     # corner strips
        sx, sz = (-1, 1)[k % 2], (-1, 1)[k // 2]
        out.append(B(sx * TX - 0.25, sx * TX + 0.25, 21.55, 25.9, TCZ + sz * 2.3 - 0.25, TCZ + sz * 2.3 + 0.25, STONE_L))
    # brick panels and the three clocks (front and both sides)
    faces = [("+z", lambda m: m.T(0, 0, TZ1)), ("+x", lambda m: m.R(0, math.pi / 2, 0).T(TX, 0, TCZ)),
             ("-x", lambda m: m.R(0, -math.pi / 2, 0).T(-TX, 0, TCZ)), ("-z", lambda m: m.R(0, math.pi, 0).T(0, 0, TZ0))]
    for nrm, put in faces:
        pan = [quad(0, 20.55, 0.0, 1.6, 0.6, "+z", BRICK, eps=0.03), quad(0, 23.55, 0.0, 2.2, 2.45, "+z", BRICK, eps=0.03)]
        if nrm != "-z":
            pan += [m.T(0, 23.55, 0) for m in clock()]
        out.append(put(merge(pan)))
    # small pediments on the four faces (two crossing gables)
    for rot in (0.0, math.pi / 2):
        g = prism([(-TX - 0.35, 26.4), (TX + 0.35, 26.4), (0, 27.3)], -TX - 0.35, TX + 0.35, STONE_L)
        g = g.T(0, 0, 0)
        if rot:
            g = g.R(0, rot, 0)
        out.append(g.T(0, 0, TCZ))
    out.append(quad(0, 26.68, TZ1 + 0.36, 2.6, 0.42, "+z", BRICK, eps=0.0))
    return merge(out)


def lantern():
    """The iron lantern of 1866: eight columns, the bells, the time ball on its mast, the slate dome."""
    out = []
    y0 = 26.9
    out.append(cyl(1.95, 1.95, y0 - 26.3, STONE_L, 16).T(0, 26.3, 0))
    for k in range(8):
        a = k * math.pi / 4 + math.pi / 8
        out.append(cyl(0.08, 0.08, 1.6, IRON, 6).T(1.6 * math.cos(a), y0, 1.6 * math.sin(a)))
    out.append(cyl(1.95, 1.95, 0.22, IRON, 16).T(0, y0 + 1.6, 0))
    out.append(tube([(1.95 * math.cos(a), y0 + 0.9, 1.95 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 17)], 0.03, IRON, 4))
    prof = [(2.05, 0.0), (2.0, 0.35), (1.85, 0.8), (1.55, 1.3), (1.1, 1.75), (0.55, 2.05), (0.0, 2.15)]
    out.append(lathe([(r, y0 + 1.82 + h) for r, h in prof], SLATE, 16))
    for k in range(8):                                                     # ribs of the dome
        a = k * math.pi / 4 + math.pi / 8
        out.append(tube([((r + 0.04) * math.cos(a), y0 + 1.82 + h, (r + 0.04) * math.sin(a)) for r, h in prof[:-1]], 0.05, IRON, 4))
    top = y0 + 1.82 + 2.15
    out.append(cyl(0.12, 0.06, 0.5, IRON, 6).T(0, top - 0.05, 0))
    out.append(sphere(0.14, GOLD, 8, 5).T(0, top + 0.55, 0))
    out.append(B(-0.025, 0.025, top + 0.6, top + 1.8, -0.025, 0.025, IRON))                    # weather vane
    out.append(B(0.0, 0.6, top + 1.35, top + 1.6, -0.01, 0.01, IRON))
    out.append(B(-0.25, 0.25, top + 1.15, top + 1.2, -0.02, 0.02, IRON))
    out.append(B(-0.02, 0.02, top + 1.15, top + 1.2, -0.25, 0.25, IRON))
    # the mast and the ball that drops at midnight on New Year's Eve
    out.append(B(-0.03, 0.03, y0, y0 + 1.8, -0.03, 0.03, IRON))
    out.append(sphere(0.38, GOLD, 12, 7).T(0, y0 + 1.15, 0))
    # bells: four quarter bells hung outside the columns, the hour bell inside
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        cx, cz = 2.25 * math.cos(a), 2.25 * math.sin(a)
        out.append(tube([(1.6 * math.cos(a), y0 + 1.1, 1.6 * math.sin(a)), (cx, y0 + 1.1, cz)], 0.035, IRON, 4))
        out.append(lathe([(0.28, 0.0), (0.22, 0.12), (0.16, 0.38), (0.12, 0.5), (0.0, 0.52)], BRONZE, 10).T(cx, y0 + 0.5, cz))
    out.append(lathe([(0.5, 0.0), (0.4, 0.2), (0.3, 0.65), (0.2, 0.85), (0.0, 0.88)], BRONZE, 12).T(0.0, y0 + 0.05, 0.75))
    return merge(out).T(0, 0, TCZ)


# ── Roof and the glass over the courtyards ──────────────────────────────────
def rect(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def quad_roof(P, Q, y0, y1, c):
    out = []
    for i in range(4):
        a, b, cq, dq = P[i], P[(i + 1) % 4], Q[(i + 1) % 4], Q[i]
        V = [(a[0], y0, a[1]), (b[0], y0, b[1]), (cq[0], y1, cq[1]), (dq[0], y1, dq[1])]
        m = Mesh(V, [(0, 2, 1), (0, 3, 2)], c)
        p = m.v
        if np.cross(p[2] - p[0], p[1] - p[0])[1] < 0:
            m.f = m.f[:, ::-1]
        out.append(m)
    return merge(out)


def hip(x0, x1, z0, z1, y0, y1, c):
    if x1 - x0 >= z1 - z0:
        d = (z1 - z0) / 2
    else:
        d = (x1 - x0) / 2
    Q = rect(x0 + d * 0.999, x1 - d * 0.999, z0 + d * 0.999, z1 - d * 0.999)
    return quad_roof(rect(x0, x1, z0, z1), Q, y0, y1, c)


def roofs():
    out = []
    P = rect(-34.45, 34.45, -24.95, 24.85)
    Q = rect(-26.65, 26.65, -17.15, 17.05)
    cx0, cz0, cx1, cz1 = COURT[0][0] - 0.4, COURT[0][1] - 0.4, COURT[2][0] + 0.4, COURT[2][1] + 0.4
    Ci = rect(cx0, cx1, cz0, cz1)
    out.append(quad_roof(P, Q, Y_EAVE, Y_RIDGE, TILE))
    out.append(quad_roof(Ci, Q, Y_CIN, Y_RIDGE, TILE_IN))
    # courtyard walls above the glass, under the roof edge
    out.append(extrude(offset(COURT, 0.45), Y_EAVE - 0.1, Y_CIN, STONE, holes=[COURT], top=False))
    out.append(extrude(offset(COURT, 0.5), Y_CIN - 0.25, Y_CIN, STONE_L, holes=[offset(COURT, -0.15)], top=True))
    # glass roof: ten hipped strips, ridges running across the building (OSM building:parts)
    x0, x1 = COURT[0][0], COURT[1][0]
    z0, z1 = COURT[0][1], COURT[2][1]
    n = 10
    w = (x1 - x0) / n
    for i in range(n):
        a = x0 + i * w
        out.append(hip(a, a + w, z0, z1, Y_GLASS0, Y_GLASS1, tint(GLASS_ROOF, 0.02)))
        out.append(B(a + w / 2 - 0.06, a + w / 2 + 0.06, Y_GLASS1 - 0.02, Y_GLASS1 + 0.06, z0 + w / 2, z1 - w / 2, WHITE))
        for zz in np.linspace(z0 + 2.0, z1 - 2.0, 6):                       # glazing bars
            out.append(tube([(a, Y_GLASS0 + 0.03, zz), (a + w / 2, Y_GLASS1 + 0.02, zz), (a + w, Y_GLASS0 + 0.03, zz)], 0.04, WHITE, 4))
    out.append(B(x0, x1, Y_GLASS0 - 0.2, Y_GLASS0 + 0.02, -0.6, 0.6, WHITE))   # beam over the central range
    # the chimneys and the skylight seen in the orthophoto
    for x, z, sx, sz in ((6.3, -20.2, 1.4, 0.9), (6.3, -16.4, 1.4, 0.9), (28.3, -6.1, 0.9, 1.8)):
        out.append(B(x - sx / 2, x + sx / 2, 17.0, 19.9, z - sz / 2, z + sz / 2, STONE_L))
    out.append(B(14.5, 16.1, 18.4, 18.85, 15.2, 16.4, GLASS_ROOF))
    return merge(out)


# ── The building ─────────────────────────────────────────────────────────────
_RING = [0]


def ring(outer_d, inner_d, y0, y1, c, top=True):
    _RING[0] += 1
    inner_d -= 0.01 * (_RING[0] % 30)
    return extrude(offset(OUT, outer_d), y0, y1, c, holes=[offset(OUT, inner_d)], top=top)


def building():
    parts = []
    parts.append(extrude(OUT, FOUND, 0.0, GRANITE, top=False))
    parts.append(extrude(OUT, 0.0, Y_EAVE, STONE, holes=[COURT], top=False))
    parts.append(ring(0.12, -0.2, -0.3, Y_PL, GRANITE))                                # plinth
    parts.append(ring(0.1, -0.2, 4.3, 4.6, STONE_L))                                   # string courses
    parts.append(ring(0.12, -0.2, 7.5, 7.85, STONE_L))
    parts.append(ring(0.3, -0.2, Y_COR0, 13.95, STONE_L))                              # main cornice
    parts.append(ring(0.75, -0.25, 13.95, Y_COR, STONE_L))
    parts.append(ring(0.15, -0.2, Y_FR - 0.15, Y_FR, STONE_L))
    parts.append(ring(0.45, -0.25, Y_FR, Y_EAVE, STONE_L))                             # top cornice

    F, Bk, R, L = "F", "B", "R", "L"
    runs = [
        (F, ZP, XPV, XP, 2, "pav", None), (F, ZW, XC, XPV, 5, "wing", None), (F, ZW, -XPV, -XC, 5, "wing", None),
        (F, ZP, -XP, -XPV, 2, "pav", None),
        (Bk, -ZP, XPV, XP, 2, "pav", None), (Bk, ZBW, -XPV, XPV, 13, "wing", 6), (Bk, -ZP, -XP, -XPV, 2, "pav", None),
        (R, XP, ZPV, ZP, 2, "pav", None), (R, XW, -ZPV, ZPV, 8, "wing", None), (R, XP, -ZP, -ZPV, 2, "pav", None),
        (L, -XP, ZPV, ZP, 2, "pav", None), (L, -XW, -ZPV, ZPV, 8, "wing", None), (L, -XP, -ZP, -ZPV, 2, "pav", None),
    ]
    for face, d, a, b, n, kind, door in runs:
        parts.append(run(face, d, a, b, n, kind, door))
    parts.append(central())
    parts.append(roofs())
    return merge(parts)


def square():
    """The paved strip of the Puerta del Sol in front of the façade, with the Kilómetro Cero plaque."""
    out = [B(-37.0, 37.0, -0.4, 0.03, 24.6, 34.6, PAVING)]
    for z in np.arange(26.5, 34.6, 2.0):
        out.append(quad(0, 0.032, z, 74.0, 0.06, "+y", (0.58, 0.565, 0.53), eps=0.0))
    km = (-0.2, 32.0)
    out.append(B(km[0] - 0.75, km[0] + 0.75, 0.0, 0.05, km[1] - 0.45, km[1] + 0.45, (0.80, 0.78, 0.72)))
    out.append(cyl(0.3, 0.3, 0.02, BRONZE, 16).T(km[0], 0.05, km[1]))
    return merge(out)


def main():
    out = ROOT / "models" / "Q9067027"
    out.mkdir(parents=True, exist_ok=True)
    bld = building()
    tower = merge([attic_tower(), lantern()])
    sq = square()
    tris, size = write_glb(out / "model.glb", [("real_casa_de_correos", bld), ("torre_del_reloj", tower),
                                               ("puerta_del_sol_km0", sq)], roughness=0.9)
    allv = np.vstack([bld.v, tower.v, sq.v])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
