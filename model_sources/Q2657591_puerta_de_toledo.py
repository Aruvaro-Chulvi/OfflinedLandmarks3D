"""
Puerta de Toledo (Q2657591), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Antonio López Aguado (1764–1831), 1817–1827, sculpture designed by José Ginés and carved by
Ramón Barba and Valeriano Salvatierra; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 335232793 and its building:parts: outline 28.5 × 6.9 m, long axis at 109.1°, so the south
  (exterior) façade faces 199.1° and the north one (towards the city, Calle de Toledo) 19.1°. Parts: central
  body ~10 m wide and up to 19 m (the attic), side bodies 14.8 m, the two low end buttresses 9 m.
- Widths and heights measured on two near-frontal photos of the south and north façades (Wikimedia Commons,
  «Puerta de Toledo - Sur (2011).JPG» and «Puerta de Toledo - Norte (2011).JPG», scaled by the 28.5 m of the
  outline, ±3–5 %): central arch 5.5 m wide, springing 8.15 m, crown 10.9 m; side lintelled openings 3.2 m wide
  and 7.6 m high; fluted Ionic half-columns beside the arch and fluted Ionic pilasters at the ends, on 2.9 m
  pedestals, capitals at 12.3–12.9 m; entablature 12.9–15.05 m; low attic band to 15.95 m with the pedestals of
  the two trophy groups (top ~19.2 m); central attic with the inscription to 19.3 m, its cornice 19.85 m, two
  steps to 21.0 m and the sculpture group to ~24.8 m; end buttresses 1.95 m wide, 9.0 m high.
- Sculpture (stylised): on the south façade Spain, seated on a mound, with a shield on two hemispheres, between
  a matron (the provinces) with a genius and a matron with the attributes of the arts; on the north the arms of
  Madrid held by two children. Over the side openings, trophies of flags, plumed helmets, a cannon, a mortar
  and piled shot.
- Both attics carry the Latin inscription «FERNANDO VII R. H. OPTATISSIMO REDVCI / TYRANNIDE GALLORVM EXCVSSA /
  ORDO MATRITENSVM / FIDEI VICTORIAE LAETITIAE MONVMENTVM D. / ANN. M DCCC XX VII».
Grey granite for the structure, white limestone for the sculpture, lighter stone for the plaque and panels.
The roundabout island (OpenStreetMap kerb way 95565004, ~36 m across) is modelled as a lawn with a paved apron
round the gate and two flower beds; it falls about 2.6 m from north to south (IGN MDT05), so its surface follows
that slope and the model uses "ground": "keep".

Axes (docs/MODEL_SPEC.md): +Y up, the south façade faces +Z, the gate runs along X (+X to the east-south-east),
origin on the ground in the middle of the central arch (the centroid of the OSM outline).

    python model_sources/Q2657591_puerta_de_toledo.py   -> models/Q2657591/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, quad, tube, triangulate, write_glb, _orient  # noqa: E402

rng = np.random.default_rng(1827)

GRANITE = np.array((0.63, 0.625, 0.605))
LIGHT = (0.78, 0.77, 0.74)            # plaque, panels, mouldings
MARBLE = (0.91, 0.90, 0.87)           # sculpture (white limestone)
JOINT = (0.47, 0.465, 0.45)           # ashlar joints, flutes
INK = (0.18, 0.17, 0.16)
PAVE = (0.74, 0.71, 0.66)
KERB = (0.80, 0.79, 0.76)
GRASS = (0.33, 0.50, 0.22)
SOIL = (0.40, 0.30, 0.22)
ORANGE = (0.95, 0.47, 0.07)
PINK = (0.90, 0.42, 0.52)
FOUND = -3.0
SLOPE = -0.07                          # the island falls ~7 cm per metre to the south (+z)

# Plan (half-widths along x, half-depths along z)
DS, DC = 2.95, 3.15                    # wall faces of the side bodies and of the central body
XC, XE, XB = 5.2, 12.3, 14.25         # end of the central body, end of the side bodies, end of the buttresses
DB = 2.05                              # half-depth of the end buttresses
R, YS = 2.75, 8.15                     # central arch: radius and springing (crown 10.9)
OX0, OX1, OY = 5.9, 9.1, 7.6           # side openings
COL_X, PIL_X = 4.35, 10.65
Y_CAP, Y_ARC, Y_FRZ, Y_COR, Y_TOP = 12.3, 12.9, 13.5, 14.2, 15.05


def granite(k=1.0):
    return tuple(np.clip(GRANITE * k * (1 + rng.normal(0, 0.015)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def mirror_z(m):
    n = m.copy(); n.v[:, 2] *= -1; n.f = n.f[:, ::-1]; return n


def both_x(ms):
    ms = [m for m in ms if m is not None]
    return ms + [mirror_x(m) for m in ms]


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def zr(zf, d):
    """Sorted z range from a face zf outwards by d (d along the face's own outward direction)."""
    return tuple(sorted((zf, zf + d)))


# ── Arch ─────────────────────────────────────────────────────────────────────
def arch_block(x0, x1, ys, ytop, z0, z1, c, seg=24):
    """The wall over a semicircular arch: both faces (rectangle minus the half circle) and the soffit."""
    r, xc = (x1 - x0) / 2, (x0 + x1) / 2
    arc = [(xc + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi, 0, seg + 1)]
    out = []
    for z in (z0, z1):
        V = [(x, y, z) for x, y in arc] + [(x0, ytop, z), (x1, ytop, z)]
        TL, TR, h = seg + 1, seg + 2, seg // 2
        F = [(TL, i, i + 1) for i in range(h)] + [(TL, h, TR)] + [(TR, i, i + 1) for i in range(h, seg)]
        F = np.array(F)
        out.append(Mesh(V, F if z > 0 else F[:, ::-1], c))
    V, F = [], []
    for x, y in arc:
        V += [(x, y, z0), (x, y, z1)]
    for i in range(seg):
        a = 2 * i; F += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
    out.append(Mesh(V, F, c))
    return merge(out)


# ── Orders ───────────────────────────────────────────────────────────────────
def ionic_capital(x, zf, side, w, proj, y0=Y_CAP, y1=Y_ARC):
    """Echinus, volutes (scrolls seen on the façade) and abacus of an Ionic half-column or pilaster."""
    zc = zf
    out = [B(x - w * 0.55, x + w * 0.55, y0, y0 + 0.22, *zr(zc, proj * 1.05 * side), LIGHT),
           B(x - w * 0.68, x + w * 0.68, y1 - 0.16, y1, *zr(zc, proj * 1.15 * side), LIGHT)]
    for sx in (-1, 1):
        out.append(cyl(0.2, 0.2, proj * 1.1, LIGHT, 10).R(math.pi / 2, 0, 0)
                   .T(x + sx * w * 0.58, y0 + 0.3, zc - (0.0 if side > 0 else proj * 1.1)))
    return out


def half_column(x, zf, side):
    """Fluted Ionic half-column on its pedestal, standing out of the face zf (side +1 south, −1 north)."""
    r = 0.72
    out = [B(x - 1.15, x + 1.15, FOUND, 2.75, *zr(zf, 1.0 * side), granite(1.02)),            # pedestal
           B(x - 1.25, x + 1.25, 2.6, 2.95, *zr(zf, 1.1 * side), LIGHT),                       # its cornice
           B(x - 1.22, x + 1.22, 0.0, 0.4, *zr(zf, 1.08 * side), granite(0.96))]               # its base course
    y0 = 2.95
    out.append(cyl(r * 1.25, r * 1.12, 0.35, LIGHT, 18).T(x, y0, zf))                          # torus base
    shaft = cyl(r, r * 0.9, Y_CAP - y0 - 0.35, granite(1.03), 20, caps=False).T(x, y0 + 0.35, zf)
    out.append(shaft)
    for k in range(-4, 5):                                                                      # flutes on the visible half
        a = k * 0.33
        nx, nz = math.sin(a), math.cos(a) * side
        for yy0, yy1, rr in ((y0 + 0.6, Y_CAP - 0.2, r * 0.95),):
            px, pz = x + nx * rr, zf + nz * rr
            out.append(tube([(px, yy0, pz), (px, yy1, pz)], 0.05, JOINT, 4))
    out += ionic_capital(x, zf, side, 1.75, r)
    return out


def pilaster(x, zf, side):
    w = 1.4
    out = [B(x - 1.0, x + 1.0, FOUND, 2.75, *zr(zf, 0.5 * side), granite(1.02)),
           B(x - 1.08, x + 1.08, 2.6, 2.95, *zr(zf, 0.6 * side), LIGHT),
           B(x - 1.05, x + 1.05, 0.0, 0.4, *zr(zf, 0.58 * side), granite(0.96)),
           B(x - w / 2 - 0.08, x + w / 2 + 0.08, 2.95, 3.3, *zr(zf, 0.36 * side), LIGHT),
           B(x - w / 2, x + w / 2, 3.3, Y_CAP, *zr(zf, 0.3 * side), granite(1.03))]
    for k in range(5):
        xx = x - 0.48 + k * 0.24
        out.append(B(xx - 0.05, xx + 0.05, 3.6, Y_CAP - 0.2, *zr(zf + 0.3 * side, 0.02 * side), JOINT))
    out += ionic_capital(x, zf, side, 1.45, 0.3)
    return out


# ── Ornament ─────────────────────────────────────────────────────────────────
def figure(x, y, z, h, c, side, seated=False, arm=False, helmet=False):
    """A draped figure (robe and head); seated, an arm raised, a crested helmet."""
    if seated:
        prof = [(0.2 * h, 0), (0.21 * h, 0.25 * h), (0.15 * h, 0.5 * h), (0.11 * h, 0.66 * h), (0.06 * h, 0.72 * h), (0, 0.74 * h)]
        top = 0.8
    else:
        prof = [(0.15 * h, 0), (0.135 * h, 0.3 * h), (0.1 * h, 0.55 * h), (0.09 * h, 0.72 * h), (0.05 * h, 0.79 * h), (0, 0.8 * h)]
        top = 0.87
    out = [lathe(prof, c, 12).S(1, 1, 0.8).T(x, y, z), sphere(0.075 * h, c, 10, 6).T(x, y + top * h, z)]
    if seated:                                                                     # the knees and the lap
        out.append(B(x - 0.16 * h, x + 0.16 * h, y, y + 0.28 * h, *zr(z, 0.32 * h * side), c))
    if arm:
        out.append(tube([(x + 0.08 * h, y + 0.62 * top * h / 0.87, z), (x + 0.16 * h, y + 0.85 * h, z + 0.05 * side),
                         (x + 0.2 * h, y + 1.05 * h, z + 0.08 * side)], 0.035 * h, c, 6))
    if helmet:
        out.append(cyl(0.085 * h, 0.06 * h, 0.08 * h, c, 10).T(x, y + (top + 0.04) * h, z))
        out.append(B(x - 0.015 * h, x + 0.015 * h, y + (top + 0.08) * h, y + (top + 0.17) * h, z - 0.08 * h, z + 0.08 * h, c))
    return out


def flag_fan(x, y, z, c, side, n=3, length=2.2, spread=0.55):
    """Furled flags on staffs, fanning out from (x, y, z)."""
    out = []
    for k in range(n):
        a = (k - (n - 1) / 2) * spread
        tip = (x + math.sin(a) * length, y + math.cos(a) * length)
        out.append(tube([(x, y, z), (tip[0], tip[1], z)], 0.045, c, 6))
        mx, my = x + math.sin(a) * length * 0.72, y + math.cos(a) * length * 0.72
        cloth = merge([B(-0.04, 0.48, -0.6, 0.4, -0.06, 0.06, c), B(0.05, 0.52, -0.82, -0.55, -0.05, 0.05, c).R(0, 0, 0.35)])
        if a < 0:
            cloth = mirror_x(cloth)
        out.append(cloth.R(0, 0, -a).T(mx, my, z + 0.05 * side))
    return out


def trophy_group(xc, y, side):
    """Military trophy on a side pedestal: a seated warrior, flags, a cannon, a mortar and piled shot."""
    out = []
    out += figure(xc, y, 0.0, 2.3, MARBLE, side, seated=True, helmet=True)
    for s in (-1, 1):
        out += flag_fan(xc + s * 1.0, y + 0.2, -0.5 * side, MARBLE, side, n=2, length=2.0, spread=0.45)
        out.append(B(xc + s * 1.2 - 0.4, xc + s * 1.2 + 0.4, y, y + 0.35, -0.6, 0.6, MARBLE))     # a heap of arms
    # cannon on the outer side, mortar on the inner side, shot in front
    out.append(cyl(0.22, 0.16, 1.9, MARBLE, 10).R(0, 0, math.pi / 2 - 0.25).T(xc + 2.2, y + 0.3, 0.35 * side))
    out.append(cyl(0.3, 0.36, 0.55, MARBLE, 12).R(0.5 * side, 0, 0).T(xc - 1.85, y + 0.05, 0.4 * side))
    for i, (dx, dy, dz) in enumerate([(-0.25, 0, 0), (0.25, 0, 0), (0, 0, 0.3), (0, 0.33, 0.12)]):
        out.append(sphere(0.17, MARBLE, 8, 5).T(xc + 0.9 + dx, y + 0.17 + dy, (0.9 + dz) * side))
    out.append(cyl(0.42, 0.42, 0.1, MARBLE, 14).R(math.pi / 2, 0, 0).S(1, 1.15, 1)
               .T(xc - 0.75, y + 0.75, (0.75 if side > 0 else -0.65)))                            # shield
    return out


def crown_group(y):
    """The central group: Spain with a shield on two hemispheres (south), the arms of Madrid held by children (north)."""
    out = [lathe([(2.4, 0), (2.2, 0.5), (1.6, 0.9), (0.9, 1.2), (0.0, 1.3)], MARBLE, 14).S(1, 1, 0.75).T(0, y, 0)]   # rock
    # south: Spain, seated high, a raised arm; the shield on two hemispheres before her
    out += figure(0.0, y + 0.95, 0.25, 2.7, MARBLE, 1, seated=True, arm=True)
    for sx in (-1, 1):
        out.append(sphere(0.42, MARBLE, 12, 6).T(sx * 0.48, y + 0.55, 1.35))
    out.append(cyl(0.55, 0.55, 0.14, MARBLE, 16).R(math.pi / 2, 0, 0).S(1, 1.3, 1).T(0, y + 1.6, 1.85))
    # the provinces with a genius (right of Spain as she looks south = −x) and the arts (+x)
    out += figure(-1.65, y + 0.1, 0.6, 2.1, MARBLE, 1, seated=True)
    out += figure(-1.1, y + 0.4, 1.25, 1.1, MARBLE, 1)                                          # the genius
    out += figure(1.65, y + 0.1, 0.6, 2.1, MARBLE, 1, seated=True)
    out.append(B(2.0, 2.7, y + 0.1, y + 0.55, 0.3, 1.0, MARBLE))                                 # attributes of the arts
    out += flag_fan(0.0, y + 0.9, -0.5, MARBLE, 1, n=4, length=2.4, spread=0.5)
    # north: the arms of Madrid (the bear and the strawberry tree, as a crowned shield) and two children
    out.append(cyl(0.7, 0.7, 0.18, MARBLE, 16).R(math.pi / 2, 0, 0).S(0.85, 1.25, 1).T(0, y + 1.85, -1.15))
    out.append(cyl(0.42, 0.5, 0.3, MARBLE, 12).T(0, y + 2.7, -1.25))                             # mural crown
    for sx in (-1, 1):
        out += figure(sx * 1.05, y + 0.6, -1.25, 1.25, MARBLE, -1, arm=False)
    return out


# ── Lettering ────────────────────────────────────────────────────────────────
FONT = {  # 5×7 block letters, rows from the top
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "V": ["10001", "10001", "10001", "10001", "01010", "01010", "00100"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "00000", "00100"],
}
TEXT = ["FERNANDO VII R. H. OPTATISSIMO. REDVCI.", "TYRANNIDE GALLORVM EXCVSSA.", "ORDO MATRITENSVM",
        "FIDEI. VICTORIAE. LAETITIAE. MONVMENTVM D.", "ANN. M DCCC. XX. VII."]


def inscription(lines, zf, side, y_top, px=0.026):
    """Dark block letters on the plaque, centred, reading left to right for someone facing that façade."""
    out = []
    for li, text in enumerate(lines):
        w = (len(text) * 6 - 1) * px
        col = 0
        for ch in text:
            if ch == " ":
                col += 4; continue
            for r_, row in enumerate(FONT[ch]):
                run = 0
                for c_, bit in enumerate(row + "0"):
                    if bit == "1":
                        run += 1; continue
                    if run:
                        x = -w / 2 + (col + c_ - run / 2) * px
                        y = y_top - li * 11 * px - r_ * px - px / 2
                        out.append(quad(x * side, y, zf, run * px * 0.98, px * 0.98, "+z" if side > 0 else "-z", INK, eps=0.02))
                    run = 0
            col += 6
    return out


# ── The gate ─────────────────────────────────────────────────────────────────
def gate():
    parts = []
    half = []
    # Masonry (x ≥ 0). Central body: pier between the arch and the side opening (x 2.75–5.2), deeper.
    half.append(B(R, XC, FOUND, Y_ARC, -DC, DC, granite()))
    half.append(B(XC, OX0, FOUND, Y_ARC, -DS, DS, granite()))                  # rest of that pier
    half.append(B(OX0, OX1, OY, Y_ARC, -DS, DS, granite()))                    # wall over the side opening
    half.append(B(OX1, XE, FOUND, Y_ARC, -DS, DS, granite()))                  # outer pier
    half.append(B(OX0, OX1, FOUND, 0.0, -DS, DS, granite(0.95)))               # threshold foundation
    # granite plinth course
    for x0, x1, d in ((R, XC, DC), (XC, OX0, DS), (OX1, XE, DS)):
        half.append(B(x0 - 0.02, x1 + 0.03, 0.0, 0.5, -d - 0.06, d + 0.06, granite(0.92)))
    # impost of the arch, continued as a band over the side bays
    half.append(B(R - 0.12, XC, YS - 0.4, YS, -DC - 0.08, DC + 0.08, LIGHT))
    half.append(B(XC, XE, YS - 0.3, YS + 0.2, -DS - 0.08, DS + 0.08, LIGHT))
    # frames of the side openings and their lintels
    for s in (-1, 1):
        zf = s * DS
        for xa, xb in ((OX0 - 0.3, OX0), (OX1, OX1 + 0.3)):
            half.append(B(xa, xb, 0.5, OY, *zr(zf, 0.1 * s), LIGHT))
        half.append(B(OX0 - 0.3, OX1 + 0.3, OY, OY + 0.35, *zr(zf, 0.12 * s), LIGHT))
        # panel over the opening
        half.append(B(OX0 + 0.05, OX1 - 0.05, 9.15, 12.0, *zr(zf, 0.08 * s), LIGHT))
        half.append(B(OX0 + 0.25, OX1 - 0.25, 9.35, 11.8, *zr(zf, 0.1 * s), (0.81, 0.80, 0.77)))
        # orders
        half += half_column(COL_X, s * DC, s)
        half += pilaster(PIL_X, zf, s)
        # ashlar courses on the outer pier, beside the pilaster
        for k in range(1, 20):
            y = 0.5 + k * 0.62
            if y > Y_CAP:
                break
            half.append(B(PIL_X + 1.0, XE, y, y + 0.03, *zr(zf, 0.01 * s), JOINT))
    for k in range(1, 21):                                                     # courses on the end face
        y = 0.5 + k * 0.62
        if y < 9.0:
            continue
        if y > Y_ARC:
            break
        half.append(B(XE, XE + 0.01, y, y + 0.03, -DS, DS, JOINT))
    # entablature: architrave, frieze, cornice (deeper over the central body)
    half.append(B(0, XE + 0.08, Y_ARC, Y_FRZ, -DS - 0.12, DS + 0.12, granite(1.02)))
    half.append(B(0, XC, Y_ARC, Y_FRZ, -DC - 0.15, DC + 0.15, granite(1.02)))
    half.append(B(0, XE + 0.02, Y_FRZ, Y_COR, -DS - 0.05, DS + 0.05, granite()))
    half.append(B(0, XC, Y_FRZ, Y_COR, -DC - 0.08, DC + 0.08, granite()))
    half.append(B(0, XE + 0.25, Y_COR, Y_COR + 0.25, -DS - 0.25, DS + 0.25, LIGHT))
    half.append(B(0, XE + 0.45, Y_COR + 0.25, Y_TOP, -DS - 0.45, DS + 0.45, granite(1.05)))
    half.append(B(0, XC, Y_COR + 0.25, Y_TOP, -DC - 0.42, DC + 0.42, granite(1.05)))
    for s in (-1, 1):                                                          # dentils under the cornice
        for k in range(int((XE + 0.3) / 0.45)):
            x = 0.2 + k * 0.45
            d = (DC + 0.15) if x < XC else (DS + 0.25)
            half.append(B(x - 0.11, x + 0.11, Y_COR + 0.05, Y_COR + 0.25, *zr(s * d, 0.1 * s), LIGHT))
    # the low end buttresses
    half.append(B(XE, XB, FOUND, 8.6, -DB, DB, granite(0.97)))
    half.append(B(XE, XB + 0.15, 8.6, 9.0, -DB - 0.15, DB + 0.15, granite(1.05)))
    half.append(B(XE, XB + 0.06, 0.0, 0.5, -DB - 0.06, DB + 0.06, granite(0.92)))
    half.append(B(XE, XB - 0.1, 9.0, 9.25, -DB + 0.1, DB - 0.1, granite(1.0)))
    for k in range(1, 14):
        y = 0.5 + k * 0.62
        if y > 8.5:
            break
        half.append(B(XB, XB + 0.01, y, y + 0.03, -DB, DB, JOINT))
        for s in (-1, 1):
            half.append(B(XE, XB, y, y + 0.03, *zr(s * DB, 0.01 * s), JOINT))
    # side attic band and the pedestals of the trophies
    half.append(B(XC - 0.2, 11.6, Y_TOP, 15.95, -2.6, 2.6, granite()))
    half.append(B(XC - 0.2, 11.7, 15.8, 15.95, -2.68, 2.68, LIGHT))
    half.append(B(4.95, 9.9, 15.95, 16.85, -1.75, 1.75, granite(1.02)))
    half.append(B(4.85, 10.0, 16.72, 16.88, -1.85, 1.85, LIGHT))
    half.append(merge(trophy_group(0.0, 0.0, 1)).S(1.3, 1.05, 1.3).T(7.45, 16.88, 0.0))
    parts += both_x(half)

    # The central arch through the whole depth
    parts.append(arch_block(-R, R, YS, Y_ARC, -DC, DC, granite()))
    for s in (-1, 1):
        zf = s * (DC + 0.06)
        parts.append(tube([((R + 0.22) * math.cos(a), YS + (R + 0.22) * math.sin(a), zf)
                           for a in np.linspace(math.pi, 0, 21)], 0.15, LIGHT, 6))
        parts.append(B(-0.35, 0.35, YS + R - 0.1, YS + R + 0.75, *zr(s * DC, 0.22 * s), LIGHT))     # keystone

    # Central attic with the inscription, its cornice, the steps and the sculpture group
    AX, AZ = 4.85, 3.0
    parts.append(B(-AX - 0.15, AX + 0.15, Y_TOP, Y_TOP + 0.4, -AZ - 0.12, AZ + 0.12, granite(1.04)))
    parts.append(B(-AX, AX, Y_TOP + 0.4, 19.3, -AZ, AZ, granite()))
    parts.append(B(-AX - 0.12, AX + 0.12, 19.05, 19.3, -AZ - 0.12, AZ + 0.12, LIGHT))
    parts.append(B(-5.15, 5.15, 19.3, 19.85, -AZ - 0.3, AZ + 0.3, granite(1.05)))
    parts.append(B(-3.55, 3.55, 19.85, 20.4, -2.4, 2.4, granite(1.02)))
    parts.append(B(-2.95, 2.95, 20.4, 21.0, -1.95, 1.95, LIGHT))
    for s in (-1, 1):
        zf = s * AZ
        parts.append(B(-3.35, 3.35, 16.45, 18.65, *zr(zf, 0.07 * s), LIGHT))
        parts += inscription(TEXT, zf + 0.07 * s, s, 18.25)
        for k in range(1, 7):                                                  # ashlar courses of the attic
            y = Y_TOP + 0.4 + k * 0.55
            if 16.35 < y < 18.75:
                for xa, xb in ((-AX, -3.35), (3.35, AX)):
                    parts.append(B(xa, xb, y, y + 0.03, *zr(zf, 0.01 * s), JOINT))
            elif y < 19.0:
                parts.append(B(-AX, AX, y, y + 0.03, *zr(zf, 0.01 * s), JOINT))
    parts.append(merge(crown_group(0.0)).S(1.35, 1.0, 1.3).T(0.0, 21.0, 0.0))
    return merge(parts)


# ── The island ───────────────────────────────────────────────────────────────
# Kerb of the roundabout island, OpenStreetMap way 95565004, in the model's axes (m)
ISLAND = [(-16.8, -7.1), (-17.8, -3.2), (-17.9, 0.8), (-17.1, 4.7), (-15.5, 8.4), (-13.1, 11.6), (-9.9, 14.3),
          (-6.2, 16.2), (-2.2, 17.2), (2.0, 17.3), (6.1, 16.4), (9.9, 14.6), (13.2, 12.1), (15.8, 8.8), (17.6, 5.1),
          (18.5, 1.0), (18.5, -3.1), (17.5, -7.2), (15.6, -10.9), (13.1, -13.9), (9.9, -16.4), (6.3, -18.1),
          (2.3, -18.9), (-1.7, -18.9), (-5.6, -18.0), (-9.3, -16.3), (-12.4, -13.8), (-15.0, -10.7)]


def ground_y(z):
    return SLOPE * z


def slab(ring, top, depth, c, side_c=None):
    """A slab whose top follows the slope of the island (top above it) and whose sides go down by depth."""
    pts, tris = triangulate(ring)
    v = np.stack([pts[:, 0], ground_y(pts[:, 1]) + top, pts[:, 1]], 1)
    out = [Mesh(v, tris[:, ::-1], c)]
    P = _orient(ring, True)
    V, F = [], []
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i], P[(i + 1) % len(P)]
        o = len(V)
        V += [(x0, ground_y(z0) + top - depth, z0), (x1, ground_y(z1) + top - depth, z1),
              (x1, ground_y(z1) + top, z1), (x0, ground_y(z0) + top, z0)]
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    out.append(Mesh(V, F, side_c or c))
    return merge(out)


def rounded_rect(x0, x1, z0, z1, r, n=5):
    pts = []
    for cx, cz, a0 in ((x1 - r, z1 - r, 0), (x0 + r, z1 - r, 90), (x0 + r, z0 + r, 180), (x1 - r, z0 + r, 270)):
        for a in np.linspace(math.radians(a0), math.radians(a0 + 90), n):
            pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return pts


def island():
    parts = [slab(ISLAND, 0.0, 1.8, GRASS, KERB)]
    kerb_ring = ISLAND
    # the kerb: a light band just inside the edge
    inner = [(x * 0.975, z * 0.975 - 0.02) for x, z in kerb_ring]
    n = len(kerb_ring)
    V, F, C = [], [], []
    for i in range(n):
        j = (i + 1) % n
        for (x, z) in (kerb_ring[i], kerb_ring[j], inner[j], inner[i]):
            V.append((x, ground_y(z) + 0.04, z))
        o = len(V) - 4
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    parts.append(Mesh(V, F, KERB))
    # paved apron round the gate and under its openings
    parts.append(slab(rounded_rect(-XB - 1.4, XB + 1.4, -DC - 1.4, DC + 1.4, 1.2), 0.03, 0.5, PAVE))
    # flower beds before both façades (orange to the south, pink to the north)
    for s, col in ((1, ORANGE), (-1, PINK)):
        z0, z1 = sorted((s * (DC + 1.9), s * (DC + 3.4)))
        parts.append(slab(rounded_rect(-12.5, 12.5, z0, z1, 0.7), 0.22, 0.4, col, SOIL))
    return merge(parts)


def main():
    out = ROOT / "models" / "Q2657591"
    out.mkdir(parents=True, exist_ok=True)
    g, isl = gate(), island()
    tris, size = write_glb(out / "model.glb", [("puerta_de_toledo", g), ("island", isl)], roughness=0.9)
    m = merge([g, isl])
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
