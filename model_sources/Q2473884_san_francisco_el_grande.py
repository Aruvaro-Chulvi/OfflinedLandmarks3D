"""
Real Basílica de San Francisco el Grande (Q2473884), Madrid — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Francisco Cabezas (died 1773), continued by Antonio Pló and finished by Francesco Sabatini
(died 1797), 1761–1784; public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap way 28702618 (the church) and its building:parts: the rotunda 253298721 (a circle of 19.3 m radius
  fitted to its 27 arc points), the vestibule with the convex façade 253298718 (27.9 m wide, the arc bulging 3.8 m:
  a circle of 27.3 m radius), the two towers 253298725/726 (6.2 m square, set back between the vestibule and the
  rotunda) and the apse block behind (21 × 18 m). The rear wall and the vestibule run straight at 68.7°+90°, so the
  main façade faces 68.7° (east-north-east, towards the Plaza de San Francisco).
- The convent behind and beside it: OpenStreetMap ways 105547723 (the west ranges, with the courtyard 253298729),
  253298714 (the north range with the octagonal lantern 253298727) and 253298716.
- The PNOA orthophoto (IGN) for the six chapel domes round the rotunda (radius ≈ 24.5 m, at 0° and ±34° from the
  cross axis), the lead buttress ramps between them, the flat roofs of the chapel ring and the roofs of the convent.
- Heights measured on photos (Wikimedia Commons, see meta.json), scaled by the OSM widths, ±5–10 %: a distant
  near-level view from the dome of the Almudena for the dome (rise ≈ 17.5 m over its eaves), the lantern and the
  towers; a frontal photo of the façade for its two bodies. Wikipedia gives 33 m for the inner diameter of the dome
  and 58 m inside / 72 m from the ground to the top: the cross is set at 72 m above the plaza, the lantern vault at
  about 57 m. Lower body of the façade to 12.8 m, upper body to the cornice at 22.6 m, balustrade 24 m, pediment
  26.2 m, the royal arms on it to 29.5 m; towers to 53 m with their crosses; drum to the eaves at 28.6 m.
- Granite façade (three arches between Doric pilasters below, three windows between Ionic pilasters above, the
  pediment with the cross of Jerusalem, a balustrade with six statues), towers with granite bases and yellow belfries
  with lead bell-shaped caps; the drum and the lantern rendered in yellow ochre with cream pilasters; lead dome with
  24 ribs; the outer walls of the chapel ring and the west ranges in bare brick, as they are.

Axes (docs/MODEL_SPEC.md): +Y up, the main façade faces +Z, +X to the north-north-west (heading − 90°), origin on the
ground at the centre of the rotunda (under the dome). y = 0 is the level of the Plaza de San Francisco in front of
the façade; the ground falls about 4.5 m to the west behind the convent ("ground": "keep").

    python model_sources/Q2473884_san_francisco_el_grande.py   -> models/Q2473884/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, triangulate, extrude, offset, write_glb  # noqa: E402

rng = np.random.default_rng(1784)

GRANITE = np.array((0.66, 0.655, 0.635))
STUCCO = (0.90, 0.79, 0.53)       # yellow ochre render of the drum, belfries, lantern and side wings
CREAM = (0.93, 0.90, 0.80)        # pilasters, cornices of the drum and lantern
BRICK = (0.69, 0.53, 0.42)        # the bare brick of the chapel ring and the west ranges
BRICK_D = (0.58, 0.44, 0.35)
WHITE = (0.90, 0.89, 0.85)        # the rendered back range of the convent
TILE = (0.70, 0.43, 0.31)
LEAD = (0.60, 0.635, 0.67)
LEAD_D = (0.50, 0.53, 0.57)
SLATE = (0.36, 0.37, 0.40)
DARK = (0.11, 0.11, 0.12)         # open arches, belfry openings
GLASS = (0.20, 0.24, 0.28)
IRON = (0.08, 0.08, 0.09)
SCULPT = (0.80, 0.79, 0.76)
PAVE = (0.72, 0.70, 0.66)
FOUND = -8.0

# the plan (model metres)
R_DRUM = 19.3                     # outer radius of the rotunda
ZC, RF = 8.08, 27.32              # centre and radius of the convex façade
PHI_F = math.asin(13.9 / RF)      # its half span (30.6°)
TOWER = 10.8, 17.35, 3.1          # centre x (±), z and half size of the towers
CHAPEL_R = 24.5
RING_TOP = 15.0                   # flat roofs of the chapel ring
EAVE = 34.0                       # eaves of the dome
RAMP_TOP = 28.5                   # where the buttress ramps leave the drum

LEAD_PARTS = []                   # meshes that get the "lead" material


def granite(k=1.0):
    return tuple(np.clip(GRANITE * k * (1 + rng.normal(0, 0.012)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def both_x(ms):
    ms = [m for m in ms if m is not None]
    return ms + [mirror_x(m) for m in ms]


def sphere(r, c, seg=12, rings=7):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def orient_dir(m, d):
    """Turn every triangle so that its normal points along d."""
    v = m.v[m.f]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    flip = n @ np.asarray(d, float) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def prism_xy(poly, z0, z1, c):
    """A prism from an outline drawn in the (x, y) plane, from z0 to z1 (closed, faces outwards)."""
    pts, tris = triangulate(poly)
    ms = [orient_dir(Mesh([(x, y, z1) for x, y in pts], tris, c), (0, 0, 1)),
          orient_dir(Mesh([(x, y, z0) for x, y in pts], tris, c), (0, 0, -1))]
    n = len(pts)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    for i in range(n):
        (xa, ya), (xb, yb) = pts[i], pts[(i + 1) % n]
        q = Mesh([(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)], [(0, 1, 2), (0, 2, 3)], c)
        mx, my = (xa + xb) / 2 - cx, (ya + yb) / 2 - cy
        ms.append(orient_dir(q, (mx, my, 0)))
    return merge(ms)


def pol(cx, cz, r, phi):
    """A point at radius r and angle phi (from +z towards +x) round (cx, cz)."""
    return (cx + r * math.sin(phi), cz + r * math.cos(phi))


def sector(cx, cz, r0, r1, p0, p1, y0, y1, c, step=1.2):
    """A curved slab: the ring sector between radii r0..r1 and angles p0..p1, from y0 to y1."""
    n = max(1, int(math.ceil(abs(p1 - p0) * r1 / step)))
    outer = [pol(cx, cz, r1, p0 + (p1 - p0) * k / n) for k in range(n + 1)]
    inner = [pol(cx, cz, r0, p1 - (p1 - p0) * k / n) for k in range(n + 1)] if r0 > 0 else [(cx, cz)]
    return extrude(outer + inner, y0, y1, c)


def face_out(m, cx, cz, sign=1.0):
    """Turn every triangle so that its normal points away from the vertical axis through (cx, cz)."""
    v = m.v[m.f]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    ctr = v.mean(1)
    d = n[:, 0] * (ctr[:, 0] - cx) + n[:, 2] * (ctr[:, 2] - cz)
    flip = d * sign < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def cyl_panel(cx, cz, r, poly, c):
    """A flat shape drawn in (s along the arc, y) laid on the cylinder of radius r round (cx, cz)."""
    pts, tris = triangulate(poly)
    V = [(cx + r * math.sin(s / r), y, cz + r * math.cos(s / r)) for s, y in pts]
    return face_out(Mesh(V, tris, c), cx, cz)


def plane_panel(ox, oz, nx, nz, poly, c, eps=0.04):
    """A flat shape drawn in (u along the wall, y) on a vertical wall through (ox, oz) facing (nx, nz)."""
    ln = math.hypot(nx, nz); nx, nz = nx / ln, nz / ln
    ux, uz = nz, -nx
    pts, tris = triangulate(poly)
    V = [(ox + ux * u + nx * eps, y, oz + uz * u + nz * eps) for u, y in pts]
    m = Mesh(V, tris, c)
    return face_out(m, ox - nx * 1000, oz - nz * 1000)


def arch_poly(s0, w, y0, ys, n=10):
    r = w / 2
    return [(s0 - r, y0), (s0 + r, y0)] + [(s0 + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(0, math.pi, n + 1)][:]


def rect_poly(s0, w, y0, y1):
    return [(s0 - w / 2, y0), (s0 + w / 2, y0), (s0 + w / 2, y1), (s0 - w / 2, y1)]


def statue(x, y, z, c=SCULPT, h=2.6):
    k = h / 2.6
    body = lathe([(0.0, 0), (0.5 * k, 0), (0.46 * k, 0.4 * k), (0.36 * k, 1.5 * k), (0.32 * k, 1.95 * k), (0.2 * k, 2.12 * k),
                  (0.0, 2.15 * k)], c, 10).T(x, y, z)
    head = sphere(0.19 * k, c, 8, 5).T(x, y + 2.33 * k, z)
    arm = tube([(x - 0.3 * k, y + 1.85 * k, z), (x - 0.05 * k, y + 1.35 * k, z + 0.3 * k), (x + 0.25 * k, y + 1.45 * k, z + 0.25 * k)],
               0.1 * k, c, 5)
    return [body, head, arm]


# ── The façade (Sabatini) ────────────────────────────────────────────────────
def facade():
    out = []
    S_HALF = RF * PHI_F                                    # 14.6 m of arc on each side

    def ph(s, r=RF):
        return s / r

    # the vestibule body behind the façade, up to the cornice, closed by the curved front
    vest = [(-13.9, 20.4)] + [pol(0, ZC, RF, a) for a in np.linspace(-PHI_F, PHI_F, 25)] + [(13.9, 20.4)]
    out.append(extrude(vest, FOUND, 22.0, granite(), top_c=LEAD_D))
    # its lead roof, a low hip behind the balustrade
    roof = extrude(offset(vest, -1.2), 22.0, 23.2, LEAD)
    LEAD_PARTS.append(roof)

    # plinth and steps (y 0 -> 1.15) on the curve
    out.append(sector(0, ZC, RF - 0.5, RF + 0.45, -PHI_F - 0.02, PHI_F + 0.02, FOUND, 1.15, granite(0.95)))
    for k in range(5):
        r1 = RF + 0.45 + 0.42 * (5 - k)
        out.append(sector(0, ZC, RF, r1, -PHI_F + 0.03, PHI_F - 0.03, FOUND, 0.23 * (k + 1), granite(0.97 + 0.01 * k)))

    BAYS = (-8.6, 0.0, 8.6)
    PIL1 = (-12.9, -4.3, 4.3, 12.9)                         # Doric pilasters of the lower body (pairs at the ends)
    # lower body: pilasters with their bases, the three arches with grilles
    for s in PIL1:
        for ds in ((-0.85, 0.85) if abs(s) > 10 else (0.0,)):
            a0, a1 = ph(s + ds - 0.6), ph(s + ds + 0.6)
            out.append(sector(0, ZC, RF - 0.1, RF + 0.38, a0, a1, 1.15, 11.0, granite(1.03), step=0.6))
            out.append(sector(0, ZC, RF - 0.1, RF + 0.5, ph(s + ds - 0.75), ph(s + ds + 0.75), 1.15, 2.1, granite(1.05), step=0.6))
    for s in BAYS:
        out.append(cyl_panel(0, ZC, RF + 0.03, arch_poly(s, 4.5, 1.15, 6.3, 12), DARK))
        # the iron grille: bars and a fan in the arch
        for k in range(11):
            u = s - 2.0 + 0.4 * k
            p = pol(0, ZC, RF + 0.12, ph(u))
            out.append(B(p[0] - 0.03, p[0] + 0.03, 1.15, 6.3, p[1] - 0.03, p[1] + 0.03, IRON))
        for a in np.linspace(0.25, math.pi - 0.25, 7):
            q0 = pol(0, ZC, RF + 0.12, ph(s)); q1 = pol(0, ZC, RF + 0.12, ph(s + 2.1 * math.cos(a)))
            out.append(tube([(q0[0], 6.3, q0[1]), (q1[0], 6.3 + 2.1 * math.sin(a), q1[1])], 0.035, IRON, 4))
        # archivolt and keystone
        pts = []
        for a in np.linspace(0, math.pi, 13):
            q = pol(0, ZC, RF + 0.12, ph(s + 2.55 * math.cos(a)))
            pts.append((q[0], 6.3 + 2.55 * math.sin(a), q[1]))
        out.append(tube(pts, 0.2, granite(1.06), 5))
        q = pol(0, ZC, RF, ph(s))
        out.append(sector(0, ZC, RF, RF + 0.35, ph(s - 0.35), ph(s + 0.35), 8.6, 9.6, granite(1.07), step=0.6))
        # imposts
        for sx in (-1, 1):
            out.append(sector(0, ZC, RF, RF + 0.2, ph(s + sx * 2.25 - 0.4), ph(s + sx * 2.25 + 0.4), 6.0, 6.35, granite(1.06), step=0.6))
    # ashlar courses (light grooves)
    for y in np.arange(2.6, 10.6, 1.05):
        out.append(sector(0, ZC, RF - 0.05, RF + 0.02, -PHI_F, PHI_F, y, y + 0.04, granite(0.88), step=1.0))
    # lower entablature: architrave, frieze, cornice
    out.append(sector(0, ZC, RF - 0.2, RF + 0.42, -PHI_F, PHI_F, 11.0, 11.6, granite(1.04)))
    out.append(sector(0, ZC, RF - 0.2, RF + 0.36, -PHI_F, PHI_F, 11.6, 12.3, granite(1.0)))
    out.append(sector(0, ZC, RF - 0.2, RF + 0.75, -PHI_F - 0.01, PHI_F + 0.01, 12.3, 12.8, granite(1.08)))

    # upper body: Ionic pilasters and three windows
    for s in PIL1:
        for ds in ((-0.85, 0.85) if abs(s) > 10 else (0.0,)):
            out.append(sector(0, ZC, RF - 0.1, RF + 0.32, ph(s + ds - 0.5), ph(s + ds + 0.5), 12.8, 20.4, granite(1.03), step=0.6))
            out.append(sector(0, ZC, RF - 0.1, RF + 0.45, ph(s + ds - 0.65), ph(s + ds + 0.65), 20.0, 20.6, granite(1.1), step=0.6))
    for s in BAYS:
        out.append(cyl_panel(0, ZC, RF + 0.03, rect_poly(s, 2.6, 14.2, 19.0), GLASS))
        out.append(sector(0, ZC, RF, RF + 0.12, ph(s - 1.65), ph(s - 1.3), 13.8, 19.4, granite(1.06), step=0.6))
        out.append(sector(0, ZC, RF, RF + 0.12, ph(s + 1.3), ph(s + 1.65), 13.8, 19.4, granite(1.06), step=0.6))
        out.append(sector(0, ZC, RF, RF + 0.2, ph(s - 1.75), ph(s + 1.75), 13.6, 13.9, granite(1.07), step=0.6))
        out.append(sector(0, ZC, RF, RF + 0.35, ph(s - 1.95), ph(s + 1.95), 19.5, 19.9, granite(1.08), step=0.6))
        q0 = pol(0, ZC, RF + 0.06, ph(s)); q1 = pol(0, ZC, RF + 0.06, ph(s - 1.3)); q2 = pol(0, ZC, RF + 0.06, ph(s + 1.3))
        out.append(tube([(q1[0], 16.7, q1[1]), (q2[0], 16.7, q2[1])], 0.05, (0.35, 0.3, 0.25), 4))
        out.append(tube([(q0[0], 14.2, q0[1]), (q0[0], 19.0, q0[1])], 0.05, (0.35, 0.3, 0.25), 4))
    # upper entablature and cornice
    out.append(sector(0, ZC, RF - 0.2, RF + 0.4, -PHI_F, PHI_F, 20.6, 21.2, granite(1.04)))
    out.append(sector(0, ZC, RF - 0.2, RF + 0.36, -PHI_F, PHI_F, 21.2, 22.0, granite(1.0)))
    out.append(sector(0, ZC, RF - 0.3, RF + 0.85, -PHI_F - 0.015, PHI_F + 0.015, 22.0, 22.6, granite(1.09)))

    # pediment over the central bay (drawn on the plane tangent to the front of the curve)
    zf = ZC + RF + 0.25
    PA, PB, PH = 5.6, 22.6, 3.6
    out.append(prism_xy([(-PA, PB), (PA, PB), (0.0, PB + PH)], zf - 2.6, zf, granite(1.0)))
    for sx in (-1, 1):                                          # the raking cornices and the roof of the pediment
        a, b = (0.0, PB + PH + 0.25), (sx * (PA + 0.4), PB - 0.05)
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        rk = B(-L / 2, L / 2, -0.3, 0.3, -2.8, 0.55, granite(1.09)).R(0, 0, math.atan2(b[1] - a[1], b[0] - a[0]))
        out.append(rk.T((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, zf))
    out.append(B(-PA, PA, PB - 0.05, PB + 0.3, zf - 2.6, zf + 0.5, granite(1.08)))
    # the cross of Jerusalem in a roundel in the tympanum
    out.append(cyl(0.75, 0.75, 0.12, granite(1.1), 16).R(math.pi / 2, 0, 0).T(0, PB + 1.3, zf + 0.12))
    out.append(B(-0.5, 0.5, PB + 1.2, PB + 1.4, zf + 0.12, zf + 0.22, (0.5, 0.48, 0.45)))
    out.append(B(-0.1, 0.1, PB + 0.8, PB + 1.8, zf + 0.12, zf + 0.22, (0.5, 0.48, 0.45)))
    # the arms with the royal crown on the apex (Franciscan arms)
    ya = PB + PH + 0.2
    out.append(B(-0.9, 0.9, ya, ya + 0.6, zf - 1.6, zf - 0.4, granite(1.05)))
    out.append(cyl(0.75, 0.75, 0.45, SCULPT, 14).R(math.pi / 2, 0, 0).S(1, 1.3, 1).T(0, ya + 1.55, zf - 0.75))
    out.append(cyl(0.55, 0.62, 0.45, SCULPT, 14).T(0, ya + 2.5, zf - 0.95))
    out.append(lathe([(0.62, 0), (0.45, 0.35), (0.2, 0.55), (0, 0.6)], SCULPT, 12).T(0, ya + 2.95, zf - 0.95))
    out.append(B(-0.05, 0.05, ya + 3.5, ya + 4.1, zf - 1.0, zf - 0.9, IRON))
    out.append(B(-0.22, 0.22, ya + 3.82, ya + 3.92, zf - 1.0, zf - 0.9, IRON))
    for sx in (-1, 1):
        out.append(tube([(sx * 0.7, ya + 0.7, zf - 0.75), (sx * 1.15, ya + 1.5, zf - 0.75), (sx * 0.8, ya + 2.4, zf - 0.75)], 0.18, SCULPT, 6))

    # balustrade on the sides, its pedestals and the six statues
    for sx in (-1, 1):
        s0, s1 = (5.7, S_HALF) if sx > 0 else (-S_HALF, -5.7)
        a0, a1 = ph(s0), ph(s1)
        out.append(sector(0, ZC, RF - 0.1, RF + 0.35, a0, a1, 22.6, 22.85, granite(1.05)))
        out.append(sector(0, ZC, RF - 0.1, RF + 0.38, a0, a1, 23.7, 23.95, granite(1.08)))
        for u in np.arange(s0 + 0.35, s1 - 0.2, 0.42):
            p = pol(0, ZC, RF + 0.12, ph(u))
            out.append(cyl(0.11, 0.11, 0.85, granite(1.02), 6, caps=False).T(p[0], 22.85, p[1]))
        for u in ((6.0, 12.35, 14.3) if sx > 0 else (-6.0, -12.35, -14.3)):
            out.append(sector(0, ZC, RF - 0.2, RF + 0.55, ph(u - 0.55), ph(u + 0.55), 22.6, 24.4, granite(1.04), step=0.6))
            p = pol(0, ZC, RF + 0.15, ph(u))
            out += statue(p[0], 24.4, p[1])
    return out


# ── The towers ───────────────────────────────────────────────────────────────
def tower(cx, cz):
    out = []
    h = TOWER[2]
    Y0, Y1 = 32.0, 43.2                     # belfry: foot and cornice
    out.append(B(cx - h, cx + h, FOUND, 22.4, cz - h, cz + h, granite(0.98)))
    out.append(B(cx - h - 0.15, cx + h + 0.15, 22.2, 22.7, cz - h - 0.15, cz + h + 0.15, granite(1.07)))
    out.append(B(cx - h + 0.1, cx + h - 0.1, 22.7, Y0 - 0.4, cz - h + 0.1, cz + h - 0.1, granite(1.0)))      # granite stage
    for nx, nz in ((1, 0), (-1, 0), (0, 1), (0, -1)):                                               # its blind panels
        ox, oz = cx + nx * (h - 0.1), cz + nz * (h - 0.1)
        out.append(plane_panel(ox, oz, nx, nz, rect_poly(0, 3.6, 24.0, 30.2), granite(0.93), eps=0.03))
    out.append(B(cx - h - 0.2, cx + h + 0.2, Y0 - 0.6, Y0, cz - h - 0.2, cz + h + 0.2, granite(1.08)))
    b = h - 0.35
    out.append(B(cx - b, cx + b, Y0, Y1, cz - b, cz + b, STUCCO))                                     # belfry
    for nx, nz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ox, oz = cx + nx * b, cz + nz * b
        out.append(plane_panel(ox, oz, nx, nz, arch_poly(0, 1.8, Y0 + 2.6, Y0 + 6.6, 10), DARK, eps=0.03))
        out.append(plane_panel(ox, oz, nx, nz, arch_poly(0, 2.3, Y0 + 2.6, Y0 + 6.6, 10), granite(1.05), eps=0.015))
        out.append(plane_panel(ox, oz, nx, nz, [(-1.2, Y0 + 2.3), (1.2, Y0 + 2.3), (1.2, Y0 + 2.6), (-1.2, Y0 + 2.6)], granite(1.06), eps=0.08))
        for k in (-1, 1):                                                                          # paired pilasters
            for d in (1.85, 2.45):
                u = k * d
                px, pz = ox + nz * u, oz - nx * u
                out.append(B(px - 0.24 - 0.1 * abs(nz), px + 0.24 + 0.1 * abs(nz), Y0, Y1 - 0.6,
                             pz - 0.24 - 0.1 * abs(nx), pz + 0.24 + 0.1 * abs(nx), granite(1.04)))
        out.append(plane_panel(ox, oz, nx, nz, [(-0.9, Y0 + 2.6), (0.9, Y0 + 2.6), (0.9, Y0 + 3.5), (-0.9, Y0 + 3.5)], IRON, eps=0.1))
    out.append(B(cx - b - 0.35, cx + b + 0.35, Y1 - 0.6, Y1 + 0.1, cz - b - 0.35, cz + b + 0.35, granite(1.08)))   # cornice
    out.append(B(cx - b - 0.1, cx + b + 0.1, Y1 + 0.1, Y1 + 0.7, cz - b - 0.1, cz + b + 0.1, granite(1.03)))
    yc = Y1 + 0.7
    # the bell-shaped lead cap, its neck, ball and cross
    cap = lathe([(b + 0.05, 0), (b + 0.05, 0.35), (b - 0.2, 0.9), (b - 0.65, 2.0), (1.5, 3.0), (0.75, 3.5), (0.42, 3.75), (0.0, 3.8)],
                LEAD, 16).T(cx, yc, cz)
    LEAD_PARTS.append(cap)
    LEAD_PARTS.append(lathe([(0.45, 0), (0.3, 0.5), (0.42, 1.0), (0.25, 1.6), (0.0, 1.7)], LEAD_D, 10).T(cx, yc + 3.7, cz))
    out.append(sphere(0.55, (0.45, 0.44, 0.42), 10, 6).T(cx, yc + 5.9, cz))
    out.append(B(cx - 0.06, cx + 0.06, yc + 6.4, yc + 10.6, cz - 0.06, cz + 0.06, IRON))
    out.append(B(cx - 0.7, cx + 0.7, yc + 9.4, yc + 9.6, cz - 0.05, cz + 0.05, IRON))
    out.append(Mesh([(cx + 0.05, yc + 7.6, cz), (cx + 1.1, yc + 7.7, cz), (cx + 0.05, yc + 8.1, cz)], [(0, 1, 2), (0, 2, 1)], IRON))
    # Jerusalem crosses on the caps (dark lead plaques)
    for nx, nz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ox, oz = cx + nx * (b - 0.45), cz + nz * (b - 0.45)
        out.append(plane_panel(ox, oz, nx, nz, [(-0.45, yc + 1.1), (0.45, yc + 1.1), (0.45, yc + 2.0), (-0.45, yc + 2.0)], LEAD_D, eps=0.02))
    return out


# ── Drum, dome and lantern ───────────────────────────────────────────────────
RAMPS = [math.radians(a) for a in (39, 73, 107, 141)]
CHAPELS = [math.radians(a) for a in (56, 90, 124)]


def dome():
    out = []
    out.append(cyl(R_DRUM, R_DRUM, EAVE - 1.6 - FOUND, STUCCO, 64, caps=False).T(0, FOUND, 0))
    # drum cornice and the attic step under the lead
    out.append(lathe([(R_DRUM, 0), (R_DRUM + 0.25, 0.2), (R_DRUM + 0.3, 0.6), (R_DRUM + 0.75, 0.95), (R_DRUM + 0.8, 1.3),
                      (R_DRUM + 0.1, 1.35), (R_DRUM + 0.1, 1.6), (R_DRUM - 0.1, 1.6)], CREAM, 64).T(0, EAVE - 1.6, 0))
    out.append(lathe([(R_DRUM - 0.3, 0), (R_DRUM - 0.3, 0.45), (R_DRUM - 0.5, 0.5)], CREAM, 64).T(0, EAVE - 0.05, 0))
    # pilasters at the ramps and on either side of the windows, windows over the chapels and at the back
    for side in (-1, 1):
        for a in RAMPS:
            p = side * a
            out.append(sector(0, 0, R_DRUM - 0.2, R_DRUM + 0.35, p - 0.055, p + 0.055, RING_TOP, EAVE - 1.6, CREAM, step=0.7))
        for a in CHAPELS + [math.radians(160)]:
            p = side * a
            out.append(cyl_panel(0, 0, R_DRUM + 0.03, arch_poly(p * R_DRUM, 2.7, 21.5, 27.6, 10), GLASS))
            out.append(cyl_panel(0, 0, R_DRUM + 0.02, arch_poly(p * R_DRUM, 3.4, 21.1, 27.6, 10), CREAM))
    # the lead dome: rise 17 m over the eaves, nearly a half ellipse, cut by the lantern ring
    a, bb, y0 = R_DRUM - 0.3, 14.6, EAVE + 0.4
    tmax = math.acos(5.0 / a)
    prof = [(a * math.cos(t), y0 + bb * math.sin(t)) for t in np.linspace(0, tmax, 14)]
    shell = lathe([(a + 0.25, EAVE + 0.15)] + prof + [(4.4, prof[-1][1] + 0.05)], LEAD, 64)
    LEAD_PARTS.append(shell)
    for k in range(24):                                              # ribs
        ph = 2 * math.pi * k / 24
        pts = [(r * math.sin(ph) * 1.004 + 0.06 * math.sin(ph), y + 0.08, r * math.cos(ph) * 1.004 + 0.06 * math.cos(ph))
               for r, y in prof]
        LEAD_PARTS.append(tube(pts, 0.14, LEAD_D, 4))
    # walkway railing at the foot of the dome and round the lantern
    out.append(tube([(19.25 * math.cos(t), EAVE + 1.4, 19.25 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 65)], 0.05, IRON, 4))
    yl = prof[-1][1]
    out.append(cyl(6.1, 6.1, 0.25, LEAD_D, 32).T(0, yl - 0.2, 0))
    out.append(tube([(6.0 * math.cos(t), yl + 1.0, 6.0 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 33)], 0.05, IRON, 4))
    for k in range(16):
        t = 2 * math.pi * k / 16
        out.append(B(6.0 * math.cos(t) - 0.03, 6.0 * math.cos(t) + 0.03, yl, yl + 1.0, 6.0 * math.sin(t) - 0.03, 6.0 * math.sin(t) + 0.03, IRON))
    # the lantern: eight bays with tall arched windows, cornice, lead cap, ball and cross
    RL = 4.5
    yt = yl + 9.4                                                        # top of the lantern walls
    out.append(cyl(RL, RL, yt - yl, CREAM, 32, caps=False).T(0, yl, 0))
    for k in range(8):
        p = 2 * math.pi * k / 8
        out.append(sector(0, 0, RL - 0.1, RL + 0.3, p - 0.07, p + 0.07, yl, yt, (0.96, 0.94, 0.86), step=0.5))
        q = p + math.pi / 8
        out.append(cyl_panel(0, 0, RL + 0.03, arch_poly(q * RL, 1.3, yl + 1.7, yt - 1.6, 8), DARK))
    out.append(lathe([(RL, 0), (RL + 0.3, 0.25), (RL + 0.45, 0.65), (RL + 0.5, 0.9), (RL - 0.1, 0.95)], CREAM, 32).T(0, yt, 0))
    yk = yt + 0.9
    cap = lathe([(RL + 0.25, 0), (RL + 0.1, 0.7), (RL - 0.5, 2.0), (2.8, 3.1), (1.4, 3.85), (0.6, 4.15), (0.0, 4.2)], LEAD, 32).T(0, yk, 0)
    LEAD_PARTS.append(cap)
    LEAD_PARTS.append(lathe([(0.7, 0), (0.45, 0.6), (0.6, 1.2), (0.35, 1.9), (0.25, 2.3), (0.0, 2.4)], LEAD_D, 12).T(0, yk + 4.1, 0))
    out.append(sphere(0.8, (0.47, 0.46, 0.43), 12, 7).T(0, yk + 7.0, 0))
    out.append(B(-0.09, 0.09, yk + 7.7, 72.0, -0.09, 0.09, IRON))
    out.append(B(-1.0, 1.0, 70.0, 70.25, -0.07, 0.07, IRON))
    for sx in (-1, 1):                                                   # the wrought-iron scrolls of the cross
        out.append(tube([(sx * 0.1, yk + 8.4, 0), (sx * 0.6, yk + 9.2, 0), (sx * 0.45, yk + 10.0, 0), (sx * 0.1, yk + 10.3, 0)], 0.05, IRON, 4))
    print(f"lantern foot {yl:.1f}, walls to {yt:.1f}, cap {yk:.1f}..{yk + 4.2:.1f}, ball {yk + 7.0:.1f}")
    return out


def ramp(phi, c=LEAD):
    """A lead-covered buttress ramp: a cove from the drum (y = RAMP_TOP) down to the roof of the chapel ring, 7.5 m out."""
    w = 1.75
    curve = [(R_DRUM - 0.4 + 7.8 * (1 - math.cos(t)), RAMP_TOP - (RAMP_TOP - RING_TOP) * math.sin(t)) for t in np.linspace(0, math.pi / 2, 9)]
    poly = curve + [(R_DRUM - 0.4, RING_TOP)]
    pts, tris = triangulate(poly)
    ms = []
    for x, sgn in ((-w, -1.0), (w, 1.0)):
        ms.append(orient_dir(Mesh([(x, y, r) for r, y in pts], tris, c), (sgn, 0, 0)))
    V, F = [], []
    for k in range(len(curve) - 1):
        (r0, y0), (r1, y1) = curve[k], curve[k + 1]
        o = len(V)
        V += [(-w, y0, r0), (w, y0, r0), (w, y1, r1), (-w, y1, r1)]
        F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    top = orient_dir(Mesh(V, F, c), (0, 1, 0.6))
    m = merge(ms + [top])
    m.R(0, phi, 0)
    return m


def chapel(phi):
    out = []
    cx, cz = pol(0, 0, CHAPEL_R, phi)
    out.append(cyl(4.9, 4.9, 1.2, STUCCO, 24).T(cx, RING_TOP - 0.2, cz))
    out.append(cyl(5.1, 5.1, 0.3, CREAM, 24).T(cx, RING_TOP + 0.9, cz))
    d = lathe([(4.85, 0), (4.6, 1.1), (3.9, 2.2), (2.8, 3.0), (1.2, 3.45), (0.9, 3.5)], LEAD, 24).T(cx, RING_TOP + 1.2, cz)
    LEAD_PARTS.append(d)
    for k in range(12):                                                  # ribs
        t = 2 * math.pi * k / 12
        pts = [(cx + r * 1.01 * math.sin(t), RING_TOP + 1.2 + y + 0.05, cz + r * 1.01 * math.cos(t))
               for r, y in ((4.85, 0), (4.6, 1.1), (3.9, 2.2), (2.8, 3.0), (1.2, 3.45))]
        LEAD_PARTS.append(tube(pts, 0.07, LEAD_D, 4))
    y = RING_TOP + 4.6
    out.append(cyl(1.15, 1.15, 2.4, (0.95, 0.93, 0.87), 12).T(cx, y, cz))
    for k in range(6):
        out.append(cyl_panel(cx, cz, 1.18, arch_poly((k + 0.5) * 2 * math.pi / 6 * 1.18, 0.45, y + 0.45, y + 1.75, 6), DARK))
    LEAD_PARTS.append(lathe([(1.35, 0), (1.2, 0.4), (0.75, 0.95), (0.25, 1.2), (0.0, 1.25)], LEAD, 12).T(cx, y + 2.4, cz))
    out.append(sphere(0.22, (0.45, 0.44, 0.42), 8, 5).T(cx, y + 3.9, cz))
    out.append(B(cx - 0.04, cx + 0.04, y + 3.6, y + 5.2, cz - 0.04, cz + 0.04, IRON))
    out.append(B(cx - 0.35, cx + 0.35, y + 4.7, y + 4.8, cz - 0.03, cz + 0.03, IRON))
    return out


# ── The chapel ring, the wings beside the façade and the apse block ─────────
CHURCH = [(10.44, -20.61), (13.94, -20.49), (14.06, -19.94), (24.21, -19.65), (24.33, -22.8), (25.25, -22.82), (25.2, -20.39),
          (26.95, -16.72), (28.31, -13.32), (29.68, -7.77), (30.41, -1.82), (30.3, 3.41), (29.58, 8.32), (28.56, 12.27),
          (27.55, 15.11), (26.07, 18.52), (30.08, 18.66), (30.57, 18.68), (30.66, 25.46), (30.61, 27.96), (17.56, 30.87),
          (13.65, 31.73), (-13.98, 31.52), (-17.07, 30.81), (-29.68, 27.95), (-29.77, 21.81), (-21.76, 23.62), (-29.66, 12.28),
          (-29.62, -12.86), (-26.58, -12.93), (-26.53, -15.53), (-23.87, -19.36), (-14.23, -19.24), (-14.18, -20.44),
          (-10.56, -20.57), (-10.73, -38.57), (10.49, -38.4)]


def walls_col(ring, y0, y1, colfn):
    """Vertical walls along a ring (outward), each side coloured by colfn(midpoint, outward normal)."""
    from meshkit import _orient
    P = _orient(ring, True)
    out = []
    for i in range(len(P)):
        (x0, z0), (x1, z1) = P[i], P[(i + 1) % len(P)]
        nx, nz = z1 - z0, -(x1 - x0)
        c = colfn(((x0 + x1) / 2, (z0 + z1) / 2), (nx, nz))
        out.append(Mesh([(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)], [(0, 2, 1), (0, 3, 2)], c))
    return merge(out)


def ring_block():
    out = []

    def col(mid, n):
        return STUCCO if mid[1] > 18 else BRICK
    out.append(walls_col(CHURCH, FOUND, RING_TOP, col))
    from meshkit import cap
    LEAD_PARTS.append(cap(CHURCH, RING_TOP, LEAD_D))
    out.append(extrude(offset(CHURCH, 0.25), RING_TOP - 0.5, RING_TOP + 0.3, (0.76, 0.68, 0.58), top_c=(0.62, 0.6, 0.58)))
    # blind arches of the brick side walls (the arcades of the old cloister walk) and a few windows
    for sx in (-1, 1):
        xw = 29.65 if sx > 0 else -29.65
        for z in np.arange(-9.5, 11.0, 4.0):
            out.append(plane_panel(xw, z, sx, 0, arch_poly(0, 2.8, 1.5, 9.0, 8), BRICK_D, eps=0.05))
            out.append(plane_panel(xw, z, sx, 0, rect_poly(0, 0.9, 10.6, 12.3), DARK, eps=0.06))
    # the wings beside the façade: rendered, three floors of windows towards the plaza
    for sx in (-1, 1):
        if sx > 0:
            wing = [(13.9, 18.5), (26.07, 18.52), (30.57, 18.68), (30.61, 27.96), (17.56, 30.87), (13.75, 31.7)]
        else:
            wing = [(-13.9, 18.5), (-21.0, 18.5), (-21.76, 23.62), (-29.77, 21.81), (-29.68, 27.95), (-17.07, 30.81), (-13.98, 31.52)]
        out.append(extrude(wing, FOUND, 17.2, STUCCO, top_c=LEAD_D))
        out.append(extrude(offset(wing, 0.3), 16.8, 17.4, CREAM))
        LEAD_PARTS.append(extrude(offset(wing, -1.0), 17.4, 18.6, LEAD))
        a, b = ((17.56, 30.87), (30.61, 27.96)) if sx > 0 else ((-29.68, 27.95), (-17.07, 30.81))
        nx, nz = b[1] - a[1], -(b[0] - a[0])
        if sx < 0:
            nx, nz = -nx, -nz
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        mx, mz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        for y0 in (2.4, 7.2, 12.0):
            for u in np.linspace(-L / 2 + 1.8, L / 2 - 1.8, 4):
                out.append(plane_panel(mx, mz, nx, nz, rect_poly(u, 1.2, y0, y0 + 2.3), GLASS, eps=0.05))
                out.append(plane_panel(mx, mz, nx, nz, rect_poly(u, 1.6, y0 + 2.4, y0 + 2.7), CREAM, eps=0.08))
                out.append(plane_panel(mx, mz, nx, nz, rect_poly(u, 1.6, y0 - 0.25, y0), CREAM, eps=0.08))
    # the apse block behind the rotunda (bare brick) and its low lead roof
    ap = [(-10.6, -20.0), (10.5, -20.0), (10.5, -38.4), (-10.7, -38.6)]
    out.append(extrude(ap, FOUND, 25.0, BRICK, top_c=LEAD_D))
    out.append(extrude(offset(ap, 0.3), 24.7, 25.3, (0.76, 0.68, 0.58)))
    LEAD_PARTS.append(frustum(10.9, 9.5, 25.3, 5.0, 3.5, 27.6, LEAD).T(-0.1, 0, -29.3))
    for x in (-6.0, 0.0, 6.0):
        for y0 in (6.0, 13.0, 19.5):
            out.append(plane_panel(x, -38.5, 0, -1, rect_poly(0, 1.3, y0, y0 + 2.6), DARK, eps=0.05))
    return out


def frustum(ax, az, y0, bx, bz, y1, c):
    """A hipped roof from a rectangle ±ax × ±az at y0 up to ±bx × ±bz at y1 (bz may be 0: a ridge)."""
    lo = [(-ax, y0, -az), (ax, y0, -az), (ax, y0, az), (-ax, y0, az)]
    hi = [(-bx, y1, -bz), (bx, y1, -bz), (bx, y1, bz), (-bx, y1, bz)]
    F = []
    for i in range(4):
        j = (i + 1) % 4
        F += [(i, 4 + j, j), (i, 4 + i, 4 + j)]
    if bx > 0 and bz > 0:
        F += [(4, 6, 5), (4, 7, 6)]
    return Mesh(lo + hi, F, c)


def roof_rect(x0, x1, z0, z1, y0, rise, c, along="x", hip=True, overhang=0.4):
    ax, az = (x1 - x0) / 2 + overhang, (z1 - z0) / 2 + overhang
    if along == "x":
        bx, bz = (ax - (az if hip else 0.0)), 0.0
    else:
        bx, bz = 0.0, (az - (ax if hip else 0.0))
    m = frustum(ax, az, y0, max(bx, 0.01) if along == "x" else 0.0, max(bz, 0.01) if along == "z" else 0.0, y0 + rise, c)
    return m.T((x0 + x1) / 2, 0, (z0 + z1) / 2)


def windows_row(x0, x1, z, side, ys, step, c=GLASS, w=1.1, h=1.9, axis="z"):
    out = []
    for y0 in ys:
        for u in np.arange(x0 + step / 2, x1 - step / 2 + 0.01, step):
            if axis == "z":
                out.append(plane_panel(u, z, 0, side, rect_poly(0, w, y0, y0 + h), c, eps=0.05))
            else:
                out.append(plane_panel(z, u, side, 0, rect_poly(0, w, y0, y0 + h), c, eps=0.05))
    return out


# ── The convent (OSM ways 105547723, 253298714, 253298716) ──────────────────
def convent():
    out = []
    # back range (west): rendered white, four floors over the lower ground, slate mansard with dormers
    out.append(extrude([(-29.6, -52.3), (40.7, -52.6), (40.6, -41.8), (-29.6, -41.8)], FOUND, 13.4, WHITE, top_c=SLATE))
    out.append(B(-29.9, 41.0, 13.1, 13.6, -52.9, -41.5, (0.8, 0.78, 0.74)))
    out.append(roof_rect(-29.6, 40.7, -52.45, -41.8, 13.6, 3.6, SLATE, "x", hip=True, overhang=0.2))
    for x in np.arange(-26.0, 39.0, 4.6):
        out.append(B(x - 0.75, x + 0.75, 13.6, 15.6, -53.0, -51.4, WHITE))
        out.append(frustum(0.95, 0.85, 0, 0.95, 0.0, 0.7, SLATE).T(x, 15.6, -52.2))
        out.append(plane_panel(x, -53.0, 0, -1, rect_poly(0, 0.8, 13.9, 15.2), GLASS, eps=0.03))
    out += windows_row(-28.0, 40.0, -52.5, -1, (-2.6, 0.9, 4.4, 7.9, 11.0), 3.2)
    # south-west range: bare brick, tile hipped roof
    out.append(extrude([(-29.6, -41.8), (-29.6, -19.6), (-14.2, -19.3), (-10.6, -20.0), (-10.7, -41.8)], FOUND, 20.5, BRICK, top_c=TILE))
    out.append(B(-29.95, -10.4, 20.2, 20.8, -42.0, -19.2, (0.76, 0.68, 0.58)))
    out.append(roof_rect(-29.6, -10.7, -41.8, -19.5, 20.8, 3.4, TILE, "z", hip=True, overhang=0.3))
    out += windows_row(-40.0, -21.5, -29.6, -1, (-1.5, 3.5, 8.5, 13.5, 17.5), 3.6, c=DARK, w=0.9, h=1.6, axis="x")
    # north-west block round the courtyard 253298729 (flat lead roofs)
    nw = [(10.5, -41.8), (40.6, -41.8), (40.5, -26.0), (30.2, -26.0), (30.1, -22.6), (24.3, -22.8), (24.2, -19.7),
          (14.1, -19.9), (13.9, -20.5), (10.5, -20.6)]
    court = [(14.2, -41.0), (22.9, -41.0), (22.8, -32.2), (14.1, -32.0)]
    out.append(extrude(nw, FOUND, 13.0, WHITE, holes=[court], top_c=LEAD_D))
    out.append(extrude(offset(nw, 0.2), 12.7, 13.3, (0.8, 0.78, 0.74), holes=[offset(court, -0.2)]))
    out.append(extrude(court, FOUND, -3.4, PAVE))                                       # the floor of the courtyard
    out.append(B(-10.7, 10.5, FOUND, 12.0, -41.8, -38.4, WHITE))
    out += windows_row(14.5, 40.0, -26.0, 1, (3.0, 7.0), 3.4)
    # north range (tile, gabled along z) with the octagonal lantern of its chapel
    out.append(extrude([(38.3, -26.0), (40.5, -26.0), (40.4, -31.7), (53.8, -32.2), (54.0, 3.6), (50.9, 3.4), (50.9, 23.6),
                        (40.7, 23.6), (40.7, 18.6), (39.2, 18.8)], FOUND, 14.0, STUCCO, top_c=TILE))
    out.append(roof_rect(39.0, 53.9, -32.0, 3.5, 14.0, 4.0, TILE, "z", hip=True, overhang=0.4))
    out.append(roof_rect(39.4, 50.9, 3.5, 23.6, 14.0, 3.6, TILE, "z", hip=True, overhang=0.4))
    out += windows_row(-30.0, 22.0, 53.9, 1, (1.5, 5.5, 9.5), 3.4, axis="x")
    out += windows_row(-30.0, 22.0, 38.5, -1, (17.5,), 99, axis="x")
    oc = [(46.5, -0.6), (49.5, -3.5), (49.3, -8.1), (46.4, -10.6), (42.3, -10.6), (39.8, -7.9), (39.6, -3.6), (42.6, -0.7)]
    out.append(extrude(oc, 14.0, 19.5, STUCCO, top_c=LEAD_D))
    out.append(extrude(offset(oc, 0.25), 19.2, 19.8, CREAM))
    ocx, ocz = 44.55, -5.6
    LEAD_PARTS.append(lathe([(5.0, 0), (4.4, 1.2), (3.2, 2.3), (1.4, 2.9), (0.6, 3.0)], LEAD, 8).R(0, math.pi / 8, 0).T(ocx, 19.8, ocz))
    out.append(cyl(0.7, 0.7, 1.4, CREAM, 8).T(ocx, 22.6, ocz))
    LEAD_PARTS.append(cyl(0.9, 0.0, 1.2, LEAD, 8).T(ocx, 24.0, ocz))
    for k in range(8):
        a, b = oc[k], oc[(k + 1) % 8]
        mx, mz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        out.append(plane_panel(mx, mz, mx - ocx, mz - ocz, arch_poly(0, 1.0, 15.3, 17.8, 6), GLASS, eps=0.05))
    # the low range between the church and the north range
    ns = [(30.7, 25.5), (40.7, 25.4), (40.7, 18.6), (33.8, 19.0), (34.1, -25.9), (30.2, -26.0), (30.1, -22.6), (29.0, -22.7),
          (28.9, -13.3), (29.7, -7.8), (30.4, -1.8), (30.3, 3.4), (29.6, 8.3), (28.6, 12.3), (30.3, 12.0), (30.1, 18.7), (30.6, 18.7)]
    out.append(extrude(ns, FOUND, 11.5, STUCCO, top_c=LEAD_D))
    out.append(extrude(offset(ns, 0.2), 11.2, 11.7, CREAM))
    out += windows_row(28.5, 39.5, 25.45, 1, (2.0, 6.5), 3.6)
    return out


# ── The forecourt: railing on granite piers, paving ─────────────────────────
FENCE = [(-17.1, 30.8), (-18.6, 37.4), (-14.7, 39.5), (-10.5, 41.1), (-6.2, 42.1), (-1.9, 42.7), (2.6, 42.7), (6.9, 42.1), (11.2, 41.1),
         (15.4, 39.5), (19.3, 37.4), (17.6, 30.9)]


def forecourt():
    out = []
    pave = FENCE + [(13.7, 31.7), (-14.0, 31.5)]
    out.append(extrude(pave, FOUND, 0.08, PAVE))
    for i, (x, z) in enumerate(FENCE):
        out.append(B(x - 0.4, x + 0.4, 0.0, 2.6, z - 0.4, z + 0.4, granite(1.03)))
        out.append(B(x - 0.48, x + 0.48, 2.5, 2.75, z - 0.48, z + 0.48, granite(1.08)))
        out.append(sphere(0.3, granite(1.06), 8, 5).T(x, 3.05, z))
    for (xa, za), (xb, zb) in zip(FENCE, FENCE[1:]):
        L = math.hypot(xb - xa, zb - za)
        n = max(2, int(L / 0.14))
        for k in range(1, n):
            t = k / n
            x, z = xa + (xb - xa) * t, za + (zb - za) * t
            out.append(B(x - 0.02, x + 0.02, 0.4, 2.3, z - 0.02, z + 0.02, IRON))
        for y in (0.45, 2.15):
            out.append(tube([(xa, y, za), (xb, y, zb)], 0.035, IRON, 4))
        out.append(tube([(xa, 0.2, za), (xb, 0.2, zb)], 0.22, granite(0.98), 4))
    return out


def build():
    parts = []
    parts += facade()
    for sx in (-1, 1):
        parts += tower(sx * TOWER[0], TOWER[1])
    parts += dome()
    for sx in (-1, 1):
        for a in RAMPS:
            LEAD_PARTS.append(ramp(sx * a))
        for a in CHAPELS:
            parts += chapel(sx * a)
    parts += ring_block()
    parts += convent()
    parts += forecourt()
    return merge(parts), merge(LEAD_PARTS)


def main():
    out = ROOT / "models" / "Q2473884"
    out.mkdir(parents=True, exist_ok=True)
    stone, lead = build()
    tris, size = write_glb(out / "model.glb", [("san_francisco_el_grande", stone), ("lead_roofs", lead, {"material": "lead"})],
                           roughness=0.9, materials={"lead": {"metallic": 0.35, "roughness": 0.45}})
    m = merge([stone, lead])
    lo, hi = m.v.min(0), m.v.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")


if __name__ == "__main__":
    main()
