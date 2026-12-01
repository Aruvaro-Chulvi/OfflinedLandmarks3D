"""
Palacio Real de La Granja de San Ildefonso (Q1540732), Real Sitio de San Ildefonso (Segovia) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Teodoro Ardemans (first palace and Real Colegiata, 1721–1724, died 1726), enlarged by Andrea
Procaccini and Sempronio Subisati (the two open courtyards, 1727–1737) and with the garden façade designed by
Filippo Juvarra (died 1736) and built by Giovanni Battista Sacchetti (died 1764), 1736–1739. Public domain.

What is modelled: the palace round its inner courtyard, the Real Colegiata de la Santísima Trinidad in the
middle of the town front (its central dome with lantern and spire, the two bell towers with their slate cupolas
and spires, the curved front), the two open courtyards of the town front — the Patio de la Herradura (west of the
Colegiata, closed by the horseshoe-shaped bay that gives it its name) and the Patio de Coches (east), both with
their paved floors and the railings that close them — and the garden façade towards the parterre with Juvarra's
giant order of fluted Corinthian columns and pilasters, its balustrade and the attic with the royal arms and
statues, plus the paved terrace in front of it. Not modelled: the gardens, the Casa de Oficios, the Casa de
Canónigos, the Antigua Casa de las Damas and the other buildings of the town.

Measurements (see meta.json for the sources):
- OpenStreetMap relation 1253415 (the palace: outline 154.8 × 81 m, the inner courtyard, 58 building:part pieces
  with their heights, roof shapes and roof directions) and way 83805660 (the Real Colegiata, 31 building:parts:
  central dome to 27 m, lantern to 33 m and spire to 44 m; towers to 15 m, cupolas to 20.5 m, spires to 26 m).
  The volumes and roofs of the model are those pieces, as mapped (© OpenStreetMap contributors, ODbL). Two blocks
  beside the central body that have no building:part (between the courtyards) take 13 m walls and a hipped roof
  to 17 m, as the PNOA orthophoto shows them roofed like the rest.
- The long axis of the palace is at 38.84° (the roof directions of the OSM parts): the garden façade faces 128.84°
  (south-east), towards the parterre and the Cascada Nueva; the town front with the Colegiata faces 308.84°.
- PNOA orthophoto (IGN): the two open courtyards, the paved terrace in front of the garden façade (≈ 14 m deep,
  then the parterre) and the railings across the open ends of the courtyards.
- Photos (Wikimedia Commons) for the façades: ground floor, main floor with balconies and a mezzanine; granite
  dressings on a pink/ochre render; the giant order of the garden façade from the plinth to the cornice
  (≈ 12.6 m), balustrade with urns, the central attic with statues to ≈ 20 m; slate mansard roofs with dormers.
Colours: pink-ochre render (#cfac84 in OSM, pinker on the Colegiata), light grey granite of the Guadarrama for
pilasters, cornices, quoins and plinths, dark slate roofs.

Axes (docs/MODEL_SPEC.md): +Y up, the garden façade faces +Z (heading 128.84°), +X to the north-east (Patio de
Coches); origin on the ground at the centroid of the OSM outline of the palace.

    python model_sources/Q1540732_palacio_real_de_la_granja.py   -> models/Q1540732/model.glb
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, triangulate, ring_area, cap, walls, offset, write_glb  # noqa: E402

QID = "Q1540732"
OUT = ROOT / "models" / QID / "model.glb"
HEADING = 128.84
rng = np.random.default_rng(1721)

# ── Colours ──────────────────────────────────────────────────────────────────
RENDER = (0.90, 0.78, 0.66)            # pink-ochre render of the palace
RENDER_C = (0.92, 0.74, 0.64)          # pinker render of the Colegiata
GRANITE = (0.76, 0.745, 0.71)          # Guadarrama granite dressings
GRANITE_D = (0.64, 0.63, 0.60)         # plinths, foundations
SLATE = (0.30, 0.32, 0.36)
SLATE_L = (0.38, 0.40, 0.44)
LEAD = (0.45, 0.47, 0.50)
GLASS = (0.14, 0.15, 0.17)
SHUTTER = (0.88, 0.88, 0.85)           # white shutters of the windows
IRON = (0.10, 0.10, 0.11)
MARBLE = (0.92, 0.91, 0.88)
PAVE = (0.80, 0.77, 0.70)              # granite setts of the courtyards
PAVE_T = (0.84, 0.80, 0.72)            # the terrace on the garden side
GILT = (0.70, 0.58, 0.30)

FOUND = -3.5

D = json.loads((Path(__file__).with_name(QID + "_osm.json")).read_text("utf-8"))
OUTLINE = [tuple(p) for p in D["palace"]["outline"][0]]
COURT = [tuple(p) for p in D["palace"]["courts"][0]]
COL_OUT = [tuple(p) for p in D["colegiata"]["outline"][0]]
COURT_X = offset(COURT, 3.2)          # the inner courtyard with its ground-floor galleries


# ── Small helpers ────────────────────────────────────────────────────────────
def tint(c, k=0.02):
    return tuple(np.clip(np.array(c) * (1 + rng.normal(0, k)), 0, 1))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def sphere(r, c, seg=10, rings=6):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def ccw(P):
    P = [tuple(p) for p in P]
    if len(P) > 1 and math.dist(P[0], P[-1]) < 1e-6:
        P = P[:-1]
    return P if ring_area(P) > 0 else P[::-1]


def centroid(P):
    P = np.array(P, float)
    x, z = P[:, 0], P[:, 1]
    a = x * np.roll(z, -1) - np.roll(x, -1) * z
    A = a.sum() / 2
    if abs(A) < 1e-9:
        return tuple(P.mean(0))
    return (float(((x + np.roll(x, -1)) * a).sum() / (6 * A)), float(((z + np.roll(z, -1)) * a).sum() / (6 * A)))


def inside(x, z, P):
    ins = False
    for i in range(len(P)):
        (xi, zi), (xj, zj) = P[i], P[i - 1]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi) + xi:
            ins = not ins
    return ins


def clip(P, axis, val, keep_less):
    out = []
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        ia = (a[axis] <= val) if keep_less else (a[axis] >= val)
        ib = (b[axis] <= val) if keep_less else (b[axis] >= val)
        if ia:
            out.append(a)
        if ia != ib:
            t = (val - a[axis]) / (b[axis] - a[axis])
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def clip_rect(P, x0, x1, z0, z1):
    for ax, v, k in ((0, x0, False), (0, x1, True), (1, z0, False), (1, z1, True)):
        P = clip(P, ax, v, k)
    return P


def outward(m, cx, cy, cz):
    """Turn every triangle so that it faces away from the point (cx, cy, cz) (domes, pyramids)."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    flip = np.einsum("ij,ij->i", n, (a + b + c) / 3 - np.array([cx, cy, cz])) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def compass_vec(deg):
    """A compass direction in the model's (x, z): +Z = HEADING, +X = HEADING − 90°."""
    a = math.radians(deg - HEADING)
    return np.array([-math.sin(a), math.cos(a)])


class Face:
    """A wall plane: a = start point (x, z), t = direction along the wall, n = outward normal; local (u, y, w)."""

    def __init__(self, a, t, n):
        self.a, self.t, self.n = np.asarray(a, float), np.asarray(t, float), np.asarray(n, float)

    def P(self, u, y, w):
        p = self.a + self.t * u + self.n * w
        return (p[0], y, p[1])

    def poly(self, pts, c, w=0.05):
        V = [self.P(u, y, w) for u, y in pts]
        F = [(0, i, i + 1) for i in range(1, len(V) - 1)]
        m = Mesh(V, F, c)
        a, b, cc = np.array(V[0]), np.array(V[1]), np.array(V[2])
        nn = np.cross(b - a, cc - a)
        if np.dot([nn[0], nn[2]], self.n) < 0:
            m.f = m.f[:, ::-1]
        return m

    def slab(self, u0, u1, y0, y1, w0, w1, c):
        P = [self.P(u, y, w) for w in (w0, w1) for y in (y0, y1) for u in (u0, u1)]
        quads = [(4, 5, 7, 6), (1, 0, 2, 3), (0, 4, 6, 2), (5, 1, 3, 7), (6, 7, 3, 2), (0, 1, 5, 4)]
        V, F = [], []
        for q in quads:
            o = len(V); V += [P[k] for k in q]; F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
        m = Mesh(V, F, c)
        ctr = np.mean(np.array(P), 0)
        for k in range(0, len(F), 2):
            a, b, cc = (np.array(V[i]) for i in F[k])
            if np.dot(np.cross(b - a, cc - a), (a + b + cc) / 3 - ctr) < 0:
                m.f[k] = m.f[k][::-1]; m.f[k + 1] = m.f[k + 1][::-1]
        return m


def arch_pts(u, y0, ys, half, seg=6):
    pts = [(u - half, y0), (u + half, y0)]
    pts += [(u + half * math.cos(a), ys + half * math.sin(a)) for a in np.linspace(0, math.pi, seg + 1)]
    return pts


def rect_pts(u, y, w, h):
    return [(u - w / 2, y - h / 2), (u + w / 2, y - h / 2), (u + w / 2, y + h / 2), (u - w / 2, y + h / 2)]


def urn(x, y, z, s=1.0, c=GRANITE):
    return lathe([(0.0, 0.0), (0.28 * s, 0.0), (0.18 * s, 0.25 * s), (0.34 * s, 0.6 * s), (0.2 * s, 0.95 * s),
                  (0.1 * s, 1.05 * s), (0.12 * s, 1.25 * s), (0.0, 1.3 * s)], c, 8).T(x, y, z)


def statue(x, y, z, h=2.4, c=MARBLE, seg=8):
    k = h / 4.2
    body = lathe([(0.0, 0.0), (0.62, 0.0), (0.62, 0.25), (0.55, 0.3), (0.62, 1.6), (0.55, 2.6), (0.62, 3.05),
                  (0.42, 3.35), (0.18, 3.45), (0.0, 3.46)], c, seg)
    head = sphere(0.3, c, seg, 5).T(0, 3.72, 0)
    return merge([body, head]).S(k).T(x, y, z)


# ── OSM building parts → volumes ─────────────────────────────────────────────
def roof_volume(P, y0, h, shape, rh, direction, wall_c, roof_c):
    """Walls from y0 and the roof of an OSM building:part (flat, skillion, pyramidal, dome, gabled ≈ hipped)."""
    P = ccw(P)
    if shape in (None, "flat") or rh <= 0:
        shape, rh = "flat", 0.0
    E = h - rh
    out = []
    if shape == "skillion":
        d = compass_vec(direction if direction is not None else HEADING)
        s = np.array([np.dot(p, d) for p in P])
        t = (s - s.min()) / max(s.max() - s.min(), 1e-6)
        ys = h - rh * t
        lo = max(min(E, h), y0)
        for c, ya, yb in ((wall_c, lambda i: y0, lambda i: lo), (roof_c, lambda i: lo, lambda i: ys[i])):
            V, F = [], []
            for i in range(len(P)):
                j = (i + 1) % len(P)
                (xa, za), (xb, zb) = P[i], P[j]
                if yb(i) - ya(i) < 0.01 and yb(j) - ya(j) < 0.01:
                    continue
                o = len(V)
                V += [(xa, ya(i), za), (xb, ya(j), zb), (xb, yb(j), zb), (xa, yb(i), za)]
                F += [(o, o + 2, o + 1), (o, o + 3, o + 2)]
            if V:
                out.append(Mesh(V, F, c))
        pts, tris = triangulate(P)
        yv = []
        for q in pts:
            k = min(range(len(P)), key=lambda i: math.dist(P[i], q))
            yv.append(ys[k])
        out.append(Mesh(np.stack([pts[:, 0], yv, pts[:, 1]], 1), tris[:, ::-1], roof_c))
        return out
    if shape == "flat" and y0 < 0 and h > 14.5:
        # tall flat-topped parts stand above the mansards round them: their top storey is slate-hung
        out += [walls(P, y0, h - 4.0, wall_c), walls(P, h - 4.0, h, roof_c)]
    elif E - y0 > 0.05:
        out.append(walls(P, y0, E, wall_c))
    if shape == "flat":
        out.append(cap(P, h, roof_c))
        return out
    cx, cz = centroid(P)
    if shape in ("pyramidal", "gabled", "hipped"):
        V, F = [], []
        for i in range(len(P)):
            j = (i + 1) % len(P)
            o = len(V)
            V += [(P[i][0], E, P[i][1]), (P[j][0], E, P[j][1]), (cx, h, cz)]
            F.append((o, o + 1, o + 2))
        return out + [outward(Mesh(V, F, roof_c), cx, E - 1.0, cz)]
    if shape in ("dome", "onion"):
        K = 6
        A = np.linspace(0, math.pi / 2, K + 1)
        Pn = np.array(P, float)
        n = len(Pn)
        V, F = [], []
        for a in A[:-1]:
            k = math.cos(a)
            for p in Pn:
                V.append((cx + (p[0] - cx) * k, E + rh * math.sin(a), cz + (p[1] - cz) * k))
        top = len(V); V.append((cx, h, cz))
        for r in range(K - 1):
            for i in range(n):
                j = (i + 1) % n
                a0, a1, b0, b1 = r * n + i, r * n + j, (r + 1) * n + i, (r + 1) * n + j
                F += [(a0, a1, b1), (a0, b1, b0)]
        for i in range(n):
            F.append(((K - 1) * n + i, (K - 1) * n + (i + 1) % n, top))
        return out + [outward(Mesh(V, F, roof_c), cx, E - 0.5, cz)]
    out.append(cap(P, h, roof_c))
    return out


def part_volumes(parts, wall_c, roof_c):
    out = []
    for p in parts:
        t = p["t"]
        h = float(t.get("height", 10))
        mh = float(t.get("min_height", 0))
        y0 = FOUND if mh == 0 else mh
        shape = t.get("roof:shape")
        rh = float(t.get("roof:height", 0) or 0)
        dr = float(t["roof:direction"]) if "roof:direction" in t else None
        rc = tint(roof_c, 0.03) if shape not in ("dome",) else tint(LEAD if h > 20 else roof_c, 0.03)
        if t.get("building:part") == "roof":
            wc = rc
        else:
            wc = tint(wall_c, 0.015)
        out += roof_volume(p["p"], y0, h, shape, rh, dr, wc, rc)
    return out


# ── Dressing of the walls: windows, pilasters, cornices ──────────────────────
FLOORS3 = [("rect", 1.2, 1.5, 2.7, False), ("rect", 5.6, 1.5, 3.0, True), ("rect", 9.9, 1.3, 1.6, False)]
FLOORS2 = [("rect", 1.2, 1.5, 2.6, False), ("rect", 5.4, 1.5, 2.9, True)]
COURT_FLOORS = [("arch", 0.0, 2.2, 3.9, False), ("arch", 5.6, 1.6, 3.3, True)]


def window(f, u, y0, w, h, balcony, kind="rect"):
    out = []
    if kind == "arch":
        out.append(f.poly(arch_pts(u, y0 - 0.2, y0 + h - w / 2, w / 2 + 0.28), GRANITE, 0.03))
        out.append(f.poly(arch_pts(u, y0, y0 + h - w / 2, w / 2), GLASS, 0.06))
    else:
        out.append(f.poly(rect_pts(u, y0 + h / 2, w + 0.55, h + 0.5), GRANITE, 0.03))
        out.append(f.poly(rect_pts(u, y0 + h / 2, w, h), GLASS, 0.06))
        out.append(f.poly(rect_pts(u - w * 0.36, y0 + h / 2, w * 0.24, h * 0.94), SHUTTER, 0.07))
        out.append(f.poly(rect_pts(u + w * 0.36, y0 + h / 2, w * 0.24, h * 0.94), SHUTTER, 0.07))
    if balcony:
        out.append(f.slab(u - w / 2 - 0.4, u + w / 2 + 0.4, y0 - 0.25, y0, 0.0, 0.7, GRANITE))
        out.append(f.slab(u - w / 2 - 0.3, u + w / 2 + 0.3, y0 + 0.9, y0 + 0.97, 0.56, 0.64, IRON))
        out.append(f.slab(u - w / 2 - 0.3, u + w / 2 + 0.3, y0, y0 + 0.97, 0.59, 0.61, (0.16, 0.16, 0.17)))
        out.append(f.slab(u - w / 2 - 0.35, u + w / 2 + 0.35, y0 + h + 0.25, y0 + h + 0.55, -0.02, 0.32, GRANITE))
    return out


def dress(f, L, E, floors, step=4.3, giant=False):
    """Granite plinth, cornice, pilaster strips between the bays (giant fluted pilasters on the garden front)
    and the windows of each floor."""
    out = [f.slab(-0.1, L + 0.1, FOUND, 0.8, -0.05, 0.2, GRANITE_D),
           f.slab(-0.3, L + 0.3, E - 0.8, E, -0.05, 0.55, GRANITE)]
    if E > 9.5 and not giant:
        out.append(f.slab(-0.15, L + 0.15, 4.75, 5.05, -0.05, 0.22, GRANITE))
    n = max(1, int(round((L - 1.0) / step)))
    s = L / n
    pw = 0.95 if giant else 0.6
    for k in range(n + 1):
        u = s * k
        u = min(max(u, pw / 2), L - pw / 2)
        out.append(f.slab(u - pw / 2, u + pw / 2, 0.8, E - 0.8, -0.05, 0.35 if giant else 0.14, GRANITE))
        if giant:
            out.append(f.slab(u - pw / 2 - 0.15, u + pw / 2 + 0.15, E - 1.9, E - 0.8, -0.05, 0.5, MARBLE))
    if s < 2.2:
        return out
    for k in range(n):
        u = s * (k + 0.5)
        for kind, y0, w, h, bal in floors:
            if y0 + h > E - 1.0:
                continue
            out += window(f, u, y0, w, h, bal, kind)
    return out


def exterior_edges(P, solid, courts=()):
    """The edges of the ring P whose outer side is open air (outside the solid outline, or in a courtyard)."""
    P = ccw(P)
    res = []
    for i in range(len(P)):
        a, b = np.array(P[i]), np.array(P[(i + 1) % len(P)])
        L = float(np.linalg.norm(b - a))
        if L < 3.0:
            continue
        t = (b - a) / L
        n = np.array([t[1], -t[0]])
        ok = True
        for frac in (0.25, 0.5, 0.75):
            m = a + t * L * frac + n * 0.9
            ins = any(inside(m[0], m[1], S) for S in solid) and not any(inside(m[0], m[1], C) for C in courts)
            if ins:
                ok = False
                break
        if ok:
            res.append((Face(a, t, n), L))
    return res


# ── The palace ───────────────────────────────────────────────────────────────
SIDE_BLOCKS = [(-32.0, -11.5, -13.5, 19.0), (21.5, 42.0, -13.5, 19.0)]


def palace():
    out = part_volumes(D["palace"]["parts"], RENDER, SLATE)
    # the ground-floor galleries round the inner courtyard (their roofs are OSM parts from 4 to 5 m)
    out.append(merge([walls(OUTLINE, FOUND, 4.0, tint(RENDER)), walls(COURT, FOUND, 4.0, tint(RENDER), hole=True),
                      cap(OUTLINE, 4.0, SLATE, holes=[COURT])]))
    # the two tall pavilions over the main staircases: cornice, corner strips and a window on each side
    for p in D["palace"]["parts"]:
        if p["t"].get("roof:shape") == "pyramidal" and float(p["t"].get("height", 0)) >= 24:
            Pp = ccw(p["p"])
            for i in range(len(Pp)):
                a, b = np.array(Pp[i]), np.array(Pp[(i + 1) % len(Pp)])
                L = float(np.linalg.norm(b - a)); t = (b - a) / L
                f = Face(a, t, np.array([t[1], -t[0]]))
                out += [f.slab(-0.2, L + 0.2, 17.4, 18.0, -0.05, 0.45, GRANITE),
                        f.slab(0, 0.7, 12.0, 17.4, -0.05, 0.15, GRANITE), f.slab(L - 0.7, L, 12.0, 17.4, -0.05, 0.15, GRANITE)]
                out += window(f, L / 2, 14.2, 1.3, 2.2, False)
    # the two roofed blocks without building:parts beside the central body
    for x0, x1, z0, z1 in SIDE_BLOCKS:
        P = clip_rect(OUTLINE, x0, x1, z0, z1)
        out.append(walls(P, FOUND, 13.0, tint(RENDER)))
        out.append(cap(P, 13.0, SLATE_L))
        bx0, bx1 = max(x0, min(p[0] for p in P)), min(x1, max(p[0] for p in P))
        out += roof_volume([(bx0 + 1, z0 + 1.5), (bx1 - 1, z0 + 1.5), (bx1 - 1, z1 - 1.5), (bx0 + 1, z1 - 1.5)],
                           12.9, 17.0, "pyramidal", 4.1, None, SLATE, tint(SLATE, 0.03))
    return out


def palace_dressing():
    solid = [OUTLINE, COL_OUT]
    out = []
    rings = [(p["p"], float(p["t"].get("height", 0)), float(p["t"].get("roof:height", 0) or 0))
             for p in D["palace"]["parts"] if float(p["t"].get("min_height", 0)) == 0]
    rings += [(clip_rect(OUTLINE, *b), 17.0, 4.0) for b in SIDE_BLOCKS]
    for P, h, rh in rings:
        E = h - rh if rh > 0 else (h - 4.0 if h > 14.5 else h)
        if E < 6:
            continue
        for f, L in exterior_edges(P, solid, [COURT_X]):
            mid = f.a + f.t * L / 2
            in_court = inside(mid[0] + f.n[0] * 0.9, mid[1] + f.n[1] * 0.9, COURT_X)
            behind_gallery = in_court and not inside(mid[0] + f.n[0] * 0.9, mid[1] + f.n[1] * 0.9, COURT)
            garden = f.n[1] > 0.9 and mid[1] > 15
            open_court = (abs(mid[1]) < 20 and (mid[0] > 38 or mid[0] < -25)) or (f.n[1] < -0.9 and -30 < mid[1] < 0)
            open_court = open_court or (f.n[1] > 0.9 and -20 < mid[1] < 12)
            if behind_gallery:
                fl = [("rect", 5.6, 1.5, 3.0, True), ("rect", 9.9, 1.3, 1.6, False)]
            elif in_court:
                fl = COURT_FLOORS
            elif E < 13.5:
                fl = FLOORS2 if E < 12 else FLOORS3
            else:
                fl = FLOORS3
            if open_court and not garden and not in_court and E <= 13.5:
                fl = [("arch", 1.2, 1.5, 3.0, False), ("rect", 5.6, 1.5, 2.9, True)]
            out += dress(f, L, E, fl, giant=garden)
    return out


def garden_front():
    """Juvarra's central body: eight detached giant columns, the entablature, the attic with the royal arms,
    statues and urns, and the balustrade along the whole garden façade."""
    out = []
    # the central body front (OSM: the part projecting to z ≈ 30.3 between x ≈ −3 and 12.6)
    zf, x0, x1 = 30.32, -3.03, 12.56
    xs = np.linspace(x0 + 0.7, x1 - 0.7, 8)
    for x in xs:
        out.append(cyl(0.75, 0.75, 0.9, GRANITE_D, 12).T(x, 0, zf + 1.0))
        out.append(cyl(0.55, 0.48, 10.6, tint(GRANITE, 0.01), 14).T(x, 0.9, zf + 1.0))
        out.append(cyl(0.5, 0.7, 1.1, MARBLE, 12).T(x, 11.5, zf + 1.0))
    out.append(B(x0 - 0.3, x1 + 0.3, 12.6, 14.0, zf - 0.2, zf + 1.9, GRANITE))
    out.append(B(x0 - 0.5, x1 + 0.5, 14.0, 14.4, zf - 0.2, zf + 2.1, GRANITE))
    # attic: ~14.4 to 19 m, with the royal arms in the middle and statues on its pedestals
    out.append(B(x0 + 1.0, x1 - 1.0, 14.4, 18.4, zf - 3.0, zf + 0.6, tint(RENDER, 0.01)))
    out.append(B(x0 + 0.7, x1 - 0.7, 18.4, 18.9, zf - 3.2, zf + 0.9, GRANITE))
    xm = (x0 + x1) / 2
    out.append(B(xm - 1.6, xm + 1.6, 14.8, 18.0, zf + 0.6, zf + 1.0, MARBLE))
    out.append(cyl(0.9, 0.0, 1.2, GILT, 8).T(xm, 17.9, zf + 0.8))
    for x in xs[[0, 2, 5, 7]]:
        out.append(B(x - 0.5, x + 0.5, 14.4, 18.4, zf + 0.6, zf + 1.4, GRANITE))
        out.append(statue(x, 18.9, zf + 0.2, 2.5))
    for k in range(5):
        out.append(urn(x0 + 1.2 + (x1 - x0 - 2.4) * k / 4, 18.9, zf - 2.9, 1.0))
    # balustrade with urns along the top of the garden façade (OSM parts at z ≈ 28.6–29.2)
    for xa, xb, z in ((-71.4, -3.03, 28.75), (12.56, 81.8, 28.9)):
        f = Face((xa, z), (1.0, 0.0), (0.0, 1.0))
        L = xb - xa
        out += [f.slab(0, L, 13.0, 13.25, -0.4, 0.05, GRANITE), f.slab(0, L, 13.25, 14.0, -0.3, -0.1, tint(GRANITE)),
                f.slab(0, L, 14.0, 14.2, -0.4, 0.05, GRANITE)]
        for k in range(int(L / 8.6) + 1):
            p = f.P(0.4 + k * (L - 0.8) / int(L / 8.6), 14.2, -0.2)
            out.append(urn(p[0], 14.2, p[2], 0.9))
    return out


def colegiata():
    out = part_volumes(D["colegiata"]["parts"], RENDER_C, SLATE)
    out.append(merge([walls(COL_OUT, FOUND, 9.9, tint(RENDER_C)), cap(COL_OUT, 9.9, SLATE)]))
    # granite corner pilasters, plinth and cornice on its exterior walls
    for f, L in exterior_edges(COL_OUT, [OUTLINE]):
        out += [f.slab(-0.05, L + 0.05, FOUND, 1.2, -0.05, 0.25, GRANITE_D),
                f.slab(-0.2, L + 0.2, 9.3, 9.9, -0.05, 0.45, GRANITE),
                f.slab(0, 0.8, 1.2, 9.3, -0.05, 0.2, GRANITE), f.slab(L - 0.8, L, 1.2, 9.3, -0.05, 0.2, GRANITE)]
        if L > 4:
            u = L / 2
            out += window(f, u, 1.5, 1.4, 2.6, False) + window(f, u, 5.4, 1.3, 2.6, False, "arch")
    # crosses and balls on the three spires (OSM tops: 44 m and 26 m)
    for p in D["colegiata"]["parts"]:
        t = p["t"]
        if t.get("roof:shape") == "pyramidal" and float(t.get("height", 0)) > 25:
            cx, cz = centroid(p["p"])
            h = float(t["height"])
            out.append(sphere(0.45, GILT, 8, 5).T(cx, h + 0.3, cz))
            out.append(B(cx - 0.08, cx + 0.08, h + 0.6, h + 2.4, cz - 0.08, cz + 0.08, IRON))
            out.append(B(cx - 0.6, cx + 0.6, h + 1.7, h + 1.85, cz - 0.08, cz + 0.08, IRON))
        if t.get("roof:shape") == "dome" and 15 <= float(t.get("min_height", 0)) <= 26.5:
            # bell openings of the towers and windows of the lantern
            pass
    # bell-storey openings of the two towers (OSM parts 10–15 m)
    for p in D["colegiata"]["parts"]:
        t = p["t"]
        if t.get("min_height") == "10" and t.get("height") == "15":
            Pt = ccw(p["p"])
            for i in range(len(Pt)):
                a, b = np.array(Pt[i]), np.array(Pt[(i + 1) % len(Pt)])
                L = float(np.linalg.norm(b - a))
                if L < 2.0:
                    continue
                tt = (b - a) / L
                f = Face(a, tt, np.array([tt[1], -tt[0]]))
                out.append(f.poly(arch_pts(L / 2, 10.8, 13.4 - min(L, 3) * 0.25, min(L, 3.0) * 0.25), GLASS, 0.05))
    return out


# ── Courtyards, terrace and railings ─────────────────────────────────────────
def grounds():
    out = []
    # inner courtyard
    out.append(cap(COURT, 0.03, PAVE))
    # Patio de la Herradura (west): between the wings, from the open end to the horseshoe bay
    herr = [(-71.5, -14.0), (-27.0, -14.0), (-27.0, 8.0), (-71.5, 8.0)]
    out.append(merge([cap(herr, 0.03, tint(PAVE, 0.01)), walls(herr, -0.8, 0.03, PAVE)]))
    # Patio de Coches (east): between the wings, open towards the north-east
    coch = [(41.0, -16.0), (82.0, -16.0), (82.0, 17.3), (41.0, 17.3)]
    out.append(merge([cap(coch, 0.03, tint(PAVE, 0.01)), walls(coch, -0.8, 0.03, PAVE)]))
    # the paved terrace in front of the garden façade, down to the edge of the parterre
    terr = [(-71.5, 28.6), (82.0, 28.6), (82.0, 43.0), (-71.5, 43.0)]
    out.append(merge([cap(terr, 0.05, PAVE_T), walls(terr, -1.0, 0.05, GRANITE_D)]))
    # railings across the open ends of the two courtyards, with granite gate piers
    for x, z0, z1 in ((-71.0, -13.5, 7.5), (81.6, -15.5, 16.8)):
        out.append(B(x - 0.3, x + 0.3, 0.0, 0.6, z0, z1, GRANITE_D))
        out.append(B(x - 0.05, x + 0.05, 0.6, 2.6, z0, z1, IRON))
        for z in np.linspace(z0, z1, 6):
            out.append(B(x - 0.5, x + 0.5, 0.0, 3.2, z - 0.5, z + 0.5, GRANITE))
            out.append(urn(x, 3.2, z, 0.8))
    return out


def dormers():
    """Dormer windows on the outer slopes of the mansard roofs (OSM skillion parts that fall towards open air)."""
    out = []
    solid = [OUTLINE, COL_OUT]
    for p in D["palace"]["parts"]:
        t = p["t"]
        if t.get("roof:shape") != "skillion" or float(t.get("min_height", 0)) > 0:
            continue
        h, rh = float(t["height"]), float(t.get("roof:height", 0) or 0)
        if rh < 2.5:
            continue
        E = h - rh
        d = compass_vec(float(t["roof:direction"]))
        for f, L in exterior_edges(p["p"], solid, [COURT]):
            if np.dot(f.n, d) < 0.9 or L < 8:
                continue
            n = int(L // 4.3)
            for k in range(n):
                u = (L - (n - 1) * 4.3) / 2 + k * 4.3
                w0 = -rh * 0.35
                y0 = E + rh * 0.3
                out.append(f.slab(u - 0.7, u + 0.7, y0 - 0.2, y0 + 1.6, w0 - 1.2, w0 + 0.1, tint(RENDER, 0.01)))
                out.append(f.poly(rect_pts(u, y0 + 0.65, 0.8, 1.1), GLASS, w0 + 0.12))
                cxz = f.P(u, 0, w0 - 0.55)
                out.append(roof_volume([(cxz[0] + dx, cxz[2] + dz) for dx, dz in
                                        ((-0.8, -0.8), (0.8, -0.8), (0.8, 0.8), (-0.8, 0.8))],
                                       y0 + 1.6, y0 + 2.3, "pyramidal", 0.7, None, SLATE, SLATE)[-1])
    return out


def main():
    groups = [("palace", merge(palace())), ("dressing", merge(palace_dressing())),
              ("garden_front", merge(garden_front())), ("dormers", merge(dormers())),
              ("colegiata", merge(colegiata())), ("grounds", merge(grounds()))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tris, size = write_glb(str(OUT), groups)
    allv = np.vstack([m.v for _, m in groups])
    print(f"{OUT}: {tris} triangles, {size / 1e6:.2f} MB")
    print("extent x %.1f..%.1f  y %.1f..%.1f  z %.1f..%.1f" % (allv[:, 0].min(), allv[:, 0].max(), allv[:, 1].min(),
                                                             allv[:, 1].max(), allv[:, 2].min(), allv[:, 2].max()))


if __name__ == "__main__":
    main()
