"""
Golden Gate Bridge (Q44440), San Francisco — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The bridge: chief engineer Joseph Strauss (died 1938); principal engineer Charles Alton Ellis (died 1949), who did
the structural calculations; Leon Moisseiff (died 1943), who championed the final suspension design; consulting
architect Irving Morrow (died 1952): the Art Deco towers, pylons, lamps, railings and the International Orange
colour. Built 1933–1937, opened 27 May 1937. Free to reproduce in the US (no copyright on architecture built
before December 1990), but marked "protected" in meta.json because Ellis (1949) and Morrow (1952) died less than
80 years ago (the project's rule).

Measurements (see meta.json for the sources):
- OpenStreetMap relation 451971 (Golden Gate Bridge, Q44440) and its building:parts. The two tower piers
  (ways 1329971884 and 1330832681, 42.1 × 20.2 m, concrete to 13 m) are 1280.6 m apart on a bearing of 354.70°
  — the main span of 4,200 ft / 1,280 m. The legs (ways 1329558939… 1330832689): base 9.6 × 15.6 m from 13 to
  21 m, then 7.8 × 14.0 m to 74 m, 7.8 × 11.8 m to 123 m, 7.8 × 10.0 m to 162 m, 5.6 × 10.0 m to 195 m and
  3.7 × 7.6 m to 225 m (across × along the bridge), their centres 27.5 m apart; the struts between the legs at
  24–26, 50–52, 111–121, 151–161, 185–193 and 215–223 m; the roadway at 74.65 m and the sidewalks at 75 m
  passing round the outside of the legs. The outline gives the ends of the bridge and their curves (the San
  Francisco end bends east towards the toll plaza, the Marin end west), the pylons S1/S2 at the Fort Point
  arch (z −976…−986, −1090…−1100) and N1/N2 with the north anchorage between them (z 980…1090), the south
  anchorage (z −1100…−1200). Fort Point Light (way 1358282761) marks the fort under the arch.
- Golden Gate Bridge Highway & Transportation District, «Design & construction stats»: total length 8,981 ft
  (2,737 m) abutment to abutment; main span 4,200 ft (1,280 m); side spans 1,125 ft (343 m); towers 746 ft
  (227 m) above the water and 500 ft (152 m) above the roadway; legs 33 × 54 ft (10 × 16 m) at the base;
  main cables 36 3/8 in (0.92 m) across, 27,572 wires; 250 pairs of suspender ropes 50 ft (15.24 m) apart;
  deck 90 ft (27 m) wide, roadway 62 ft (19 m) between curbs, sidewalks 10 ft (3 m); clearance 220 ft (67 m)
  above mean higher high water.
- Wikipedia (en) «Golden Gate Bridge»: International Orange chosen by Irving Morrow; the steel arch over Fort
  Point; the bottom lateral bracing added 1953–54.
- What is modelled, from photographs (Commons, «Aerial view of Golden Gate Bridge north tower from northwest dllu», «Golden Gate
  Bridge as seen from Battery East», «… from Marshall's Beach»): the towers' legs with corners stepped back twice, collars at each
  setback and plate joints, the four pleated struts with stepped corbels, the two X braces below the road; main cables with hand
  ropes, bands and 250 pairs of suspenders; the stiffening truss end to end, its floor beams and bracing; railings, lamps, lanes,
  movable barrier, traffic and walkers; the lattice of the Fort Point arch; Morrow's concrete pylons; the low south anchorage
  housing with the braced steel towers of the viaduct standing on it. Not modelled: Fort Point itself, the toll plaza.
- Estimated (±): the sag of the main cables, 144.8 m (475 ft as usually quoted; the cable low point 6 m above
  the roadway, ±3 m); the stiffening truss 7.6 m (25 ft) deep with 7.62 m panels (±10 %); the side-span sag
  from the same horizontal pull (≈ 10 m); the pylons 15 m above the roadway, the Fort Point arch (springings
  6 m, crown of the lower chord 58 m) and the anchorage housings (±20 %); the south tower's concrete fender
  (≈ 92 × 48 m outside, 4.5 m above the water, ±30 %); the grade of the approaches (roadway 68.5 m at the San
  Francisco abutment and 72 m at the Marin one, ±4 m); the ground under the approach viaducts from SRTM 30 m
  (OpenTopoData), the bents taken 8 m below it.

Axes (docs/MODEL_SPEC.md): +Y up; +Z points along the bridge towards Marin (heading 354.7°, the bearing from
the south tower to the north tower), +X points 264.7° (west, the Pacific side). A bridge has no main façade:
the axis was chosen so that the model runs along +Z. Origin at the middle of the main span, on the water:
y = 0 is sea level (the water is the ground here). meta.json gives "ground": "keep", so the terrain at the
two ends (the Presidio bluffs and the Marin headlands, 15–70 m) stays as it is and the piers, pylons,
anchorages and bents go down into it.

    python model_sources/Q44440_golden_gate_bridge.py   -> models/Q44440/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402

import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
from meshkit import Mesh, tube  # noqa: E402

QID = "Q44440"
ORANGE = np.array((0.76, 0.27, 0.17))          # International Orange in daylight
ORANGE_D = np.array((0.58, 0.19, 0.12))        # the same in the recesses
WALK = (0.62, 0.60, 0.56)
LINE = (0.86, 0.86, 0.82)
BARRIER = (0.72, 0.71, 0.68)
RED = (0.85, 0.10, 0.08)
LAMP = (0.95, 0.85, 0.55)
ZT = 640.3                  # towers at z = ±ZT (main span 1280.6 m)
XL = 13.75                  # leg centres and cable planes at x = ±XL (27.5 m)
Y_SADDLE = 225.5            # centre of the main cable over the saddles
SAG = 144.8                 # main span sag (475 ft, estimated)
Y_LOW = Y_SADDLE - SAG      # 80.7: cable low point at mid-span
Z_S1, Z_S2, Z_N1, Z_N2 = -981.0, -1095.0, 985.0, 1085.0     # pylons (OSM)
Y_CBENT = 84.0              # cable where it enters pylons S1 / N1
PANEL = 7.62                # 25 ft truss panels; suspenders every 2 panels (50 ft)
TRUSS = 7.7                 # truss depth below the roadway (67 m clearance at mid-span)
FOUND = 8.0                 # bents and piers go this far below the ground estimate
CTRL = [(-58, -1305), (-38, -1270), (-19, -1230), (-5, -1175), (0, -1130), (0, -1000), (0, 0), (0, 1000),
        (0, 1180), (3, 1240), (13, 1290), (27, 1335), (50, 1380), (66, 1404)]
ROAD = [(-1305, 68.5), (-1100, 74.65), (1090, 74.65), (1404, 72.0)]
GROUND = [(-1500, 54), (-1400, 47), (-1300, 40), (-1250, 36), (-1200, 24), (-1150, 15), (-1100, 14), (-1050, 6),
          (-1000, 2), (-950, 4), (-900, 17), (-850, 5), (-800, 0), (800, 0), (850, 24), (900, 62), (950, 60),
          (1000, 60), (1050, 60), (1100, 49), (1150, 32), (1200, 22), (1250, 23), (1300, 28), (1350, 40),
          (1400, 56), (1450, 69)]
def road_y(z):
    return np.interp(z, [p[0] for p in ROAD], [p[1] for p in ROAD])


def ground_y(z):
    return float(np.interp(z, [p[0] for p in GROUND], [p[1] for p in GROUND]))


def _path():
    P = np.array(CTRL, float)
    pts = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
        L = np.linalg.norm(p2 - p1)
        n = max(2, int(L / 0.5))
        m1 = (p2 - p0) / 2 * (L / max(np.linalg.norm(p2 - p0) / 2, 1e-9)) if i > 0 else p2 - p1
        m2 = (p3 - p1) / 2 * (L / max(np.linalg.norm(p3 - p1) / 2, 1e-9)) if i < len(P) - 2 else p2 - p1
        for t in np.linspace(0, 1, n, endpoint=False):
            h00, h10, h01, h11 = 2*t**3 - 3*t**2 + 1, t**3 - 2*t**2 + t, -2*t**3 + 3*t**2, t**3 - t**2
            pts.append(h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2)
    pts.append(P[-1])
    pts = np.array(pts)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, s


PTS, SS = _path()
S_END = SS[-1]
def s_of_z(z):
    return float(np.interp(z, PTS[:, 1], SS))


def frame(s):
    """(x, z) of the centre line at s, and the unit normal pointing to +x (left of the direction of travel north)."""
    s = np.asarray(s, float)
    x, z = np.interp(s, SS, PTS[:, 0]), np.interp(s, SS, PTS[:, 1])
    ds = 1.0
    x1, z1 = np.interp(s + ds, SS, PTS[:, 0]), np.interp(s + ds, SS, PTS[:, 1])
    x0, z0 = np.interp(s - ds, SS, PTS[:, 0]), np.interp(s - ds, SS, PTS[:, 1])
    tx, tz = x1 - x0, z1 - z0
    ln = np.hypot(tx, tz)
    return x, z, tz / ln, -tx / ln


def W(u, dy, s):
    """Local (u across, dy above the roadway, s along) -> world points (N,3)."""
    u, dy, s = np.broadcast_arrays(np.asarray(u, float), np.asarray(dy, float), np.asarray(s, float))
    x, z, nx, nz = frame(s)
    return np.stack([x + u * nx, road_y(z) + dy, z + u * nz], -1)


def WA(u, y, s):
    """Like W, with an absolute height y."""
    u, y, s = np.broadcast_arrays(np.asarray(u, float), np.asarray(y, float), np.asarray(s, float))
    x, z, nx, nz = frame(s)
    return np.stack([x + u * nx, y, z + u * nz], -1)


def bars(P0, P1, w, h, c, caps=False, up=(0.0, 1.0, 0.0)):
    """Many square bars at once, from P0[i] to P1[i], w wide (horizontal) and h high, faces wound outwards."""
    P0, P1 = np.asarray(P0, float).reshape(-1, 3), np.asarray(P1, float).reshape(-1, 3)
    n = len(P0)
    if n == 0:
        return Mesh()
    w = np.broadcast_to(np.asarray(w, float), (n,)); h = np.broadcast_to(np.asarray(h, float), (n,))
    d = P1 - P0
    dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    upv = np.broadcast_to(np.asarray(up, float), (n, 3))
    a = np.cross(dn, upv)
    bad = np.linalg.norm(a, axis=1) < 0.2
    a[bad] = np.cross(dn[bad], np.array([0.0, 0.0, 1.0]))
    bad2 = np.linalg.norm(a, axis=1) < 0.2
    a[bad2] = np.cross(dn[bad2], np.array([1.0, 0.0, 0.0]))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(a, dn)
    corners = []
    for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        off = a * (sa * w / 2)[:, None] + b * (sb * h / 2)[:, None]
        corners.append(off)
    V = np.zeros((n, 8, 3))
    for k in range(4):
        V[:, k] = P0 + corners[k]; V[:, 4 + k] = P1 + corners[k]
    F = []
    for k in range(4):
        j = (k + 1) % 4
        F += [(k, j, 4 + j), (k, 4 + j, 4 + k)]
    if caps:
        F += [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    F = np.array(F)
    faces = (F[None, :, :] + (np.arange(n) * 8)[:, None, None]).reshape(-1, 3)
    verts = V.reshape(-1, 3)
    m = Mesh(verts, faces, c)
    centre = np.repeat((P0 + P1) / 2, len(F), axis=0)
    return orient_out(m, centre)


def orient_out(m, centre):
    """Flip every triangle whose normal points towards centre[i] (a point inside the solid)."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    fn = np.cross(b - a, c - a)
    flip = np.einsum("ij,ij->i", fn, (a + b + c) / 3 - centre) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def facing(m, hint):
    """Flip triangles so that their normals have a positive dot with hint (a vector or (M,3))."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    fn = np.cross(b - a, c - a)
    hint = np.broadcast_to(np.asarray(hint, float), fn.shape)
    flip = np.einsum("ij,ij->i", fn, hint) < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m


def strip(A, B, c, hint):
    """Quads between two polylines A[i], B[i] (N,3), facing hint."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    n = len(A)
    V = np.vstack([A, B])
    F = []
    for i in range(n - 1):
        F += [(i, i + 1, n + i + 1), (i, n + i + 1, n + i)]
    return facing(Mesh(V, F, c), hint)


LEG = [(13.0, 21.0, 4.8, 7.8), (21.0, 74.0, 3.9, 7.0), (74.0, 123.0, 3.9, 5.9), (123.0, 162.0, 3.9, 5.0),
       (162.0, 195.0, 2.8, 5.0), (195.0, 225.0, 1.85, 3.8)]
STRUTS_UP = [(111.0, 121.0), (151.0, 161.0), (185.0, 193.0), (215.0, 223.0)]
def leg_size(y):
    for y0, y1, hx, hz in LEG:
        if y0 <= y < y1:
            return hx, hz
    return LEG[-1][2], LEG[-1][3]


def cable_y(z):
    """Height of the cable centre at z (main span, side spans, over the Fort Point arch, into the anchorages)."""
    z = np.asarray(z, float)
    y = np.empty_like(z)
    a = np.abs(z)
    main = a <= ZT
    y[main] = Y_LOW + SAG * (z[main] / ZT) ** 2
    ssag = SAG * (343.0 / (2 * ZT)) ** 2                # same horizontal pull: sag ∝ span²  (≈ 10.4 m)
    for sgn, zb in ((-1, Z_S1 + 5.0), (1, Z_N1 - 5.0)):
        m = (np.sign(z) == sgn) & (a > ZT)
        t = (a[m] - ZT) / (abs(zb) - ZT)
        y[m] = Y_SADDLE + (Y_CBENT - Y_SADDLE) * t - 4 * ssag * t * (1 - t)
    return y


def in_any(z, ranges):
    return any(a <= z <= b for a, b in ranges)


TOWER_GAPS = [(-ZT - 10.2, -ZT + 10.2), (ZT - 10.2, ZT + 10.2)]
ARCH = (Z_S1 - 5.0, Z_S2 + 5.0)
def _runs(st, gaps):
    """Split the stations st into runs that avoid the z ranges in gaps."""
    z = frame(st)[1]
    ok = np.array([not in_any(v, gaps) for v in z])
    runs, cur = [], []
    for s, k in zip(st, ok):
        if k:
            cur.append(s)
        elif cur:
            runs.append(np.array(cur)); cur = []
    if cur:
        runs.append(np.array(cur))
    return [r for r in runs if len(r) > 1]


def footprint():
    """A thin strip along the deck, widened at the piers, the pylons and the anchorages, and pinched to a 2 m neck
    over Fort Point so the fort under the arch is not cleared."""
    st = np.arange(0.0, S_END, 5.0)
    st = np.append(st, S_END)
    left, right = [], []
    for s in st:
        z = float(frame(s)[1])
        w = 15.0
        if abs(abs(z) - ZT) < 12.0:
            w = 22.5
        if abs(z + ZT) < 25.0:
            w = 47.0                              # south pier fender
        if in_any(z, [(Z_S1 - 6, Z_S1 + 6), (Z_S2 - 6, Z_S2 + 6), (Z_N1 - 6, Z_N2 + 6), (-1201.0, -1094.0)]):
            w = 22.5
        if ARCH[1] + 1.0 < z < ARCH[0] - 1.0:
            w = 1.0
        left.append(W(w, 0, s)[()]); right.append(W(-w, 0, s)[()])
    ring = [(round(float(p[0]), 1), round(float(p[2]), 1)) for p in left] + \
           [(round(float(p[0]), 1), round(float(p[2]), 1)) for p in right[::-1]]
    out = []
    for p in ring:                                   # drop repeated points
        if not out or out[-1] != list(p):
            out.append(list(p))
    changed = True                                   # drop points within 0.2 m of the line through their neighbours
    while changed:
        changed = False
        k = 1
        while k < len(out) - 1:
            (x0, z0), (x1, z1), (x2, z2) = out[k - 1], out[k], out[k + 1]
            L = math.hypot(x2 - x0, z2 - z0)
            if L > 0 and abs((x2 - x0) * (z1 - z0) - (z2 - z0) * (x1 - x0)) / L < 0.2:
                out.pop(k); changed = True
            else:
                k += 1
    return out




STEEL, CONCR, ROADM = "steel", "concrete", "asphalt"
CONC, CONC_D = np.array((0.70, 0.655, 0.56)), np.array((0.57, 0.525, 0.44))
R = np.random.default_rng(1937)


def put(mat, m):
    A.mesh(mat, m)


def stepped(hx, hz, k):
    """A cell-built leg: a rectangle 2hx × 2hz whose corners step back twice."""
    q = [(hx, 0.34 * hz), (hx - k, 0.34 * hz), (hx - k, 0.68 * hz), (hx - 2 * k, 0.68 * hz), (hx - 2 * k, hz - 0.3), (hx - 2.6 * k, hz - 0.3), (hx - 2.6 * k, hz)]
    top = [(x, z) for x, z in q]
    return top + [(-x, z) for x, z in top[::-1]] + [(-x, -z) for x, z in top] + [(x, -z) for x, z in top[::-1]]


def tower(zc, fender=False):
    """A tower 227 m high: legs that step in at five levels, four fluted portal struts with stepped corbels above the road, two great
    X braces below it, on its concrete pier."""
    with at(0, 0, zc):
        A.mould(CONCR, [(-21, -10.1), (21, -10.1), (21, 10.1), (-21, 10.1)], [(1.2, -6.0), (1.2, 2.6), (0.4, 3.2), (0.0, 12.2), (0.35, 12.5), (0.35, 13.0)], CONC, top=CONC)
        for s, w, d in ((0, 21, 10.1), (180, 21, 10.1), (90, 10.1, 21), (270, 10.1, 21)):
            with at(s):
                for i in range(int(w / 2.4)):
                    u = -w + 2 * w * (i + 0.5) / int(w / 2.4)
                    bx(CONCR, u - 0.5, u + 0.5, 3.0, 12.2, d, d + 0.45, CONC * 1.05, "xXZY")
        if fender:
            E = lambda a, b: [(a * math.copysign(abs(math.cos(t)) ** 0.8, math.cos(t)), b * math.copysign(abs(math.sin(t)) ** 0.8, math.sin(t))) for t in np.linspace(0, 2 * math.pi, 44, endpoint=False)]   # noqa: E731
            o, i = E(46, 24), E(42.5, 20.5)
            A.mould(CONCR, o, [(0.5, -6.0), (0.5, 1.2), (0.0, 1.4), (0.0, 4.5)], CONC_D); A.deck(CONCR, o, 4.5, CONC, holes=[i])
            for a, b in zip(i, i[1:] + i[:1]):
                m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                A.add(CONCR, [(a[0], -6, a[1]), (b[0], -6, b[1]), (b[0], 4.5, b[1]), (a[0], 4.5, a[1])], CONC_D * 0.9, (-m[0], 0, -m[1]))
        for sx in (-1, 1):
            with at(0, sx * XL, 0):
                for i, (y0, y1, hx, hz) in enumerate(LEG):
                    k = 0.16 * hx if i else 0.1 * hx
                    P = stepped(hx, hz, k)
                    n = LEG[i + 1] if i + 1 < len(LEG) else None
                    A.mould(STEEL, P, [(0.0, y0), (0.0, y1 - 0.9), (0.16, y1 - 0.8), (0.16, y1 - 0.25), (0.0, y1)], [ORANGE * 1.0, ORANGE, ORANGE * 1.05, ORANGE * 1.1], top=ORANGE * 0.92)
                    for s in (0, 180):                        # the plates' dark joints on the broad faces
                        with at(90 + s):
                            for u in (-0.17, 0.17):
                                A.rect(STEEL, u * hz - 0.09, u * hz + 0.09, y0 + 1, y1 - 1.5, ORANGE_D, hx + 0.03)
                            for y in np.arange(y0 + 9, y1 - 5, 9.0):
                                A.rect(STEEL, -0.34 * hz, 0.34 * hz, y, y + 0.14, ORANGE_D, hx + 0.03)
                hx, hz = LEG[-1][2], LEG[-1][3]
                A.mould(STEEL, [(-hx - 0.5, -hz - 0.5), (hx + 0.5, -hz - 0.5), (hx + 0.5, hz + 0.5), (-hx - 0.5, hz + 0.5)], [(-0.4, 222.6), (0.0, 223.2), (0.0, 225.0)], ORANGE * 1.05, top=ORANGE * 0.9)
                for a, b in ((-hx, hx),):                     # the saddle housing, rounded along the cable
                    arc = [(u * (hz + 0.2), 225.0 + 2.3 * math.cos(u * math.pi / 2) ** 0.7) for u in np.linspace(-1, 1, 9)]
                    with at(90):
                        A.slab(STEEL, arc, a + 0.35, b - 0.35, ORANGE)
                A.limb(STEEL, (0, 227, 0), (0, 230.2, 0), 0.16, 0.08, ORANGE, 5); A.ball("gilt", 0, 230.4, 0, 0.42, RED, 6)
                for s in (0, 90, 180, 270):
                    with at(s):
                        w, d = (hx + 0.4, hz + 0.4) if s % 180 == 0 else (hz + 0.4, hx + 0.4)
                        bx(STEEL, -w, w, 226.0, 226.12, d - 0.06, d, ORANGE, "zZY")
        for j, (y0, y1) in enumerate(STRUTS_UP):
            hx, hz = leg_size(y0)
            xi, d = XL - hx + 1.2, hz * 0.62
            bx(STEEL, -xi, xi, y0, y1, -d, d, ORANGE, "zZYy")
            for s in (0, 180):
                with at(s):
                    for a, b, e in ((y1 - 0.9, y1, 0.3), (y0, y0 + 0.9, 0.3), (y0 + 0.9, y0 + 1.5, 0.15)):
                        bx(STEEL, -xi, xi, a, b, d, d + e, ORANGE * 1.06, "ZyY")
                    n = 11                                    # the pleated panel of each strut
                    for i in range(n):
                        u0, u1 = -xi * 0.92 + 1.84 * xi * i / n, -xi * 0.92 + 1.84 * xi * (i + 1) / n
                        um = (u0 + u1) / 2
                        for p, q, c in ((u0, um, 1.08), (um, u1, 0.88)):
                            wa, wb = (d, d + 0.5) if p == u0 else (d + 0.5, d)
                            A.add(STEEL, [(p, y0 + 1.5, wa), (q, y0 + 1.5, wb), (q, y1 - 0.9, wb), (p, y1 - 0.9, wa)], ORANGE * c, (0, 0, 1))
            for sx in (-1, 1):                                # the stepped corbels that round the corners of the openings
                e = XL - hx
                steps_ = [(3.4, 1.0), (2.3, 2.2), (1.4, 3.6), (0.7, 5.4)]
                lo = y0
                for w, h in steps_:
                    a, b = sorted((sx * e + sx * 0.8, sx * (e - w)))
                    bx(STEEL, a, b, y0 - h, lo, -d, d, ORANGE, "xXzZy"); lo = y0 - h
                if j < 3:
                    hx2, _ = leg_size(y1 + 1)
                    a, b = sorted((sx * (XL - hx2) + sx * 0.8, sx * (XL - hx2 - 1.1)))
                    bx(STEEL, a, b, y1, y1 + 1.6, -d, d, ORANGE, "xXzZY")
        hx, hz = leg_size(30.0)
        xi = XL - hx + 0.4
        for y0, y1 in ((21.5, 25.0), (46.8, 50.0), (63.5, 73.4)):
            bx(STEEL, -xi, xi, y0, y1, -hz * 0.66, hz * 0.66, ORANGE, "zZYy")
        for y0, y1 in ((25.0, 46.8), (50.0, 63.5)):
            for zf in (-hz * 0.5, hz * 0.5):
                put(STEEL, bars([(-xi, y0, zf), (xi, y0, zf)], [(xi, y1, zf), (-xi, y1, zf)], 1.5, 1.9, ORANGE, up=(0, 0, 1)))
                bx(STEEL, -2.1, 2.1, (y0 + y1) / 2 - 2.0, (y0 + y1) / 2 + 2.0, zf - 1.05, zf + 1.05, ORANGE * 1.05, "xXzZyY")
        for sx in (-1, 1):                                    # the walk goes round the outside of the legs on brackets
            x0, x1 = sorted((sx * (XL - 0.4), sx * 21.4))
            P = [(x0, -10.0), (x1, -10.0), (x1, 10.0), (x0, 10.0)] if sx < 0 else [(x0, -10), (x1, -10), (x1, 10), (x0, 10)]
            P = [(sx * 13.9, -13.0), (sx * 21.4, -8.6), (sx * 21.4, 8.6), (sx * 13.9, 13.0)]
            A.deck("asphalt", P, 75.0, WALK); A.mould(STEEL, P, [(-0.8, 72.2), (0.0, 74.1), (0.0, 75.0)], ORANGE)
            for a, b in zip(P, P[1:]):
                put(STEEL, bars([(a[0], 76.3, a[1]), (a[0], 75.6, a[1])], [(b[0], 76.3, b[1]), (b[0], 75.6, b[1])], [0.2, 0.1], [0.14, 0.5], ORANGE))


def cables():
    """The main cables with their hand ropes: over the towers, past pylon S1 and down through the arch to the anchorage."""
    zs = np.concatenate([np.linspace(Z_S1 + 5.0, -ZT, 40), np.linspace(-ZT, ZT, 141)[1:], np.linspace(ZT, Z_N1 - 5.0, 40)[1:]])
    for sx in (-1, 1):
        P = np.stack([np.full(len(zs), sx * XL), cable_y(zs), zs], 1)
        put(STEEL, tube(P, 0.46, ORANGE, seg=8))
        for Q in ([(sx * XL, Y_CBENT, Z_S1 + 5.2), (sx * XL, Y_CBENT - 1.5, Z_S1), (sx * XL, 24.0, Z_S2 + 2.0)], [(sx * XL, Y_CBENT, Z_N1 - 5.2), (sx * XL, Y_CBENT - 1.5, Z_N1), (sx * XL, 62.0, Z_N1 + 42.0)]):
            put(STEEL, tube(Q, 0.46, ORANGE, seg=8))
        for o in (-0.5, 0.5):
            H = P[::2] + (o, 1.35, 0)
            put(STEEL, bars(H[:-1], H[1:], 0.07, 0.07, ORANGE_D))
    k = np.arange(-70, 71)
    z = k * 15.24
    z = z[((np.abs(z) < ZT - 9.0) | ((np.abs(z) > ZT + 9.0) & (z > Z_S1 + 8.0) & (z < Z_N1 - 8.0)))]
    yc = cable_y(z)
    P0, P1, Q0, Q1 = [], [], [], []
    for zz, y in zip(z, yc):
        for sx in (-1, 1):
            for dz in (-0.3, 0.3):
                P0.append((sx * XL, y, zz + dz)); P1.append((sx * XL, float(road_y(zz)) + 0.2, zz + dz))
            t = float(cable_y(np.array([zz + 0.7]))[0]) - y
            Q0.append((sx * XL, y - t, zz - 0.7)); Q1.append((sx * XL, y + t, zz + 0.7))
    put(STEEL, bars(P0, P1, 0.17, 0.17, ORANGE)); put(STEEL, bars(Q0, Q1, 1.12, 1.12, ORANGE * 1.08, caps=True))


def deck():
    """Roadway, walks, railings, curved lamps, traffic; the stiffening truss with its floor beams and lateral bracing, end to end."""
    st = np.append(np.arange(0.0, S_END, 8.0), S_END)
    put(ROADM, strip(W(-9.5, 0, st), W(9.5, 0, st), np.array((0.34, 0.335, 0.33)), (0, 1, 0)))
    for u in (-9.3, 9.3):
        put(ROADM, strip(W(u - 0.08, 0.12, st), W(u + 0.08, 0.12, st), LINE, (0, 1, 0)))
    dash = np.arange(6.0, S_END - 8, 11.0)
    for u in (-6.33, -3.17, 3.17, 6.33):
        a, b, c, d = W(u - 0.08, 0.12, dash), W(u + 0.08, 0.12, dash), W(u + 0.08, 0.12, dash + 3.6), W(u - 0.08, 0.12, dash + 3.6)
        n = len(dash); i = np.arange(n)
        put(ROADM, facing(Mesh(np.vstack([a, b, c, d]), np.vstack([np.stack([i, i + n, i + 2 * n], 1), np.stack([i, i + 2 * n, i + 3 * n], 1)]), LINE), (0, 1, 0)))
    for u in (-0.3, 0.3):                                     # the movable median barrier
        put(ROADM, strip(W(u, 0, st), W(u * 0.6, 0.85, st), BARRIER, (np.sign(u), 0, 0)))
    put(ROADM, strip(W(-0.18, 0.85, st), W(0.18, 0.85, st), (0.80, 0.68, 0.25), (0, 1, 0)))
    for sx in (-1, 1):
        put(ROADM, strip(W(sx * 9.5, 0.35, st), W(sx * 13.9, 0.35, st), WALK, (0, 1, 0))); put(STEEL, strip(W(sx * 9.5, 0, st), W(sx * 9.5, 0.35, st), ORANGE, (-sx, 0, 0)))
        put(STEEL, strip(W(sx * 14.0, -0.75, st), W(sx * 14.0, 0.35, st), ORANGE, (sx, 0, 0)))
        for seg in _runs(st, TOWER_GAPS):
            for u in (13.9, 9.75):                            # railings on the outer edge and beside the traffic
                o = W(sx * u, 0, seg)
                hi, lo = (1.72, 0.55) if u > 10 else (1.25, 0.65)
                put(STEEL, bars(o[:-1] + (0, hi, 0), o[1:] + (0, hi, 0), 0.24, 0.13, ORANGE)); put(STEEL, bars(o[:-1] + (0, lo, 0), o[1:] + (0, lo, 0), 0.1, 0.12, ORANGE))
                ps = np.arange(seg[0], seg[-1], 2.0 if u > 10 else 4.0)
                a = W(sx * u, 0.35, ps)
                put(STEEL, bars(a, a + (0, hi - 0.35, 0), 0.5 if u > 10 else 0.12, 0.05, ORANGE * 0.95, up=(1, 0, 0)))
    put(STEEL, strip(W(-13.9, -0.75, st), W(13.9, -0.75, st), ORANGE_D, (0, -1, 0)))
    s0 = s_of_z(0.0)
    sl = s0 + np.arange(-45, 46) * 30.48
    sl = np.array([s for s in sl if 10 < s < S_END - 10 and not in_any(float(frame(s)[1]), TOWER_GAPS)])
    for sx in (-1, 1):                                        # the lamps, with their bent necks
        L = [W(sx * 10.1, 0.35, sl), W(sx * 10.1, 7.4, sl), W(sx * 9.7, 8.6, sl), W(sx * 8.3, 8.9, sl)]
        for a, b, t in zip(L, L[1:], (0.3, 0.24, 0.2)):
            put(STEEL, bars(a, b, t, t, ORANGE))
        put("gilt", bars(W(sx * 8.5, 8.75, sl), W(sx * 7.5, 8.8, sl), 0.5, 0.3, LAMP, caps=True))
    sn = s0 + np.arange(-400, 401) * PANEL
    sn = sn[(sn >= 1.0) & (sn <= S_END - 1.0)]
    zn = frame(sn)[1]
    keep = np.array([not in_any(z, TOWER_GAPS) for z in zn])
    ia = np.array([i for i in range(len(sn) - 1) if keep[i] and keep[i + 1]])
    sa, sb, ev = sn[ia], sn[ia + 1], ia % 2 == 0
    def add(a, b, w, h, c=ORANGE):
        put(STEEL, bars(a, b, w, h, c))
    for sx in (-1, 1):
        u, lo, hi = sx * XL, -TRUSS + 0.45, -0.75
        for y in (hi, lo):
            add(W(u, y, sa), W(u, y, sb), 0.8, 0.95)
        add(W(u, lo, sa), W(u, hi, sa), 0.4, 0.42)
        add(np.where(ev[:, None], W(u, lo, sa), W(u, hi, sa)), np.where(ev[:, None], W(u, hi, sb), W(u, lo, sb)), 0.55, 0.5)
    add(W(-XL, -1.6, sa), W(XL, -1.6, sa), 0.5, 1.5); add(W(-XL, -TRUSS + 0.45, sa[ev]), W(XL, -TRUSS + 0.45, sa[ev]), 0.45, 0.5)
    add(W(-XL, -TRUSS + 0.45, sa[ev]), W(XL, -TRUSS + 0.45, sb[ev]), 0.35, 0.35); add(W(XL, -TRUSS + 0.45, sa[ev]), W(-XL, -TRUSS + 0.45, sb[ev]), 0.35, 0.35)


PAINTS = [(0.80, 0.80, 0.79), (0.13, 0.14, 0.15), (0.52, 0.54, 0.56), (0.16, 0.24, 0.42), (0.50, 0.10, 0.09), (0.70, 0.71, 0.72), (0.24, 0.25, 0.27)]


def traffic():
    """Cars, vans and a bus in the six lanes; walkers and cyclists on the east walk."""
    for u, way in ((-7.9, 1), (-4.75, 1), (-1.75, 1), (1.75, -1), (4.75, -1), (7.9, -1)):
        s = float(R.uniform(5, 40))
        while s < S_END - 8:
            x, z, nx, nz = (float(v) for v in frame(s))
            c = np.array(PAINTS[int(R.integers(len(PAINTS)))])
            big = R.random() < 0.06
            L, H, w = (5.8, 3.1, 1.2) if big else (2.25, 0.85, 0.9)
            with at(math.degrees(math.atan2(-nz, nx)) + (0 if way > 0 else 180), *(W(u, 0, s)[[0, 2]]), float(W(u, 0, s)[1])):
                bx("tela", -w, w, 0.3, H, -L, L, c, "xXzZY")
                if big:
                    for q in (0, 180):
                        with at(q):
                            A.rect("tela", -w * 0.85, w * 0.85, 1.5, 2.6, (0.08, 0.10, 0.12), L + 0.02)
                    for q in (90, 270):
                        with at(q):
                            A.rect("tela", -L * 0.9, L * 0.9, 1.5, 2.5, (0.08, 0.10, 0.12), w + 0.02)
                else:
                    a, b = [(-w * 0.95, -1.35), (w * 0.95, -1.35), (w * 0.95, 0.95), (-w * 0.95, 0.95)], [(-w * 0.75, -0.85), (w * 0.75, -0.85), (w * 0.75, 0.25), (-w * 0.75, 0.25)]
                    for i in range(4):
                        p, q, p1, q1 = a[i], a[(i + 1) % 4], b[i], b[(i + 1) % 4]
                        A.add("tela", [(p[0], H, p[1]), (q[0], H, q[1]), (q1[0], 1.45, q1[1]), (p1[0], 1.45, p1[1])], (0.07, 0.09, 0.11), (p[0] + q[0], 0.5, p[1] + q[1]))
                    A.add("tela", [(x_, 1.45, z_) for x_, z_ in b], c, (0, 1, 0))
            s += float(R.uniform(16, 75))
    for _ in range(90):
        s, sx = float(R.uniform(20, S_END - 20)), -1 if R.random() < 0.85 else 1
        if in_any(float(frame(s)[1]), TOWER_GAPS):
            continue
        p = W(sx * R.uniform(10.8, 13.2), 0.35, s)
        O.visitor(float(p[0]), float(p[1]), float(p[2]), R)


def arch():
    """The steel arch over Fort Point: two lattice ribs, and between them and the deck a tall lattice of columns, girts and diagonals."""
    za, zb = Z_S1 - 5.5, Z_S2 + 5.5
    zm, half, n = (za + zb) / 2, (za - zb) / 2, 14
    zs = np.linspace(za, zb, n + 1)
    t = (zs - zm) / half
    lo, hi = 6.0 + 44.0 * (1 - t ** 2), 13.5 + 43.0 * (1 - t ** 2)
    top = np.array([float(road_y(z)) - TRUSS for z in zs])
    def add(a, b, w):
        put(STEEL, bars(a, b, w, w, ORANGE))
    for sx in (-1, 1):
        u = np.full(n + 1, sx * 12.5)
        L, H, T = np.stack([u, lo, zs], 1), np.stack([u, hi, zs], 1), np.stack([u, top, zs], 1)
        add(L[:-1], L[1:], 1.3); add(H[:-1], H[1:], 1.3); add(L, H, 0.6)
        e = np.arange(n) % 2 == 0
        add(np.where(e[:, None], L[:-1], H[:-1]), np.where(e[:, None], H[1:], L[1:]), 0.6)
        add(H, T, 0.75)
        for y in (57.5, 47.0, 36.5, 26.0):                    # the girts, stopping at the rib
            ok = [i for i in range(n) if min(hi[i], hi[i + 1]) < y - 1.5]
            if ok:
                i = np.array(ok)
                a, b = np.stack([u[i], np.maximum(hi[i], y), zs[i]], 1), np.stack([u[i], np.maximum(hi[i + 1], y), zs[i + 1]], 1)
                add(a, b, 0.5)
                up = y + 10.0 if y < 57 else 66.4
                add(a, b * (1, 0, 1) + (0, up, 0), 0.4)
    add(np.stack([np.full(n + 1, -12.5), hi, zs], 1), np.stack([np.full(n + 1, 12.5), hi, zs], 1), 0.6); add(np.stack([np.full(n + 1, -12.5), lo, zs], 1), np.stack([np.full(n + 1, 12.5), lo, zs], 1), 0.6)
    i = np.arange(0, n, 2)
    add(np.stack([np.full(len(i), -12.5), hi[i], zs[i]], 1), np.stack([np.full(len(i), 12.5), hi[i + 2], zs[i + 2]], 1), 0.45); add(np.stack([np.full(len(i), 12.5), hi[i], zs[i]], 1), np.stack([np.full(len(i), -12.5), hi[i + 2], zs[i + 2]], 1), 0.45)


def pylon(zc, ground):
    """Irving Morrow's pylons: tall tapering shafts of concrete that flank the road and end in stepped crowns."""
    yr = float(road_y(zc))
    with at(0, 0, zc):
        g = ground - FOUND
        A.mould(CONCR, [(-13.2, -3.6), (13.2, -3.6), (13.2, 3.6), (-13.2, 3.6)], [(0.0, g), (0.0, yr - TRUSS)], CONC * 0.96, top=CONC)
        for s in (-1, 1):
            with at(0, s * 16.0):
                A.mould(CONCR, stepped(3.1, 5.0, 0.35), [(0.8, g), (0.0, yr + 4.0), (0.0, yr + 9.0)], CONC, top=CONC)
                A.mould(CONCR, stepped(2.6, 4.3, 0.35), [(0.0, yr + 9.0), (0.0, yr + 12.6)], CONC * 1.03, top=CONC); A.mould(CONCR, stepped(2.0, 3.4, 0.3), [(0.0, yr + 12.6), (0.0, yr + 15.4)], CONC * 1.05, top=CONC)
                for q in (0, 90, 180, 270):
                    with at(q):
                        d = 5.0 if q % 180 == 0 else 3.1
                        for u, y1 in ((-0.9, yr + 6.5), (0.0, yr + 8.2), (0.9, yr + 6.5)):
                            bx(CONCR, u - 0.28, u + 0.28, yr - 12, y1, d, d + 0.16, CONC_D, "xXZY")


def housing(x0, x1, z0, z1, g, top, c=CONC):
    """An anchorage housing: plain concrete walls with pilasters and a cornice."""
    Rg = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    A.mould(CONCR, Rg, [(0.0, g), (0.0, top - 1.2), (0.4, top - 1.0), (0.4, top)], c, top=c * 0.95)
    for a, b, L in A.sides(Rg):
        with A.side(a, b):
            n = max(1, int(L / 9))
            for i in range(n + 1):
                u = -L / 2 + 0.8 + (L - 1.6) * i / n
                bx(CONCR, u - 0.8, u + 0.8, g, top - 1.2, 0.0, 0.3, c * 1.04, "xXZ")


def bent(z, pair=9.0):
    """A braced steel tower under the approach viaduct: four legs, girts and crosses on every face, on concrete footings."""
    S = [s_of_z(z) - pair / 2, s_of_z(z) + pair / 2]
    g = ground_y(z)
    yt = float(road_y(z)) - TRUSS
    if yt - g < 4:
        return
    n = max(1, int(round((yt - g) / 11)))
    Y = np.linspace(g + 1, yt, n + 1)
    def add(a, b, w):
        put(STEEL, bars(np.array(a), np.array(b), w, w, ORANGE))
    C4 = [(-XL, S[0]), (XL, S[0]), (XL, S[1]), (-XL, S[1])]
    for u, s in C4:
        add([WA(u, g - 1, s)], [WA(u, yt, s)], 1.2)
        p = WA(u, 0, s)
        bx(CONCR, float(p[0]) - 2, float(p[0]) + 2, g - FOUND, g + 1.0, float(p[2]) - 2, float(p[2]) + 2, CONC, "xXzZY")
    for (ua, a), (ub, b) in zip(C4, C4[1:] + C4[:1]):
        mid = (ua + ub) / 2
        for y0, y1 in zip(Y, Y[1:]):
            add([WA(ua, y1, a)], [WA(ub, y1, b)], 0.6)
            if a == b:                                       # the broad faces carry two crosses side by side
                add([WA(ua, y0, a), WA(mid, y0, a), WA(mid, y0, a), WA(ub, y0, b)], [WA(mid, y1, a), WA(ua, y1, a), WA(ub, y1, b), WA(mid, y1, a)], 0.4)
            else:
                add([WA(ua, y0, a), WA(ub, y0, b)], [WA(ub, y1, b), WA(ua, y1, a)], 0.4)
        if a == b:
            add([WA(mid, g, a)], [WA(mid, yt, a)], 0.7)


def abutment(s):
    z = float(frame(s)[1])
    x, zc, nx, nz = (float(v) for v in frame(s))
    with at(math.degrees(math.atan2(-nz, nx)), x, zc):
        bx(CONCR, -15, 15, ground_y(z) - FOUND, float(road_y(z)) - 0.8, -5, 5, CONC, "xXzZY")


def main():
    tower(-ZT, True); tower(ZT); cables(); deck(); traffic(); arch()
    for z in (Z_S1, Z_S2, Z_N1, Z_N2):
        pylon(z, ground_y(z))
    housing(-19.0, 19.0, -1200.0, Z_S2 - 5.2, 4.0, 27.0); housing(-17.5, 17.5, Z_N1 + 5.2, Z_N2 - 5.2, 45.0, 64.5)
    for z in (-1122.0, -1160.0, -1212.0, -1258.0, 1130.0, 1175.0, 1220.0, 1265.0, 1310.0):
        bent(z)
    abutment(3.0); abutment(S_END - 3.0)
    A.save(QID, footprint(), look={STEEL: {"metallic": 0.15, "roughness": 0.6}}, join={"gilt": "tela"}, vary=0.06)


if __name__ == "__main__":
    main()
