"""
Leaning Tower of Pisa (Q39054) and the whole Piazza dei Miracoli (Piazza del Duomo, Pisa), built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The tower: begun 1173 (attributed to Bonanno Pisano, Guglielmo and/or Diotisalvi, died before 1200), resumed by
Giovanni di Simone (1272), belfry by Tommaso di Andrea Pisano (finished 1372). The cathedral: Buscheto (begun 1064)
and Rainaldo (façade, 12th c.). The baptistery: Diotisalvi (1152), Nicola and Giovanni Pisano (Gothic upper parts,
finished 1363). The Camposanto: Giovanni di Simone (1278–1464). Public domain.

What is modelled:
- The tower (the model is filed under it and its origin is the centre of its base): the stepped plinth, the ground
  storey with 15 blind arches on engaged columns and grey bands, the six open loggias of 30 columns each with
  their arches and cornices around the striped core, the railing of the terrace, the belfry with 12 arched bell
  openings, its cornice and top railing. The whole tower is ROTATED ABOUT THE CENTRE OF ITS BASE by today's lean,
  3.97°, towards bearing 180° (south): the top stands 3.9 m south of the base, the belfry rim reaches 56.67 m on
  the north side and 55.8 m on the south side (the published 56.67 / 55.86 m).
- The cathedral (Duomo di Santa Maria Assunta): the Latin cross of five naves and a three-nave transept, the
  clerestories, lean-to and gabled lead roofs, the main apse and the two transept apses (with their loggias), the
  elliptical dome on its drum with its gallery of columns, lantern and cross, the façade with the seven blind
  arches, the three bronze doors and the four tiers of open loggias, the statues of the Madonna and the
  evangelists, the blind arcades and windows of the side walls, the white marble with grey bands, the marble
  platform with its step.
- The baptistery: the stepped base, the ground storey with 20 blind arches, half-columns and four portals, the
  loggia of 60 small columns with 20 Gothic gables and pinnacles above it, the third storey with 20 windows, gables
  and pinnacles, the outer dome (lead on the south-east half facing the cathedral, red tiles on the north-west
  half facing the sea), the 12-sided truncated cone that rises out of it, the small cupola and the statue of
  St John the Baptist.
- The Camposanto: the walled cloister on the north side, with its marble blind arches on the south front only (43, the
  others are of brick), the lead gallery roofs, the courtyard with its tracery windows and three lawns, the doors and
  the Gothic tabernacle of the south front, the Cappella Dal Pozzo with its small dome at the east end.
- The square: the green lawns (prato) as OpenStreetMap draws them, on a paved ground that stands for the paths;
  the iron fence around the tower.
- The city wall along the square with its merlons, the fountain of the putti, the sunken ring round the tower, people.
- Not modelled: the Museo dell'Opera and the other buildings around the square, the interiors (but for the Camposanto
  galleries) and the slight curve of the tower's upper storeys (the masons corrected the lean as they built).

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap ways 35667218 (tower base), 22945163 + building:parts 263406583, 265815349–265815382
  (cathedral), 22945162 + parts 252318078–252318327 and relations 3384306–3384315 (baptistery), relation 154289
  (ways 35667219/35667220: Camposanto), 163739528 (Cappella Dal Pozzo), 265818616 (cathedral platform), the grass
  areas 112723669–115600063, 217906953, 237169474–237169476, in the axes of heading 270.3° (the cathedral façade
  faces due west; its nave is squared to the axes within ~0.2 m).
- Tower: 56.67 m high side, 55.86 m low side, base Ø 15.484 m, 8 storeys, lean 3.97° (en.wikipedia); the storey
  levels from the OSM parts (relations 3381971–3382005: ground storey cornice 10.6–13 m, 30-column loggias from
  13 to 48 m, belfry railing 55.8–57 m); axial height 56.37 m (so that the two sides come out at 56.67 / 55.80 m),
  belfry Ø 12.7 m (OSM 252151275). Six loggias evenly spaced, 6.07 m each (the OSM cornice levels are uneven).
- Cathedral: OSM building:parts heights (nave 35 m, aisles 30 m, dome drum 37 m, dome 45 m, lantern 47 m,
  apse 30 m, transept apses 20 m, façade 36.5 m); body 36.4 × 88.7 m, transept 64.7 × 24.9 m, total length
  ≈ 100 m with the apse. Measured again on photographs: first cornice 11.4 m, eaves of the aisles 17.8 m, of the nave
  28.7 m, ridge 33.9 m (the OSM levels are 3–5 m too high)
  and the dome to 48.4 m with the cross. Tiers of the façade estimated on photos (±10 %).
- Baptistery: Ø 34.13 m (circumference 107.2 m), 54.86 m high (en.wikipedia), OSM parts: ground order to 13.4 m,
  loggia 13.4–18.8 m (columns), 30 gables counted on photographs, third order to 32 m, dome 32–45 m, cone to 51.5 m, cupola to
  55 m; the lead and tiled faces of the cone as the OSM roof:material tags give them.
- Camposanto: OSM outline (≈ 136 × 50 m, published 126 × 52 m inside), height of the walls 10.6 m and of the roof
  ridge 13.6 m estimated (±15 %); 43 blind arches on the south side (en.wikipedia).
White Carrara and San Giuliano marble with grey bands, lead roofs, the baptistery dome half lead, half tiles.

Axes (docs/MODEL_SPEC.md): +Y up, +Z points to heading 270.3° (west: the cathedral façade and the baptistery),
+X to 180.3° (south). Origin on the ground at the centre of the base of the tower; the cathedral lies 23–123 m to
the west, the baptistery 196 m, the Camposanto 82–138 m to the north.

    python model_sources/Q39054_leaning_tower_of_pisa.py   -> models/Q39054/model.glb (+ triangles in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import cap, offset, ring_area  # noqa: E402
import archkit as A  # noqa: E402
from archkit import add, at, band, bx, deck, disc, flat, grow, lat, limb, op, recess, rect, save, up  # noqa: E402

HEADING = 270.3
LEAN_DEG = 3.97
LEAN_BEARING = 180.0
TOWER_H = 56.37          # axial height of the tower to the top of the belfry

# ── Colours ──────────────────────────────────────────────────────────────────
C3 = lambda *c: np.array(c, float)                              # noqa: E731
MARBLE, MARBLE_L = C3(0.86, 0.845, 0.80), C3(0.93, 0.92, 0.885)     # white Carrara / San Giuliano marble; cornices, columns
MARBLE_SH, MARBLE_D = C3(0.74, 0.725, 0.69), C3(0.70, 0.69, 0.66)   # walls in the shade of the loggias; plinths
BAND, LOZ = C3(0.60, 0.62, 0.63), C3(0.42, 0.45, 0.48)              # grey courses; inlays
BROWN, OCHRE = C3(0.72, 0.62, 0.50), C3(0.76, 0.66, 0.50)           # weathered reused blocks of the south side
LEAD, LEAD_D, ROOF = C3(0.64, 0.64, 0.64), C3(0.50, 0.50, 0.51), C3(0.56, 0.52, 0.48)
TILE, BRICK, WOOD = C3(0.70, 0.36, 0.24), C3(0.62, 0.43, 0.34), C3(0.36, 0.25, 0.16)
DARK, GALLERY = C3(0.13, 0.13, 0.14), C3(0.44, 0.38, 0.32)
BRONZE, DOOR, GOLD, IRON = C3(0.40, 0.33, 0.22), C3(0.24, 0.23, 0.20), C3(0.80, 0.64, 0.28), C3(0.16, 0.16, 0.17)
GRASS, PAVING, STEP = C3(0.34, 0.50, 0.23), C3(0.60, 0.585, 0.55), C3(0.84, 0.82, 0.78)

DATA = json.loads(r"""{"platform":[[-54.4,128.1],[-54.4,75.1],[-68.8,75.1],[-68.8,65.5],[-69.6,64.7],[-71.4,61.4],[-72.0,57.6],[-71.4,53.9],[-69.6,50.5],[-68.7,49.6],[-68.6,39.6],[-54.5,39.7],[-54.6,28.8],[-44.6,28.7],[-44.6,28.4],[-43.8,26.1],[-42.5,23.7],[-40.7,21.8],[-38.2,19.8],[-35.6,18.7],[-32.8,18.0],[-29.9,18.0],[-26.6,18.5],[-23.4,20.1],[-20.6,22.5],[-18.9,24.9],[-17.5,28.1],[-17.5,28.9],[-7.4,28.9],[-7.5,39.9],[6.4,40.0],[6.4,50.1],[8.6,52.6],[9.9,56.3],[10.0,60.1],[8.7,63.9],[6.5,66.4],[6.5,75.2],[-7.7,75.2],[-8.0,128.2],[-22.6,128.1],[-31.1,128.1],[-39.6,128.1]],"cathedral":[[1.2,69.9],[-13.0,69.9],[-13.3,122.8],[-19.8,122.8],[-22.6,122.8],[-31.1,122.8],[-39.6,122.8],[-41.9,122.8],[-49.1,122.8],[-49.1,69.9],[-63.5,69.8],[-63.5,63.9],[-63.5,63.0],[-64.1,62.7],[-65.4,61.4],[-66.3,59.6],[-66.7,57.6],[-66.3,55.6],[-65.4,53.8],[-63.9,52.4],[-63.4,52.2],[-63.4,45.0],[-51.7,45.0],[-49.2,45.0],[-49.3,34.0],[-39.3,34.0],[-39.3,29.3],[-38.9,28.2],[-38.2,26.9],[-37.1,25.7],[-35.5,24.4],[-33.9,23.8],[-32.1,23.3],[-30.4,23.3],[-28.2,23.6],[-26.3,24.6],[-24.6,26.1],[-23.5,27.6],[-22.8,29.2],[-22.8,34.2],[-12.7,34.2],[-12.8,45.2],[-10.3,45.2],[1.1,45.2],[1.1,52.4],[1.1,52.6],[2.7,53.6],[4.0,55.3],[4.7,57.2],[4.7,59.3],[4.0,61.3],[2.8,62.9],[1.2,63.9]],"campo_out":[[-94.1,203.4],[-91.0,170.5],[-81.9,75.3],[-99.0,72.7],[-109.0,71.0],[-124.8,68.4],[-128.0,84.5],[-129.1,93.8],[-131.1,117.9],[-135.6,171.1],[-138.3,202.5]],"campo_in":[[-104.9,190.9],[-103.3,174.9],[-102.9,171.4],[-102.7,168.6],[-99.2,127.0],[-98.8,123.0],[-98.6,120.3],[-95.6,85.6],[-115.3,82.8],[-118.6,118.4],[-118.9,121.0],[-119.2,125.3],[-122.9,167.2],[-123.1,169.8],[-123.4,173.6],[-124.8,190.0]],"pozzo":[[-109.0,71.0],[-107.5,61.9],[-97.4,63.7],[-98.6,70.8],[-99.0,72.7]],"lawns":{"112723669":[[-25.5,168.1],[-25.2,132.5],[-5.2,132.8],[-5.0,76.6],[12.3,77.3],[12.4,67.4],[15.1,63.7],[15.8,62.0],[16.4,59.5],[16.2,57.0],[15.7,55.3],[14.8,53.4],[14.1,52.2],[12.6,51.1],[12.7,48.5],[50.6,55.2],[33.8,170.8]],"112723672":[[-86.1,167.0],[-82.3,123.0],[-56.9,123.5],[-57.0,132.1],[-31.6,132.4],[-31.6,167.7]],"112723675":[[-63.9,-3.3],[-27.5,6.1],[-26.0,6.4],[-24.7,6.3],[-23.4,5.9],[-22.3,5.2],[-21.6,4.2],[-21.3,2.8],[-21.3,1.3],[-22.6,-7.6],[-23.3,-16.5],[-23.3,-22.7],[-23.2,-29.5],[-22.6,-36.6],[-21.6,-44.1],[-20.1,-52.5],[-17.5,-63.2],[-57.5,-64.1],[-58.4,-63.7],[-59.3,-63.0],[-59.7,-61.8],[-65.4,-5.9]],"112723676":[[-13.8,-5.2],[-14.0,-15.5],[-13.6,-25.2],[-13.2,-31.5],[-12.6,-38.0],[-11.6,-43.9],[-10.1,-50.7],[-5.5,-71.3],[-0.2,-70.3],[9.6,-10.6],[7.1,-12.5],[4.7,-13.6],[1.9,-14.5],[-1.0,-14.5],[-4.1,-14.0],[-6.7,-13.1],[-8.8,-11.8],[-10.7,-10.0],[-12.2,-7.8]],"112723677":[[-81.9,119.4],[-78.2,76.3],[-56.3,76.4],[-56.8,119.8]],"115600052":[[12.0,-7.5],[13.3,-4.2],[13.8,-1.2],[13.9,1.7],[13.5,4.3],[12.4,6.7],[10.5,9.3],[8.5,11.3],[6.0,12.7],[8.1,14.3],[11.3,15.5],[13.7,15.7],[16.3,15.1],[46.2,2.6]],"115600053":[[-62.7,5.0],[-29.1,14.4],[-37.6,16.7],[-43.0,21.0],[-46.0,26.0],[-49.7,25.6]],"115600055":[[51.4,51.5],[12.8,45.1],[12.8,43.0],[44.4,28.0],[52.9,39.9]],"115600061":[[-55.6,38.1],[-55.7,25.2],[-67.4,7.6],[-70.8,38.1]],"115600063":[[54.8,28.3],[53.8,27.8],[53.2,27.2],[52.3,26.1],[52.2,25.4],[51.9,23.7],[46.1,27.0],[53.8,37.8]],"217906953":[[32.9,177.6],[12.6,298.9],[-52.9,300.3],[-64.4,300.6],[-71.9,300.9],[-76.8,301.0],[-83.2,242.7],[-80.0,242.3],[-80.8,234.3],[-84.5,234.7],[-85.0,227.7],[-87.8,228.1],[-147.6,235.9],[-150.7,236.3],[-150.8,234.0],[-153.1,234.2],[-152.9,228.1],[-150.2,203.4],[-91.5,205.0],[-91.3,201.8],[-89.1,201.3],[-86.7,174.0],[-73.3,173.7],[-60.0,173.6],[-33.8,174.2],[-36.9,176.5],[-42.2,180.0],[-47.4,186.3],[-49.7,193.5],[-49.2,200.3],[-47.2,206.7],[-43.1,212.0],[-37.6,215.9],[-31.1,217.8],[-24.3,217.6],[-17.9,215.3],[-12.6,211.2],[-8.5,205.1],[-6.8,197.9],[-7.5,190.5],[-10.7,183.9],[-15.5,179.0],[-21.2,174.7]],"237169474":[[-123.4,173.6],[-103.3,174.9],[-104.9,190.9],[-124.8,190.0]],"237169475":[[-122.9,167.2],[-102.7,168.6],[-99.2,127.0],[-119.2,125.3]],"237169476":[[-118.6,118.4],[-98.6,120.3],[-95.6,85.6],[-115.3,82.8]]}}""")
FOOTPRINT = [(34, 177), (13, 300), (-77, 302), (-84, 243), (-88, 229), (-148, 236.5), (-150.5, 228), (-150.5, 203.5),
             (-138.8, 203.4), (-136, 171), (-131.7, 118), (-129.6, 94), (-128.6, 84.5), (-125.4, 67.8), (-110, 61.5),
             (-96.5, 61.5), (-82, 73), (-70, 67), (-66, 30), (-66, -66), (-14, -73), (11, -72), (47, -10), (55, 24),
             (57, 55)]


# ── Drawing helpers ─────────────────────────────────────────────────────────
R = np.random.default_rng(39)
TAU = 2 * math.pi


def moved(fn, f):
    """Draw fn() and pass every new point through f."""
    n0 = {k: len(v[0]) for k, v in A.D.items()}
    fn()
    for k, (V, F, C) in A.D.items():
        for i in range(n0.get(k, 0), len(V)):
            V[i] = f(np.array(V[i], float))


def circ(fn, r, cx=0.0, cz=0.0, a0=0.0, sx=None, sz=None):
    """fn() draws a straight wall (u along it, y, w outwards); it is bent round a circle (or ellipse sx, sz) of radius r.
    u = 0 looks to the angle a0 (0 = +x, 90° = +z); u grows clockwise seen from above, as on any wall seen from outside."""
    sx, sz = sx or r, sz or r

    def f(v):
        t = a0 - v[:, 0] / r
        return np.stack([cx + (sx + v[:, 2]) * np.cos(t), v[:, 1], cz + (sz + v[:, 2]) * np.sin(t)], 1)
    moved(fn, f)


def bays(prof, cs, us, w=0.0, mat="marmol", ends=False):
    """A moulding [(projection, y)] along the wall, cut at every u of us (so that it can be bent)."""
    for i, ((wa, ya), (wb, yb)) in enumerate(zip(prof, prof[1:])):
        c = cs[i % len(cs)] if isinstance(cs, list) else cs
        for u0, u1 in zip(us, us[1:]):
            add(mat, [(u0, ya, w + wa), (u1, ya, w + wa), (u1, yb, w + wb), (u0, yb, w + wb)], c, (0, -(wb - wa), yb - ya + 1e-4))
        if ends and yb > ya:
            for u, q in ((us[0], -1), (us[-1], 1)):
                add(mat, [(u, ya, w), (u, ya, w + wa), (u, yb, w + wb), (u, yb, w)], np.asarray(c) * 0.9, (q, 0, 0))


def striped(us, y0, y1, w=0.0, period=1.3, bandh=0.3, c=MARBLE, cb=BAND, mat="marmol", first=0.9, top=None):
    """White courses with thin grey ones, piece by piece along us; top(u) = a sloping upper edge."""
    y, grey, h = y0, False, first
    while y < y1 - 1e-6:
        yb = min(y + h, y1)
        k = R.uniform(0.95, 1.03)
        for u0, u1 in zip(us, us[1:]):
            if top is None:
                rect(mat, u0, u1, y, yb, np.array(cb if grey else c) * k, w)
            else:
                a, b = top(u0), top(u1)
                if max(a, b) > y:
                    pts = [(u0, min(y, a)), (u1, min(y, b)), (u1, min(yb, b)), (u0, min(yb, a))]
                    flat(mat, pts, np.array(cb if grey else c) * k, w) if min(a, b) > y + 0.02 else None
        y, grey = yb, not grey
        h = bandh if grey else period - bandh


def col(u, w, y0, y1, r, c=MARBLE_L, seg=6, cap_h=None, base=True, mat="marmol"):
    """A cheap column: square base, shaft, spreading capital with its abacus."""
    h = cap_h or 2.6 * r
    if base:
        bx(mat, u - 1.35 * r, u + 1.35 * r, y0, y0 + 0.7 * r, w - 1.35 * r, w + 1.35 * r, c, "xXZY")
    lat(mat, [(r, y0 + 0.7 * r * base), (r * 0.88, y1 - h), (r * 1.05, y1 - h * 0.92), (r * 1.55, y1 - 0.25 * h)], c, seg, u, w)
    bx(mat, u - 1.6 * r, u + 1.6 * r, y1 - 0.25 * h, y1, w - 1.6 * r, w + 1.6 * r, c, "xXZy")


def arches(cs, ys, y1, w0, w1, c=MARBLE, n=6, t=0.0, mat="marmol", pier=None, soffit=None, top=None, c_t=None, back=False):
    """A row of round arches: cs = [(centre, radius, half bay)], springing ys, straight upper edge y1 (or top(u)), from w0 to w1."""
    T = top or (lambda u: y1)
    a = np.linspace(0, math.pi, n + 1)
    so = MARBLE_SH if soffit is None else soffit
    for uc, r, hb in cs:
        s = ys(uc) if callable(ys) else ys
        P = [(uc + r * math.cos(k), s + r * math.sin(k)) for k in a]
        for (ua, ya), (ub, yb) in zip(P, P[1:]):
            add(mat, [(ub, yb, w1), (ua, ya, w1), (ua, T(ua), w1), (ub, T(ub), w1)], c, (0, 0, 1))
            if back:
                add(mat, [(ub, yb, w0), (ua, ya, w0), (ua, T(ua), w0), (ub, T(ub), w0)], so, (0, 0, -1))
            m = ((ua + ub) / 2 - uc, (ya + yb) / 2 - s)
            add(mat, [(ua, ya, w0), (ub, yb, w0), (ub, yb, w1), (ua, ya, w1)], so, (-m[0], -m[1], 0))
        for ua, ub in ((uc - hb, uc - r), (uc + r, uc + hb)):
            if ub - ua > 0.02:
                add(mat, [(ua, s, w1), (ub, s, w1), (ub, T(ub), w1), (ua, T(ua), w1)], c, (0, 0, 1))
        if t:
            A.strip(mat, P, [(uc + (r + t) * math.cos(k), s + (r + t) * math.sin(k)) for k in a], MARBLE_L if c_t is None else c_t, w1 + 0.05)


def window(u, w, y0, y1, wd, t=0.16, d=0.1, two=False, mat="marmol", n=4):
    """A round-headed window: dark glass in a raised frame; two = with a colonnette in the middle."""
    o = op(u, wd, y0, y1, wd / 2)
    flat("glass", A.shape(o, 0, n), DARK, w + 0.03)
    band(mat, o, t, MARBLE_L, w + d, n=n)
    bx(mat, u - wd / 2 - t, u + wd / 2 + t, y0 - 0.16, y0, w, w + d + 0.06, MARBLE_L, "ZYy")
    if two:
        bx(mat, u - 0.07, u + 0.07, y0, y1 - 0.1, w + 0.03, w + d, MARBLE_L, "xXZ")


def slit(u, w, y0, y1, wd):
    rect("glass", u - wd / 2, u + wd / 2, y0, y1, DARK, w + 0.03)
    for q in (-1, 1):
        rect("marmol", *sorted((u + q * wd / 2, u + q * (wd / 2 + 0.14))), y0, y1 + 0.14, MARBLE_L, w + 0.06)
    rect("marmol", u - wd / 2, u + wd / 2, y1, y1 + 0.14, MARBLE_L, w + 0.06)


def loz(u, w, y, h):
    """The sunk lozenge of the Pisan Romanesque: stepped frames of white and grey marble."""
    for k, c in ((1.0, MARBLE_L), (0.76, LOZ), (0.52, MARBLE), (0.26, LOZ * 0.9)):
        q = h / 2 * k
        flat("marmol", [(u, y - q), (u + q * 0.92, y), (u, y + q), (u - q * 0.92, y)], c, w + 0.03 + 0.025 * (1 - k) * 2)


def rosette(u, w, y, r):
    disc("marmol", u, y, r, MARBLE_L, w + 0.03, 12)
    A.ring("marmol", u, y, r * 0.62, r * 0.84, LOZ, w + 0.055, 12)
    disc("marmol", u, y, r * 0.3, LOZ, w + 0.055, 6)


def sheets(P, c=LEAD, step=1.15, rows=3, mat="lead"):
    """A slope [eave a, eave b, ridge b, ridge a] covered with long plates of different greys."""
    a, b, d, e = (np.asarray(p, float) for p in P)
    n = max(1, int(round(max(np.linalg.norm(b - a), np.linalg.norm(d - e)) / step)))
    for i in range(n):
        p0, p1, q0, q1 = a + (b - a) * i / n, a + (b - a) * (i + 1) / n, e + (d - e) * i / n, e + (d - e) * (i + 1) / n
        cut = np.r_[0, np.sort(R.uniform(0.1, 0.9, rows - 1)), 1]
        for s, t in zip(cut, cut[1:]):
            k = R.uniform(0.9, 1.07) if R.random() > 0.12 else R.uniform(0.76, 0.86)
            cc = np.array(c) * k * (np.array([1.03, 0.98, 0.93]) if R.random() < 0.15 else 1)
            up(mat, [p0 + (q0 - p0) * s, p1 + (q1 - p1) * s, p1 + (q1 - p1) * t, p0 + (q0 - p0) * t], cc)


def knobs(a, b, step=3.3, h=0.7):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(round(np.linalg.norm(b - a) / step)))
    for i in range(n + 1):
        p = a + (b - a) * i / n
        lat("marmol", [(0.13, p[1] - 0.1), (0.13, p[1] + h * 0.5), (0.22, p[1] + h * 0.6), (0.2, p[1] + h * 0.9), (0.0, p[1] + h)], MARBLE_D, 5, p[0], p[2])


def statue(x, y, z, h, ang=0.0, c=MARBLE_L, base=0.5):
    if base:
        with at(ang, x, z):
            bx("marmol", -0.3, 0.3, y - 0.2, y + base, -0.3, 0.3, c, "xXzZY")
    A.figure("marmol", x, y + base, z, h, c, ang, robe=True, la=((0.17, 0.62, 0.06), (0.08, 0.66, 0.2)), ra=((-0.17, 0.6, 0.04), (-0.2, 0.45, 0.1)), seg=5)


def lin(a, b, n):
    return list(np.linspace(a, b, n + 1))


# ── The tower: drawn upright, then turned round the centre of its base ────────────────────────────
def lean(v):
    b = math.radians(LEAN_BEARING - HEADING)                    # towards the bearing: heading = +z, heading − 90° = +x
    d = np.array([-math.sin(b), math.cos(b)])
    k = np.array([d[1], 0.0, -d[0]])
    th = math.radians(LEAN_DEG)
    return v * math.cos(th) + np.cross(k, v) * math.sin(th) + np.outer(v @ k, k) * (1 - math.cos(th))


def tower_storeys():
    R0 = 7.74
    B1 = TAU * R0 / 15
    U = lin(-B1 / 2, B1 * 14.5, 60)

    def ground():
        bays([(0.45, -3.0), (0.45, 0.35), (0.3, 0.45), (0.3, 0.8), (0.0, 0.95), (-0.45, 0.97)], [MARBLE_D, MARBLE, MARBLE_L, MARBLE], U)
        striped(U, 0.9, 11.0, -0.38, 1.25, 0.24)
        for i in range(15):
            u = i * B1
            col(u + B1 / 2, 0.02, 0.8, 8.55, 0.37, seg=8, cap_h=1.05)
            arches([(u, 1.2, B1 / 2)], 8.55, 11.0, -0.38, 0.12, MARBLE, 6, 0.24)
            loz(u, -0.38, 9.15, 1.5)
            if i % 4 == 1:
                window(u, -0.38, 3.4, 5.4, 0.55, 0.12)
        window(0.0, -0.38, 0.9, 4.2, 1.3, 0.3, 0.16)
        bays([(0.12, 11.0), (0.4, 11.15), (0.4, 11.35), (0.55, 11.6), (-1.9, 11.62)], [MARBLE_SH, MARBLE_L, MARBLE_L, MARBLE_D], U)
    circ(ground, R0, a0=LEAN_A + math.pi)
    Y0_, HS = 11.6, (48.0 - 11.6) / 6
    rf, rc = 7.2, 5.95                                           # line of the columns, core
    B2 = TAU * rf / 30
    for k in range(6):
        y = Y0_ + k * HS
        ys, yt = y + 4.15, y + HS - 0.45

        def loggia():
            V = lin(0, B2 * 30, 60)
            C = lin(0, B2 * 30, 40)
            striped(C, y, y + HS - 0.5, rc - rf, 1.0, 0.18, MARBLE_SH, np.array(BAND) * 1.12)
            for i in range(30):
                u = i * B2
                col(u, 0.0, y + 0.02, ys, 0.2, seg=6, cap_h=0.62)
                arches([(u + B2 / 2, B2 / 2 - 0.2, B2 / 2)], ys, yt, -0.28, 0.28, MARBLE, 6)
            for u0, u1 in zip(V, V[1:]):                         # ceiling of the gallery
                add("marmol", [(u0, yt - 0.12, rc - rf), (u1, yt - 0.12, rc - rf), (u1, yt - 0.12, 0.28), (u0, yt - 0.12, 0.28)], MARBLE_SH, (0, -1, 0))
            bays([(0.28, yt), (0.5, yt + 0.1), (0.5, yt + 0.24), (0.68, yt + 0.42), (0.62, yt + 0.45), (rc - rf - 0.1, yt + 0.47)],
                 [MARBLE_SH, MARBLE_L, LOZ * 1.3, MARBLE_L, MARBLE_D], V)
            for q in ((k * 7 + 3) % 30, (k * 11 + 17) % 30):       # doors of the stairs
                rect("glass", (q + 0.5) * B2 - 0.42, (q + 0.5) * B2 + 0.42, y + 0.1, y + 2.4, DARK, rc - rf + 0.05)
        circ(loggia, rf, a0=0.1 * k)


def tower_belfry():
    y0, yt = 48.0, TOWER_H
    ro, ri = 6.35, 3.7
    B = TAU * ro / 12
    big = lambda i: i % 2 == 0                                   # noqa: E731

    def outer():
        for i in range(12):
            with at(0, i * B):
                o = op(0, 1.75, y0 + 1.3, y0 + 5.0, 0.875) if big(i) else op(0, 0.9, y0 + 2.6, y0 + 4.6, 0.45)
                e = o[1] / 2 + 0.12
                A.wall("marmol", -e, e, y0, yt - 1.1, MARBLE, 0.0, [o], 6)
                for u0, u1 in ((-B / 2, -e), (e, B / 2)):
                    striped([u0, (u0 + u1) / 2, u1], y0, yt - 1.1, 0.0, 1.0, 0.18)
                recess("marmol", o, 1.1, MARBLE_SH, DARK, 0.0, 1.0, not big(i), "glass", n=6)
                P, Q = A.shape(o, 0.0, 6)[1:], A.shape(o, 0.55, 6)[1:]
                for j in range(1, len(P) - 2):                   # striped voussoirs
                    A.strip("marmol", P[j:j + 2], Q[j:j + 2], LOZ * 1.15 if j % 2 else MARBLE_L, 0.06)
                col(-B / 2, 0.16, y0 + 0.3, yt - 2.25, 0.2, seg=6, cap_h=0.62)
                arches([(0, B / 2 - 0.2, B / 2)], yt - 2.25, yt - 1.1 + 0.55, 0.0, 0.34, MARBLE, 6, 0.12)
        V = lin(-B / 2, 11.5 * B, 48)
        bays([(0.3, y0), (0.3, y0 + 0.3), (0.0, y0 + 0.36)], MARBLE_L, V)
        c0 = yt - 0.55
        bays([(0.34, c0), (0.4, c0 + 0.12), (0.62, c0 + 0.3), (0.72, c0 + 0.52), (0.72, c0 + 0.55), (ri - ro, c0 + 0.57)],
             [LOZ, MARBLE_L, MARBLE_SH, MARBLE_L, MARBLE_D], V)
        for u in lin(0, 12 * B, 72)[:-1]:                         # corbels under the rim
            bx("marmol", u - 0.13, u + 0.13, c0 - 0.1, c0 + 0.28, 0.3, 0.62, MARBLE_L, "xXZ")
    circ(outer, ro)

    def inner():
        b = TAU * ri / 12
        for i in range(12):
            o = op(i * b, 0.95, y0 + 1.3, y0 + 5.0, 0.475)
            for u0, u1 in ((i * b - b / 2, i * b), (i * b, i * b + b / 2)):
                add("marmol", [(u0, y0, 0), (u1, y0, 0), (u1, yt - 0.02, 0), (u0, yt - 0.02, 0)], MARBLE_SH, (0, 0, -1))
            if big(i):
                V = [(u, y, -0.05) for u, y in A.shape(o, 0, 5)]
                add("glass", V, (0.34, 0.38, 0.42), (0, 0, -1))
    circ(inner, ri)
    deck("marmol", [(ri * math.cos(a), ri * math.sin(a)) for a in np.linspace(0, TAU, 25)[:-1]], y0 + 0.4, MARBLE_D)
    for i in range(0, 12, 2):                                     # the bells in the big openings
        a = TAU * i / 12
        x, z = 5.75 * math.cos(a), 5.75 * math.sin(a)
        lat("bronce", [(0.62, y0 + 1.9), (0.5, y0 + 2.2), (0.36, y0 + 2.9), (0.16, y0 + 3.2), (0.0, y0 + 3.25)], BRONZE, 8, x, z)
        with at(math.degrees(math.pi / 2 - a), x, z):
            bx("madera", -0.9, 0.9, y0 + 3.2, y0 + 3.45, -0.12, 0.12, WOOD)
    for r, y, n in ((7.62, y0, 45), (6.85, yt, 36)):              # railings
        P = [(r * math.cos(TAU * k / n), r * math.sin(TAU * k / n)) for k in range(n + 1)]
        for a, b in zip(P, P[1:]):
            with A.side(b, a):
                L = math.hypot(a[0] - b[0], a[1] - b[1]) / 2
                bx("hierro", -L - 0.03, -L + 0.03, y, y + 1.15, -0.03, 0.03, IRON, "xXzZ")
                for h in (0.45, 0.8, 1.12):
                    bx("hierro", -L, L, y + h, y + h + 0.035, -0.02, 0.02, IRON, "zZY")
    x, z = -3.0, 5.0                                             # the flag of Pisa
    limb("hierro", (x, yt, z), (x, yt + 4.6, z), 0.06, 0.04, (0.75, 0.75, 0.75), 5)
    for q in (-1, 1):
        for i in range(5):
            u0, u1 = i * 0.4, (i + 1) * 0.4
            zz = [z + 0.18 * math.sin(u * 3) + q * 0.012 for u in (u0, u1)]
            add("tela", [(x + u0, yt + 3.3, zz[0]), (x + u1, yt + 3.25, zz[1]), (x + u1, yt + 4.45, zz[1]), (x + u0, yt + 4.5, zz[0])], (0.72, 0.1, 0.12), (0, 0, q))


LEAN_A = 0.0                                                    # the tower leans to +x (south)


def catino():
    """The paved ring round the foot of the tower, with its inlaid lozenges."""
    n = 24
    for r0, r1, c in ((8.1, 8.7, MARBLE_D), (8.7, 11.2, MARBLE), (11.2, 11.9, MARBLE_D), (11.9, 12.7, PAVING)):
        for k in range(n * 2):
            a, b = TAU * k / n / 2, TAU * (k + 1) / n / 2
            up("losas", [(r * math.cos(t), 0.12, r * math.sin(t)) for r, t in ((r0, a), (r1, a), (r1, b), (r0, b))], np.array(c) * R.uniform(0.94, 1.03))
    for k in range(n):
        a = TAU * (k + 0.5) / n
        for s, c in ((0.95, LOZ), (0.62, MARBLE_L), (0.34, OCHRE)):
            P = [(9.95 + s, a), (9.95, a + s / 9.95), (9.95 - s, a), (9.95, a - s / 9.95)]
            up("losas", [(r * math.cos(t), 0.15 + (1 - s) * 0.03, r * math.sin(t)) for r, t in P], c)
        up("losas", [(r * math.cos(t), 0.15, r * math.sin(t)) for r, t in ((8.75, a - 0.137), (11.15, a - 0.135), (11.15, a - 0.127), (8.75, a - 0.125))], LOZ)
    n = 40
    P = [(12.6 * math.cos(TAU * k / n), 12.6 * math.sin(TAU * k / n)) for k in range(n + 1)]
    for a, b in zip(P, P[1:]):
        with A.side(b, a):
            L = math.hypot(a[0] - b[0], a[1] - b[1]) / 2
            bx("hierro", -L - 0.04, -L + 0.04, 0, 1.05, -0.04, 0.04, IRON, "xXzZY")
            bx("hierro", -L, L, 0.95, 1.02, -0.025, 0.025, IRON, "zZY")
            bx("hierro", -L, L, 0.5, 0.55, -0.02, 0.02, IRON, "zZY")


# ── Cathedral ───────────────────────────────────────────────────────────────
CX = -31.1                                                     # axis of the nave
XA0, XA1, XN0, XN1 = -49.2, -12.8, -39.5, -22.7                 # outer walls of the aisles, walls of the nave
ZE, ZF = 34.1, 121.6                                           # east wall, wall of the façade behind its loggias
TX0, TX1, TZ0, TZ1, TN0, TN1 = -63.5, 1.2, 45.0, 69.9, 52.3, 63.9   # transept: ends, outer walls, walls of its nave
TZC = 58.1
DOME = (-31.4, 58.3, 6.8, 9.3)                                 # centre and semi-axes of the drum
Y0, Y1, YA, YR, YC, YG = 0.25, 11.4, 17.8, 22.6, 28.7, 33.9      # platform, 1st cornice, eaves of the aisles, top of their roofs, eaves and ridge of the nave
YTC, YTG = 27.4, 31.4                                          # the same for the arms of the transept
CORN = [(0.0, -0.45), (0.12, -0.4), (0.12, -0.25), (0.42, -0.05), (0.5, 0.12), (0.5, 0.2), (-0.35, 0.24)]
CORN_C = [MARBLE_SH, LOZ * 1.25, MARBLE_SH, MARBLE_L, MARBLE_L, MARBLE_D]


def corn(us, y, w=0.0, k=1.0, ends=False):
    bays([(p * k if p > 0 else p, y + q * k) for p, q in CORN], CORN_C, us, w, ends=ends)


def order1(L, nb, items, round_=False, us=None, start=0.0, ends=True):
    """The tall blind arcade of the ground storey: L long, nb bays, items = what each bay holds (w window, l lozenge, r rosette,
    d door, b walled patch of brown stone)."""
    us = us or [start, start + L]
    B = L / nb
    D_ = 0.38
    bays([(D_ + 0.25, -2.0), (D_ + 0.25, 0.75), (D_, 0.95), (-0.05, 0.96)], [MARBLE_D, MARBLE_L, MARBLE_L], us, ends=ends)
    striped(us, 0.9, Y1 - 0.4, 0.0, 1.3, 0.28)
    rad = B / 2 - 0.42
    ys = min(8.9, Y1 - 0.75 - rad)
    for i in range(nb):
        u = start + (i + 0.5) * B
        arches([(u, rad, B / 2)], ys, Y1 - 0.4, 0.0, D_, MARBLE, 6, 0.22)
        it = items[i % len(items)]
        if it != "w":
            (rosette(u, 0.0, ys + rad * 0.3, 0.55) if it == "r" else loz(u, 0.0, ys + rad * 0.25, min(1.7, rad * 1.45)))
        if it == "w":
            window(u, 0.0, ys - 2.1, ys + 0.6, 0.95)
        elif it == "d":
            window(u, 0.0, 0.5, 5.4, 1.6, 0.3, 0.14)
        elif it == "b":
            for a in range(4):
                for b_ in range(5):
                    if R.random() < 0.8:
                        rect("marmol", u - rad + a * rad / 2, u - rad + (a + 1) * rad / 2, 1.0 + b_ * 0.95, 1.95 + b_ * 0.95, BROWN * R.uniform(0.86, 1.12), 0.03)
    for i in range(nb + 1):
        u = start + i * B
        if round_:
            if i < nb or ends:
                col(u, D_ - 0.05, 0.95, ys, 0.4, seg=8, cap_h=1.0)
        else:
            h = 0.42 if 0 < i < nb else 0.8
            uu = min(max(u, start + h), start + L - h) if ends else u
            bx("marmol", uu - h, uu + h, 0.9, ys - 0.75, 0, D_, MARBLE_L * 0.97, "xXZ")
            bx("marmol", uu - h - 0.12, uu + h + 0.12, ys - 0.75, ys, 0, D_ + 0.12, MARBLE_L, "xXZy")
            if h > 0.5:
                rect("marmol", uu - h, uu + h, ys, Y1 - 0.4, MARBLE, D_ + 0.02)
    corn(us, Y1, D_, 1.0, ends)


def order2(L, nb, items, us=None, start=0.0, y0=Y1, y1=YA, ends=True, wd=0.8, arch=False):
    """The upper order: slim pilasters under a straight cornice, windows between inlaid lozenges and rosettes."""
    us = us or [start, start + L]
    B = L / nb
    striped(us, y0 + 0.1, y1 - 0.4, 0.0, 1.15, 0.3)
    for i in range(nb):
        u = start + (i + 0.5) * B
        it = items[i % len(items)]
        ym = y1 - 1.35
        if it == "w":
            slit(u, 0.0, y1 - 3.9, y1 - 0.75, wd)
        elif it == "a":
            window(u, 0.0, y0 + 1.1, y1 - 1.0, wd)
        elif it == "l":
            loz(u, 0.0, ym, min(1.25, B * 0.62))
        elif it == "r":
            rosette(u, 0.0, ym, min(0.6, B * 0.3))
        if arch:
            arches([(u, B / 2 - 0.24, B / 2)], y1 - 0.45 - B / 2 + 0.1, y1 - 0.4, 0.0, 0.24, MARBLE, 5, 0.14)
    for i in range(nb + 1):
        u = start + i * B
        h = 0.2 if 0 < i < nb else 0.5
        uu = min(max(u, start + h), start + L - h) if ends else u
        yt = y1 - 0.4 if not arch else y1 - 0.35 - B / 2
        bx("marmol", uu - h, uu + h, y0 + 0.2, yt, 0, 0.24, MARBLE_L, "xXZ")
        bx("marmol", uu - h - 0.08, uu + h + 0.08, yt - 0.42, yt, 0, 0.33, MARBLE_L, "xXZy")
    corn(us, y1, 0.24, 0.9, ends)


def on(a, b, fn):
    """fn(L) on the wall from a to b (seen from outside, a on the left), u from 0 to L."""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    with A.side(a, b), at(0, -L / 2):
        fn(L)


def core(x0, x1, z0, z1, y0, y1, faces, c=MARBLE):
    """The plain walls behind the ornament where nothing is drawn."""
    bx("marmol", x0, x1, y0, y1, z0, z1, c, faces)


def cathedral_body():
    plat = DATA["platform"]
    P = plat if ring_area(plat) > 0 else plat[::-1]
    for d, ya, yb in ((0.0, -0.6, 0.12), (-0.5, 0.12, Y0)):
        A.mould("losas", grow(P, d), [(0, ya), (0, yb)], STEP)
    deck("losas", grow(P, 0.0), 0.12, STEP)
    deck("losas", grow(P, -0.5), Y0, STEP)
    I = 0.6                                                    # the ornament stands on walls drawn in by I: nothing sticks out of the plan
    south = ["l", "w", "l", "w", "b", "w", "b", "w", "b", "w", "b", "w", "l", "d"]
    up2 = ["w", "l", "w", "r"]
    # nave: aisles
    for x, s in ((XA1 - I, 1), (XA0 + I, -1)):
        a, b = (x, ZF), (x, TZ1 - I)
        items = south if s > 0 else south[::-1]
        ab = (a, b) if s > 0 else (b, a)
        on(*ab, lambda L: (order1(L, 14, items), order2(L, 28, up2)))
        xc = XN1 if s > 0 else XN0
        ab = ((xc, ZF), (xc, TN1)) if s > 0 else ((xc, TN1), (xc, ZF))
        on(*ab, lambda L: order2(L, 18, ["w", "l"] if s > 0 else ["l", "w"], y0=YR - 0.6, y1=YC, wd=0.75, arch=True))
        # choir
        ab = ((x, TZ0 + I), (x, ZE + I)) if s > 0 else ((x, ZE + I), (x, TZ0 + I))
        on(*ab, lambda L: (order1(L, 3, ["l", "w", "l"]), order2(L, 5, ["l", "w", "a", "r", "l"])))
        ab = ((xc, TN0), (xc, ZE + I)) if s > 0 else ((xc, ZE + I), (xc, TN0))
        on(*ab, lambda L: order2(L, 5, ["l", "w", "l", "w", "l"], y0=YR - 0.6, y1=YC, wd=0.8, arch=True))
        # arms of the transept: long sides
        xe = TX1 - I if s > 0 else TX0 + I
        for z, q, zc in ((TZ1 - I, 1, TN1), (TZ0 + I, -1, TN0)):
            ab = ((min(x, xe), z), (max(x, xe), z))
            ab = ab if q > 0 else ab[::-1]
            on(*ab, lambda L: (order1(L, 5, ["l", "w", "l", "d", "l"] if q > 0 else ["l", "l", "w", "l", "l"]), order2(L, 9, ["l", "w", "r", "w", "l"])))
            xx = sorted((xc, xe))
            ab = ((xx[0], zc), (xx[1], zc))
            ab = ab if q > 0 else ab[::-1]
            on(*ab, lambda L: order2(L, 9, ["l", "w", "r", "w"], y0=YR - 0.6, y1=YTC, wd=0.85))
        # end of the arm: two orders on both sides of the apse, the front of the nave with its gable
        ab = ((xe, TZ1 - I), (xe, TZ0 + I)) if s > 0 else ((xe, TZ0 + I), (xe, TZ1 - I))

        def front(L):
            for u0 in (0.0, L - 7.0):
                order1(7.0, 2, ["l", "l"], start=u0)
                order2(7.0, 3, ["l", "w", "r"], start=u0)
            for y in (0.9,):
                rect("marmol", 7.0, L - 7.0, y, YA, MARBLE, 0.0)
            h = L / 2
            for q in (-1, 1):                                   # the slopes of the aisle roofs against the nave
                u0, u1 = h + q * h, h + q * (TN1 - TN0) / 2
                flat("marmol", [(u0, YA), (u1, YA), (u1, YR)], MARBLE, 0.05)
                coping((u0, YA + 0.1), (u1, YR + 0.2), 0.0)
            w = (TN1 - TN0) / 2
            rect("marmol", h - w, h + w, YA, YR - 0.4, MARBLE, 0.02)
            order2(2 * w, 3, ["l", "x", "l"], start=h - w, y0=YR - 0.6, y1=YTC, arch=True)
            window(h, 0.0, YR + 0.5, YTC - 1.2, 1.5, two=True)
            gable(h, w, YTC, YTG)
        on(*ab, front)
        k = TX1 - I if s > 0 else TX0 + I
        apse(k - s * 0.6, TZC, 5.9, 0.0 if s > 0 else math.pi, 5, 10.2, 18.9, 21.4, False)
    # east wall with the great apse
    def east(L):
        for u0 in (0.0, L - 9.2):
            order1(9.2, 2, ["l", "l"], start=u0)
            order2(9.2, 4, ["l", "w", "w", "l"], start=u0)
        rect("marmol", 9.2, L - 9.2, 0.5, 22.0, MARBLE, 0.0)
        h, w = L / 2, (XN1 - XN0) / 2
        for q in (-1, 1):
            u0, u1 = h + q * h, h + q * w
            flat("marmol", [(u0, YA), (u1, YA), (u1, YR)], MARBLE, 0.05)
            coping((u0, YA + 0.1), (u1, YR + 0.2), 0.0)
        striped([h - w, h + w], 21.0, YC - 0.3, 0.02, 1.2, 0.3)
        corn([h - w, h + w], YC, 0.24, 0.9, True)
        gable(h, w, YC, YG)
    on((XA1 - I, ZE + I), (XA0 + I, ZE + I), east)
    apse(CX, 31.9, 8.25, -math.pi / 2, 7, Y1, 21.6, 26.4, True)
    for s in (-1, 1):                                          # the bay between the apse and the east wall
        with at(90 * s, CX + s * 8.25, 33.3):
            striped([-1.6, 1.6], -1.0, 21.6, 0.0, 1.3, 0.28)
    # roofs
    e = 0.55
    for s in (-1, 1):
        xo, xi = (XA1, XN1) if s > 0 else (XA0, XN0)
        yo = YA + 0.12
        for z0, z1 in ((ZF, TZ1 - 3.4), (TZ0 + 3.4, ZE)):
            sheets([(xo + 0.1 * s, yo, z0), (xo + 0.1 * s, yo, z1), (xi, YR, z1), (xi, YR, z0)])
        sheets([(CX + s * 8.95, YC + 0.12, ZF), (CX + s * 8.95, YC + 0.12, ZE - 0.1), (CX, YG, ZE - 0.1), (CX, YG, ZF)])
        xe = (TX1 if s > 0 else TX0)
        for z, zi, q in ((TZ1, TN1, 1), (TZ0, TN0, -1)):
            sheets([(xe, yo, z + 0.1 * q), (xo - 3.6 * s, yo, z + 0.1 * q), (xi, YR, zi), (xe, YR, zi)])
        for q in (-1, 1):
            sheets([(xe, YTC + 0.12, TZC + q * 6.3), (CX, YTC + 0.12, TZC + q * 6.3), (CX, YTG, TZC), (xe, YTG, TZC)])
        knobs((xe, YTG, TZC), (CX + s * 9, YTG, TZC))
        statue(xe - 0.3 * s, YTG + 0.1, TZC, 1.5, 90 * s)
    knobs((CX, YG, ZF - 1), (CX, YG, TZ1))
    knobs((CX, YG, TZ0 + 2), (CX, YG, ZE + 1))
    limb("hierro", (CX, YG, ZE + 0.3), (CX, YG + 3.0, ZE + 0.3), 0.07, 0.05, IRON, 4)
    bx("hierro", CX - 0.55, CX + 0.55, YG + 2.2, YG + 2.32, ZE + 0.24, ZE + 0.36, IRON)
    # canopy of the Porta di San Ranieri, in the corner of the choir and the south arm
    x, z = XA1 - I + 0.35, TZ0 + I - 0.35
    rect_ = [(x, z - 7.2), (x, z), (x + 4.6, z), (x + 4.6, z - 7.2)]
    sheets([(x + 4.6, 5.9, z), (x + 4.6, 5.9, z - 7.2), (x, 8.0, z - 6.2), (x, 8.0, z)], LEAD_D, 0.9, 2)
    up("lead", [(x, 5.9, z - 7.2), (x + 4.6, 5.9, z - 7.2), (x, 8.0, z - 6.2)], LEAD_D)
    add("madera", [(a, 5.75, b) for a, b in rect_], WOOD, (0, -1, 0))
    with at(180, x + 2.3, z - 7.2):
        bx("madera", -2.3, 2.3, 5.55, 5.95, -0.15, 0.0, WOOD)
    with at(90, x + 4.6, z - 3.6):
        bx("madera", -3.6, 3.6, 5.55, 5.95, -0.15, 0.0, WOOD)
    for b in (z - 7.0,):
        limb("madera", (x + 4.4, 5.6, b), (x + 0.1, 3.4, b), 0.12, 0.12, WOOD, 4)


def coping(a, b, w, h=0.42, out=0.42, mat="marmol", crock=False):
    """A sloping cornice along a gable from a to b (u, y)."""
    P = [a, b, (b[0], b[1] + h), (a[0], a[1] + h)]
    A.slab(mat, P, w - 0.25, w + out, MARBLE_L, back=False)
    A.slab(mat, [(u, y - 0.22) for u, y in P[:2]] + [P[1], P[0]], w, w + out * 0.55, LOZ * 1.3, back=False)
    if crock:
        n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.62)
        for i in range(n):
            t = (i + 0.5) / n
            u, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t + h
            bx(mat, u - 0.13, u + 0.13, y - 0.05, y + 0.26, w + out - 0.3, w + out, MARBLE_L, "xXzZY")


def gable(u, w, y0, y1):
    """A plain Pisan gable: three sunk arches with two round eyes and a lozenge."""
    flat("marmol", [(u - w, y0), (u + w, y0), (u, y1)], MARBLE, 0.05)
    for q in (-1, 1):
        coping((u + q * (w + 0.4), y0 - 0.05), (u, y1 - 0.05), 0.05)
        disc("glass", u + q * 1.35, y0 + 1.45, 0.42, DARK, 0.08, 10)
        A.ring("marmol", u + q * 1.35, y0 + 1.45, 0.42, 0.62, MARBLE_L, 0.12, 10)
        loz(u + q * 3.6, 0.05, y0 + 0.95, 0.8)
    loz(u, 0.05, y0 + 2.5, 1.0)


def apse(cx, cz, r, a0, nb, y1, y2, y3, big):
    """A half-round apse with its blind arcade, the upper arcade (free columns on the great one) and its conical roof."""
    half = r * math.pi / 2
    B = 2 * half / nb
    n = nb * 4
    U = lin(-half, half, n)

    def body():
        bays([(0.55, -2.0), (0.55, 0.75), (0.35, 0.95), (-0.05, 0.96)], [MARBLE_D, MARBLE_L], U)
        striped(U, 0.9, y1 - 0.4, 0.0, 1.3, 0.28)
        rad = B / 2 - 0.4
        ys = y1 - 0.75 - rad
        for i in range(nb):
            u = -half + (i + 0.5) * B
            arches([(u, rad, B / 2)], ys, y1 - 0.4, 0.0, 0.3, MARBLE, 6, 0.2)
            if i % 2 == 1:
                window(u, 0.0, ys - 2.6, ys + 0.3, 0.95)
            else:
                loz(u, 0.0, ys + rad * 0.2, 1.4)
        for i in range(nb + 1):
            col(-half + i * B, 0.25, 0.95, ys, 0.4, seg=8, cap_h=1.0)
        corn(U, y1, 0.3)
        if big:
            m = 14
            b = 2 * half / m
            V = lin(-half, half, 28)
            for ya, yb, w in ((y1 + 0.2, 17.4, -1.0), (17.9, y2, -1.0)):
                striped(V, ya, yb, w, 1.1, 0.25, MARBLE_SH)
                for i in range(1, m):
                    col(-half + i * b, 0.0, ya, yb - (1.45 if ya < 15 else 0.5), 0.2, cap_h=0.6)
                if ya < 15:
                    for i in range(m):
                        arches([(-half + (i + 0.5) * b, b / 2 - 0.2, b / 2)], yb - 1.45, yb - 0.35, -0.3, 0.26, MARBLE, 5)
                    for i in (2, 4, 6, 7, 9, 11):
                        rect("glass", -half + (i + 0.5) * b - 0.5, -half + (i + 0.5) * b + 0.5, ya + 0.9, ya + 4.0, DARK, w + 0.04)
                    corn(V, yb, 0.26, 0.9)
                    for u0, u1 in zip(V, V[1:]):
                        add("marmol", [(u0, yb - 0.4, w), (u1, yb - 0.4, w), (u1, yb - 0.4, 0.2), (u0, yb - 0.4, 0.2)], MARBLE_SH, (0, -1, 0))
                else:
                    bays([(0.26, yb - 0.5), (0.26, yb - 0.1), (0.7, yb + 0.12), (0.7, yb + 0.2)], [MARBLE, MARBLE_SH, MARBLE_L], V)
                    for u0, u1 in zip(V, V[1:]):
                        add("madera", [(u0, yb - 0.5, w), (u1, yb - 0.5, w), (u1, yb - 0.5, 0.26), (u0, yb - 0.5, 0.26)], WOOD, (0, -1, 0))
        else:
            striped(U, y1 + 0.1, y1 + 2.3, 0.0, 2.2, 0.0)
            for i in range(nb * 2):
                loz(-half + (i + 0.5) * B / 2, 0.0, y1 + 1.25, 1.35)
            corn(U, y1 + 2.5, 0.12, 0.8)
            striped(U, y1 + 2.7, y2 - 0.4, 0.0, 1.1, 0.26)
            ys = y2 - 0.65 - rad
            for i in range(nb):
                u = -half + (i + 0.5) * B
                arches([(u, rad, B / 2)], ys, y2 - 0.4, 0.0, 0.26, MARBLE, 6, 0.18)
                (window(u, 0.0, y1 + 3.6, ys + 0.5, 0.95) if i % 2 == 0 else loz(u, 0.0, ys + 0.2, 1.2))
            for i in range(nb + 1):
                col(-half + i * B, 0.2, y1 + 2.7, ys, 0.3, seg=6, cap_h=0.8)
            corn(U, y2, 0.26, 0.9)
        W = 0.75
        for i in range(n):
            for s, t in ((0, 0.45), (0.45, 1)):
                f = lambda q: (y2 + 0.22 + (y3 - y2 - 0.2) * q, W - (r + W) * q)          # noqa: E731,B023
                (ya, wa), (yb, wb) = f(s), f(t)
                add("lead", [(U[i], ya, wa), (U[i + 1], ya, wa), (U[i + 1], yb, wb), (U[i], yb, wb)], LEAD * R.uniform(0.82, 1.12), (0, 1, 0.4))
    circ(body, r, cx, cz, a0)


def dome():
    dx, dz, ax, az = DOME
    r = 8.0
    n = 40
    U = lin(0, TAU * r, n)

    def drum():
        striped(U, 24.0, 32.4, 0.0, 1.2, 0.26)
        b = TAU * r / 8
        for i in range(8):                                     # the big blind arches of the drum
            u = (i + 0.5) * b
            arches([(u, 2.5, b / 2)], 29.4, 32.4, 0.0, 0.3, MARBLE, 8, 0.25)
            flat("marmol", [(u + 2.5 * math.cos(t), 29.4 + 2.5 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], OCHRE, 0.05)
            window(u, 0.05, 29.5, 31.3, 0.8)
        corn(U, 32.7, 0.3)
        m = 32
        b = TAU * r / m
        ys, yt = 35.6, 36.8
        striped(U, 32.7, 37.0, -0.55, 4.3, 0.0, OCHRE * 1.05)
        for i in range(m):                                     # the late Gothic gallery
            u = i * b
            col(u, 0.55, 32.9, ys, 0.13, seg=5, cap_h=0.45)
            arches([(u + b / 2, b / 2 - 0.13, b / 2)], ys, yt, 0.36, 0.68, MARBLE_L, 4)
            A.slab("marmol", [(u + b / 2 - 0.6, yt), (u + b / 2 + 0.6, yt), (u + b / 2, yt + 1.15)], 0.42, 0.6, MARBLE_L)
            bx("marmol", u - 0.12, u + 0.12, yt - 0.2, yt + 0.9, 0.4, 0.68, MARBLE_L, "xXzZ")
            fan4("marmol", u, 0.54, yt + 0.9, 0.17, 0.75, MARBLE_L)
        bays([(0.68, yt), (0.8, yt + 0.12), (-0.5, yt + 0.15)], MARBLE_L, U)
        bays([(-0.4, yt), (0.4, yt + 0.01)], MARBLE_SH, U)
        k = np.linspace(0, math.pi / 2 * 0.88, 9)
        prof = [(-0.35 - (r - 0.35) * (1 - math.cos(t)), 37.0 + 7.9 * math.sin(t)) for t in k]
        V = lin(0, TAU * r, 48)
        for i in range(48):
            j0 = R.integers(0, 3)
            for j, ((wa, ya), (wb, yb)) in enumerate(zip(prof, prof[1:])):
                q = LEAD * (1.04 if (i + (j + j0) // 3) % 2 else 0.9) * R.uniform(0.93, 1.06)
                add("lead", [(V[i], ya, wa), (V[i + 1], ya, wa), (V[i + 1], yb, wb), (V[i], yb, wb)], q, (0, 0.5, 1))
    circ(drum, r, dx, dz, 0.0, ax, az)
    y = 44.5
    lat("lead", [(1.5, y), (1.25, y + 0.35), (0.95, y + 0.6), (0.95, y + 1.0), (1.25, y + 1.25), (1.42, y + 1.9), (1.2, y + 2.55), (0.6, y + 2.95), (0, y + 3.05)], LEAD * 0.95, 14, dx, dz)
    A.ball("gilt", dx, y + 3.4, dz, 0.42, GOLD, 8)
    limb("hierro", (dx, y + 3.7, dz), (dx, y + 5.4, dz), 0.05, 0.04, IRON, 4)
    for h, s in ((4.6, 0.5), (5.0, 0.3)):
        bx("hierro", dx - 0.04, dx + 0.04, y + h, y + h + 0.08, dz - s, dz + s, IRON)


def fan4(mat, u, w, y, s, h, c):
    P = [(u - s, y, w - s), (u + s, y, w - s), (u + s, y, w + s), (u - s, y, w + s)]
    for a, b in zip(P, P[1:] + P[:1]):
        m = ((a[0] + b[0]) / 2 - u, 0.3, (a[2] + b[2]) / 2 - w)
        add(mat, [a, b, (u, y + h, w)], c, m)


def facade():
    """Rainaldo's front: seven blind arches, three doors and four tiers of open loggias under the slopes of the roofs."""
    x0, x1 = XA0 + 0.2, XA1 - 0.2
    L = x1 - x0
    h = L / 2
    F = 1.35                                                   # the ground storey and the columns stand F in front of the wall
    wn = 8.4                                                   # half width of the nave

    def front(_):
        us = [0, L]
        with at(0, 0, F):
            bays([(0.75, -2.0), (0.75, 0.55), (0.45, 0.8), (-0.05, 0.81)], [MARBLE_D, MARBLE_L], us, ends=True)
            striped(us, 0.6, Y1 - 0.4, 0.0, 1.55, 0.2)
            hb = np.array([2.55, 2.35, 2.2, 2.9, 2.2, 2.35, 2.55]); hb *= (L - 1.8) / 2 / hb.sum()
            u = 0.9
            for i in range(7):
                c = u + hb[i]; r_ = hb[i] - 0.42
                ys = 8.35 if i == 3 else 8.0
                arches([(c, r_, hb[i])], ys, Y1 - 0.4, 0.0, 0.4, MARBLE, 8, 0.28)
                if i in (1, 3, 5):
                    w, hh = (3.5, 6.9) if i == 3 else (2.75, 5.0)
                    rect("bronce", c - w / 2, c + w / 2, 0.6, hh, DOOR, 0.05)
                    for a in range(2):
                        for b in range(4 if i != 3 else 5):
                            n_ = 4 if i != 3 else 5
                            ya, dy = 0.8 + b * (hh - 0.4) / n_, (hh - 0.4) / n_ - 0.18
                            ua = c + (a - 0.5) * w / 2
                            bx("bronce", ua - w * 0.2, ua + w * 0.2, ya, ya + dy, 0.05, 0.12, DOOR * 1.35, "xXZY")
                    for q in (-1, 1):
                        bx("marmol", *sorted((c + q * w / 2, c + q * (w / 2 + 0.42))), 0.6, hh, 0, 0.3, MARBLE_L, "xXZ")
                    bx("marmol", c - w / 2 - 0.6, c + w / 2 + 0.6, hh, hh + 0.6, 0, 0.42, MARBLE_L, "xXZYy")
                    rr = w / 2 + 0.1
                    P = [(c + rr * math.cos(t), hh + 0.7 + rr * math.sin(t)) for t in np.linspace(0, math.pi, 11)]
                    flat("marmol", P, (0.32, 0.30, 0.30), 0.06)
                    for q, cc in ((0, (0.62, 0.30, 0.22)), (-0.32, (0.24, 0.34, 0.52)), (0.32, (0.30, 0.42, 0.30))):   # the mosaic saints
                        A.prism("marmol", 0.16, 0.1, hh + 0.75, hh + 0.7 + rr * 0.68, cc, 5, c + q * rr, 0.1)
                        disc("gilt", c + q * rr, hh + 0.7 + rr * 0.72, 0.2, GOLD, 0.24, 8)
                    A.strip("marmol", P, [(c + (rr + 0.45) * math.cos(t), hh + 0.7 + (rr + 0.45) * math.sin(t)) for t in np.linspace(0, math.pi, 11)], MARBLE_L, 0.2)
                    if i != 3:
                        rosette(c, 0.0, 9.55, 0.62)
                else:
                    loz(c, 0.0, 8.75, 2.1)
                    for (ya, yb, k) in ((2.6, 3.9, 0), (4.6, 5.9, 1), (6.3, 6.9, 2)):    # panels of inlay
                        for q in (-1, 1):
                            cc = [np.array(BAND) * 1.2, (0.80, 0.755, 0.70), MARBLE_L][(k + i + (q > 0)) % 3]
                            rect("marmol", *sorted((c + q * 0.15, c + q * r_ * 0.86)), ya, yb, cc, 0.03)
                u += 2 * hb[i]
                if i < 6:
                    col(u, 0.42, 0.6, 8.0, 0.44, MARBLE_L * (0.94 if i in (2, 3) else 1), 10, 1.1)
            for a, b in ((0, 0.9), (L - 0.9, L)):
                bx("marmol", a, b, 0.6, Y1 - 0.4, 0, 0.42, MARBLE_L * 0.98, "xXZ")
                bx("marmol", a - 0.05, b + 0.05, 7.5, 8.0, 0, 0.55, MARBLE_L, "xXZYy")
            corn(us, Y1, 0.42, 1.0, True)
        up("marmol", [(0, Y1 + 0.22, 0), (L, Y1 + 0.22, 0), (L, Y1 + 0.22, F + 0.5), (0, Y1 + 0.22, F + 0.5)], MARBLE_D)
        slope = lambda t: 17.75 + (22.7 - 17.75) * min(1.0, (min(t, L - t) - 0.2) / (h - wn - 0.2))     # noqa: E731
        ridge = lambda t: YC + 0.45 + (YG + 0.3 - YC - 0.45) * (1 - abs(t - h) / wn)                                  # noqa: E731
        # 1st tier: 19 arches between two corner piers
        striped(us, Y1 + 0.2, 17.5, 0.0, 0.95, 0.26, MARBLE_SH, np.array(BAND) * 0.95)
        for a, b in ((0, 1.5), (L - 1.5, L)):
            y = Y1 + 0.2
            while y < 17.3:
                bx("marmol", a, b, y, min(y + 0.75, 17.3), 0, F + 0.2, MARBLE, "xXZ")
                if y + 0.75 < 17.3:
                    bx("marmol", a, b, y + 0.75, min(y + 1.0, 17.3), 0, F + 0.2, BAND, "xXZ")
                y += 1.0
        tier(1.5, L - 1.5, 19, Y1 + 0.25, lambda t: 17.3, F, "f")
        shelf(0, L, 17.3, F)
        # 2nd tier, under the slopes of the aisle roofs
        nb = 19
        b = (L - 3.0) / nb
        striped(lin(0, L, 40), 17.7, 22.4, 0.0, 0.95, 0.26, MARBLE_SH, np.array(BAND) * 0.95, top=slope)
        tier(1.5, L - 1.5, nb, 17.75, lambda t: slope(t) - 0.3, F, "s")
        for q in (-1, 1):
            coping((h + q * (h + 0.35), 17.6), (h + q * wn, 22.55), F - 0.1, crock=True)
            up("marmol", [(h + q * (h + 0.2), 17.75, 0), (h + q * wn, 22.9, 0), (h + q * wn, 22.9, F), (h + q * (h + 0.2), 17.75, F)], MARBLE_D)
        # 3rd tier: the front of the nave
        with at(0, h):
            shelf(-wn, wn, 22.45, F)
            striped([-wn, wn], 22.6, YC, 0.0, 0.95, 0.26, MARBLE_SH, np.array(BAND) * 0.95)
            tier(-wn + 0.1, wn - 0.1, 8, 22.95, lambda t: YC - 0.3, F, "f")
            shelf(-wn, wn, YC - 0.3, F)
            V = lin(-wn, wn, 8)
            striped(V, YC, YG, 0.0, 0.95, 0.26, MARBLE_SH, np.array(BAND) * 0.95, top=lambda t: ridge(t + h))
            tier(-wn + 0.1, wn - 0.1, 8, YC + 0.2, lambda t: ridge(t + h) - 0.3, F, "g")
            for q in (-1, 1):
                coping((q * (wn + 0.45), YC + 0.2), (0, YG + 0.15), F - 0.1, crock=True)
                with at(90 * q, q * wn):                       # the returns of the front
                    ((lambda a: striped(a, 22.4, YC, 0.0, 0.95, 0.26))([0 - (F if q > 0 else 0), 0 if q > 0 else F]))
                sheets([(q * (wn + 0.3), YC + 0.35, -0.2), (q * (wn + 0.3), YC + 0.35, F), (0, YG + 0.35, F), (0, YG + 0.35, -0.2)][::1], LEAD_D, 0.8, 2)
        for q in (0, 1):
            with at(90 * (1 if q else -1), L * q):
                a = [-F, 0] if q else [0, F]
                striped(a, -1.0, Y1 - 0.2, 0.0, 1.3, 0.28)
    with A.side((x0, ZF), (x1, ZF)), at(0, -h):
        front(L)
    z = ZF + F + 0.1
    statue(CX, YG + 0.4, z, 2.3, c=np.array((0.86, 0.76, 0.52)), base=0.7)
    for x, y, a in ((x0 + 0.6, 17.9, 0), (x1 - 0.6, 17.9, 0), (CX - wn + 0.2, YC + 0.5, 0), (CX + wn - 0.2, YC + 0.5, 0)):
        statue(x, y, z - 0.4, 1.75, a)


def shelf(a, b, y, F):
    """The inlaid cornice between two loggias and the floor of the upper one."""
    bays([(F + 0.2, y), (F + 0.28, y + 0.08), (F + 0.28, y + 0.2), (F + 0.55, y + 0.34), (F + 0.55, y + 0.44), (0, y + 0.46)],
         [LOZ, MARBLE_L, MARBLE_SH, MARBLE_L, MARBLE_D], [a, b], ends=True)
    add("marmol", [(a, y, 0), (b, y, 0), (b, y, F + 0.2), (a, y, F + 0.2)], MARBLE_SH, (0, -1, 0))


def tier(u0, u1, nb, y0, top, F, kind):
    """A loggia: free columns and round arches in front of the wall; top(u) = lower edge of its cornice."""
    b = (u1 - u0) / nb
    r = b / 2 - 0.17
    T = [min(top(u0 + i * b + 0.05), top(u0 + (i + 1) * b - 0.05)) for i in range(nb)]        # lower end of the slope over each bay
    ys = [t - r - 0.22 for t in T]
    for i in range(nb):
        u = u0 + (i + 0.5) * b
        if ys[i] < y0 + 0.35:
            flat("marmol", [(u - b / 2, y0), (u + b / 2, y0), (u + b / 2, top(u + b / 2)), (u - b / 2, top(u - b / 2))], MARBLE, F + 0.15)
            continue
        arches([(u, r, b / 2)], ys[i], None, F - 0.2, F + 0.18, MARBLE, 6, 0.13, top=top)
        k = {"f": i in (0, 4, 7, 9, 11, 14, 18) if nb > 10 else i in (1, 2, 3, 4, 5, 6), "s": i in (4, 7, 9, 11, 14), "g": i in (3, 4)}[kind]
        if k and ys[i] - y0 > 1.2:
            two = kind != "g" and i in (7, 9, 11)
            window(u, 0.0, max(y0 + 0.4, ys[i] - 2.3), ys[i] + 0.1, 0.95 if two else 0.65, 0.1, two=two)
    for i in range(nb + 1):
        u = u0 + i * b
        near = [ys[j] for j in (i - 1, i) if 0 <= j < nb and ys[j] >= y0 + 0.35]
        if near:
            col(u, F, y0, min(near), 0.17, MARBLE_L * R.uniform(0.93, 1.02), 6, 0.5)
            if len(near) == 2 and abs(near[0] - near[1]) > 0.02:
                bx("marmol", u - 0.17, u + 0.17, min(near), max(near), F - 0.2, F + 0.18, MARBLE, "xX")


# ── Baptistery ───────────────────────────────────────────────────────────────
BX, BZ = -28.35, 196.45
AE = -math.pi / 2                                              # the main door looks at the cathedral


def lead_side(t):
    """True where the dome is clad in lead (bearings 37°–187°, the side facing the cathedral)."""
    b = (HEADING - math.degrees(math.atan2(math.cos(t), math.sin(t)))) % 360
    return 37.0 <= b <= 187.0


def baptistery():
    for r, y0, y1 in ((20.0, -2.0, 0.15), (19.3, 0.15, 0.3), (18.6, 0.3, 0.45)):
        A.prism("losas", r, r, y0, y1, STEP, 60, BX, BZ)
    r1 = 17.0
    B = TAU * r1 / 20

    def ground():
        U = lin(-B / 2, 19.5 * B, 80)
        bays([(0.45, 0.0), (0.45, 1.0), (0.2, 1.25), (-0.05, 1.26)], [MARBLE_D, MARBLE_L], U)
        striped(U, 1.1, 12.7, 0.0, 1.45, 0.24)
        rad = B / 2 - 0.42
        ys = 9.7
        for i in range(20):
            u = i * B
            arches([(u, rad, B / 2)], ys, 12.75, 0.0, 0.42, MARBLE, 8, 0.26)
            col(u + B / 2, 0.34, 1.0, ys, 0.44, seg=8, cap_h=1.1)
            if i % 5 == 0:                                     # the four portals
                m = i == 0
                w, hh = (3.0, 6.3) if m else (2.3, 5.4)
                rect("madera", u - w / 2, u + w / 2, 0.45, hh, WOOD * 0.8, 0.08)
                rect("madera", u - 0.05, u + 0.05, 0.45, hh, WOOD * 0.5, 0.1)
                for q in (-1, 1):
                    bx("marmol", *sorted((u + q * w / 2, u + q * (w / 2 + 0.35))), 0.45, hh, 0, 0.35, MARBLE_L, "xXZ")
                    col(u + q * (w / 2 + 0.62), 0.42, 0.45, hh, 0.2, LOZ * 1.5 if m else MARBLE_L, 6, 0.6)
                bx("marmol", u - rad, u + rad, hh, hh + 0.75, 0, 0.5, MARBLE_L, "xXZYy")
                A.relief("marmol", u - rad + 0.2, u + rad - 0.2, hh + 0.1, hh + 0.65, 0.51, MARBLE_L * 0.97, A.crowd(u - rad + 0.3, u + rad - 0.3, hh + 0.12, hh + 0.62, i, 0.0), 0.08, 0.2) if m else None
                rosette(u, 0.0, ys + 0.7, 0.7)
            else:
                window(u, 0.0, 6.6, 9.6, 0.95, 0.3, 0.16)
        bays([(0.42, 12.75), (0.5, 12.9), (0.5, 13.05), (0.8, 13.3), (0.8, 13.42), (-1.0, 13.45)], [LOZ, MARBLE_L, MARBLE_SH, MARBLE_L, MARBLE_D], U)
    circ(ground, r1, BX, BZ, AE)
    r2, n = 17.0, 60
    b = TAU * r2 / n

    def loggia():
        U = lin(0, n * b, n)
        striped(U, 13.4, 18.3, -1.0, 1.2, 0.25, MARBLE_SH)
        ys, yt = 16.75, 18.2
        for i in range(n):
            u = i * b
            col(u, 0.0, 13.45, ys, 0.19, seg=6, cap_h=0.6)
            arches([(u + b / 2, b / 2 - 0.19, b / 2)], ys, yt, -0.25, 0.27, MARBLE, 5)
            add("marmol", [(u, yt - 0.1, -1.0), (u + b, yt - 0.1, -1.0), (u + b, yt - 0.1, 0.25), (u, yt - 0.1, 0.25)], MARBLE_SH, (0, -1, 0))
            if i % 3 == 0:
                rect("glass", u + b / 2 - 0.4, u + b / 2 + 0.4, 14.2, 16.9, DARK, -0.95)
        bays([(0.27, yt), (0.42, yt + 0.14), (0.42, yt + 0.3), (-1.0, yt + 0.32)], [MARBLE_SH, MARBLE_L, MARBLE_D], U)
        for i in range(30):                                    # 30 gables with their busts, pinnacles between them
            u, y = (2 * i + 1) * b, yt + 0.3
            A.slab("marmol", [(u - 1.45, y), (u + 1.45, y), (u, y + 3.6)], -0.1, 0.2, MARBLE_L)
            flat("marmol", [(u - 0.98, y + 0.3), (u + 0.98, y + 0.3), (u, y + 2.7)], LOZ * 1.1, 0.24)
            A.prism("marmol", 0.26, 0.2, y + 0.3, y + 1.05, MARBLE_L, 5, u, 0.3)
            A.ball("marmol", u, y + 1.28, 0.32, 0.23, MARBLE_L, 5)
            for q in (-1, 1):
                for t in (0.3, 0.62):
                    bx("marmol", u + q * 1.45 * (1 - t) - 0.1, u + q * 1.45 * (1 - t) + 0.1, y + 3.6 * t, y + 3.6 * t + 0.32, -0.06, 0.16, MARBLE_L, "xXzZY")
            fan4("marmol", u, 0.05, y + 3.5, 0.16, 0.7, MARBLE_L)
            v = 2 * i * b
            bx("marmol", v - 0.27, v + 0.27, y, y + 2.2, -0.2, 0.34, MARBLE_L, "xXzZ")
            for q in (-1, 1):
                bx("marmol", v + q * 0.2 - 0.09, v + q * 0.2 + 0.09, y + 2.2, y + 3.9, 0.1, 0.28, MARBLE_L, "xXzZ")
                bx("marmol", v + q * 0.2 - 0.09, v + q * 0.2 + 0.09, y + 2.2, y + 3.9, -0.16, 0.02, MARBLE_L, "xXzZ")
            bx("marmol", v - 0.3, v + 0.3, y + 3.9, y + 4.15, -0.23, 0.37, MARBLE_L, "xXzZYy")
            fan4("marmol", v, 0.07, y + 4.15, 0.26, 2.1, MARBLE_L)
    circ(loggia, r2, BX, BZ, AE)
    r3 = 16.0
    B3 = TAU * r3 / 20

    def upper():
        U = lin(-B3 / 2, 19.5 * B3, 80)
        striped(U, 18.3, 31.3, 0.0, 1.4, 0.26)
        bays([(0.0, 23.2), (0.3, 23.4), (0.3, 23.6), (0.0, 23.75)], MARBLE_L, U)
        for i in range(20):
            u = i * B3
            o = op(u, 1.75, 24.2, 28.3, 0.875)
            flat("glass", A.shape(o, 0, 6), DARK, 0.04)
            band("marmol", o, 0.4, MARBLE_L, 0.3, n=6)
            bx("marmol", u - 0.09, u + 0.09, 24.2, 27.5, 0.04, 0.2, MARBLE_L, "xXZ")
            A.ring("marmol", u, 27.55, 0.2, 0.36, MARBLE_L, 0.2, 8)
            bx("marmol", u - 1.35, u + 1.35, 23.9, 24.2, 0, 0.4, MARBLE_L, "xXZYy")
            for q in (-1, 1):                                  # its gable, breaking the cornice
                A.slab("marmol", [(u + q * 2.15, 28.9), (u + q * 2.15, 29.3), (u, 33.8), (u, 33.1)][::q], 0.1, 0.5, MARBLE_L)
            flat("marmol", [(u - 2.0, 29.1), (u + 2.0, 29.1), (u, 33.2)], MARBLE, 0.2)
            A.ring("marmol", u, 30.4, 0.34, 0.62, LOZ, 0.24, 10)
            fan4("marmol", u, 0.3, 33.6, 0.2, 1.0, MARBLE_L)
            v = u + B3 / 2
            bx("marmol", v - 0.34, v + 0.34, 23.6, 31.4, 0, 0.55, MARBLE_L, "xXZ")
            bx("marmol", v - 0.24, v + 0.24, 31.4, 33.4, 0.05, 0.5, MARBLE_L, "xXzZ")
            fan4("marmol", v, 0.28, 33.4, 0.27, 1.7, MARBLE_L)
        bays([(0.0, 31.3), (0.35, 31.55), (0.35, 31.8), (-0.4, 31.85)], [MARBLE_SH, MARBLE_L, MARBLE_D], U)
    circ(upper, r3, BX, BZ, AE)
    # outer dome: red tiles towards the sea, lead towards the cathedral
    k = np.linspace(0, math.acos(5.6 / 16.2), 10)
    prof = [(16.2 * math.cos(t), 31.8 + 12.6 * math.sin(t)) for t in k]
    N = 72
    cone = [(5.7, prof[-1][1] - 0.35), (4.75, 48.0), (3.95, 51.5)]
    for j in range(N):
        a, b = TAU * j / N, TAU * (j + 1) / N
        ld = lead_side((a + b) / 2)
        for i, ((ra, ya), (rb, yb)) in enumerate(list(zip(prof, prof[1:])) + list(zip(cone, cone[1:]))):
            c = LEAD * (1.0 if (j // 2 + i) % 2 else 0.94) * R.uniform(0.9, 1.05) if ld else TILE * R.uniform(0.85, 1.12)
            add("lead" if ld else "teja", [(BX + r_ * math.cos(t), y, BZ + r_ * math.sin(t)) for r_, y, t in ((ra, ya, a), (ra, ya, b), (rb, yb, b), (rb, yb, a))], c, (math.cos((a + b) / 2), 0.6, math.sin((a + b) / 2)))
    for j in range(12):                                        # twelve ribs with their crockets
        a = TAU * j / 12
        P = [(r_ + 0.1, y) for r_, y in prof] + [(r_ + 0.1, y) for r_, y in cone]
        for (ra, ya), (rb, yb) in zip(P, P[1:]):
            if abs(ra - rb) + abs(ya - yb) > 0.5:
                limb("marmol", (BX + ra * math.cos(a), ya, BZ + ra * math.sin(a)), (BX + rb * math.cos(a), yb, BZ + rb * math.sin(a)), 0.16, 0.16, MARBLE_L, 4)
        for i in range(1, 22):
            t = i / 22 * (len(P) - 1)
            f = int(t)
            ra, ya = (np.array(P[f]) * (1 - t + f) + np.array(P[f + 1]) * (t - f))
            A.prism("marmol", 0.11, 0.08, ya, ya + 0.42, MARBLE_L, 4, BX + (ra + 0.12) * math.cos(a), BZ + (ra + 0.12) * math.sin(a))
    for t0, i in ((0.6, 5), (2.2, 5), (3.9, 5), (5.3, 5)):          # small dormers of the dome
        ra, ya = prof[i]
        with at(math.degrees(math.pi / 2 - t0), BX, BZ):
            bx("ladrillo", -0.6, 0.6, ya - 0.3, ya + 1.0, ra - 2.2, ra + 0.35, (0.66, 0.42, 0.32), "xXZY")
            rect("glass", -0.35, 0.35, ya, ya + 0.8, DARK, ra + 0.38)
    A.prism("marmol", 4.15, 4.15, 51.3, 51.75, MARBLE_L, 24, BX, BZ, "tb")
    lat("lead", [(3.75, 51.75), (3.55, 52.35), (2.75, 53.05), (1.4, 53.5), (0.4, 53.65)], LEAD, 24, BX, BZ)
    A.prism("bronce", 0.4, 0.3, 53.5, 54.1, BRONZE, 8, BX, BZ)
    A.figure("bronce", BX, 54.1, BZ, 1.9, BRONZE, 0.0, robe=True, ra=((-0.17, 0.72, 0.1), (-0.2, 0.95, 0.12)))


# ── Camposanto ───────────────────────────────────────────────────────────────
C_OUT = [(-81.92, 75.29), (-94.09, 203.44), (-138.25, 202.47), (-124.81, 68.42)]   # SE, SW, NW, NE corners
C_IN = [(-95.63, 85.64), (-104.93, 190.91), (-124.83, 189.98), (-115.28, 82.77)]
CW, CR = 10.6, 13.6                                             # walls, ridge


def camposanto():
    O, I = C_OUT, C_IN
    names = ("south", "west", "north", "east")
    for k in range(4):
        a, b = O[k], O[(k + 1) % 4]
        south = names[k] == "south"
        mid = np.mean(np.array(O), 0)
        d = np.subtract(b, a)
        nn = np.array([-d[1], d[0]])
        nn = nn if np.dot(nn, np.mean([a, b], 0) - mid) > 0 else -nn
        l, r_ = b, a
        # with side(l, r): the outside is (−dz, dx) rotated; check and swap
        dd = np.subtract(r_, l)
        if np.dot((-dd[1], dd[0]), nn) < 0:
            l, r_ = r_, l

        def outer(L):
            if south:
                nb = 43
                B = L / nb
                bays([(0.5, -2.0), (0.5, 0.4), (0.35, 0.6), (-0.05, 0.61)], [MARBLE_D, MARBLE_L], [0, L], ends=True)
                striped(lin(0, L, 12), 0.5, CW - 0.3, 0.0, 1.9, 0.12, MARBLE)
                for i in range(nb):
                    u = (i + 0.5) * B
                    arches([(u, B / 2 - 0.3, B / 2)], 7.9, CW - 0.35, 0.0, 0.3, MARBLE, 6, 0.16)
                    if i in (15, 34):
                        rect("bronce", u - 1.0, u + 1.0, 0.3, 4.4, WOOD * 0.8, 0.05)
                        bx("marmol", u - 1.2, u + 1.2, 4.4, 4.75, 0, 0.4, MARBLE_L, "xXZYy")
                for i in range(nb + 1):
                    u = min(max(i * B, 0.35), L - 0.35)
                    bx("marmol", u - 0.3, u + 0.3, 0.5, 7.4, 0, 0.3, MARBLE_L * 0.98, "xXZ")
                    bx("marmol", u - 0.4, u + 0.4, 7.4, 7.9, 0, 0.42, MARBLE_L, "xXZy")
                corn([0, L], CW, 0.3, 1.0, True)
                u = 34.5 * B                                   # the Gothic tabernacle over the eastern door
                with at(0, u, 0.35):
                    bx("marmol", -2.0, 2.0, 5.2, 5.6, 0, 1.0, MARBLE_L, "xXZYy")
                    for q in (-1.8, -0.6, 0.6, 1.8):
                        col(q, 0.85, 5.6, 7.7, 0.09, cap_h=0.3, base=False)
                    for q in (-1.2, 0, 1.2):
                        A.slab("marmol", [(q - 0.6, 7.7), (q + 0.6, 7.7), (q, 9.7 if q == 0 else 9.0)], 0.7, 0.95, MARBLE_L)
                        A.figure("marmol", q, 5.6, 0.5, 1.6, MARBLE_L * 0.95, robe=True, seg=4)
                    for q in (-1.95, -0.6, 0.6, 1.95):
                        bx("marmol", q - 0.12, q + 0.12, 7.7, 9.2, 0.7, 0.95, MARBLE_L, "xXzZ")
                        fan4("marmol", q, 0.82, 9.2, 0.16, 1.0, MARBLE_L)
                    bx("marmol", -2.0, 2.0, 7.7, 7.9, 0, 0.75, MARBLE_L, "xXYy")
            else:
                rect("ladrillo", 0, L, -2.0, CW - 0.3, BRICK, 0.0)
                for i in range(int(L / 9)):
                    u = (i + 0.5) * L / int(L / 9)
                    rect("ladrillo", u - 0.9, u + 0.9, 2.0, 6.5, BRICK * 0.9, 0.03)
                bays([(0.0, CW - 0.5), (0.35, CW - 0.2), (0.35, CW), (-0.4, CW + 0.05)], BRICK * 1.08, [0, L], mat="ladrillo", ends=True)
        on(tuple(l), tuple(r_), outer)
    G = offset(ccw(O), -0.9)
    for a, b, L in A.sides(list(G)):                            # the frescoed gallery, seen through the windows
        with A.side(a, b), at(180):
            rect("plaster", -L / 2, L / 2, 0, CW - 0.3, GALLERY, 0.0)
            for i in range(int(L / 7)):
                u = -L / 2 + (i + 0.5) * L / int(L / 7)
                rect("plaster", u - 2.9, u + 2.9, 2.6, 8.4, np.array((0.58, 0.46, 0.36)) * R.uniform(0.8, 1.2), 0.04)
    CI = ccw(I)
    deck("losas", ccw(O), 0.05, (0.70, 0.68, 0.64), holes=[offset(CI, 0.9)])
    mesh_down(ccw(O), CW - 0.3, WOOD, [offset(CI, 0.9)])
    for a, b, L in A.sides(list(CI)):                           # courtyard: round arches filled with Gothic tracery
        with A.side(b, a):
            nb = max(5, int(round(L / 4.05)))
            B = L / nb
            for i in range(nb):
                u = -L / 2 + (i + 0.5) * B
                w = B - 0.95
                door = L > 60 and i == nb // 2 or L < 40 and i == nb // 2
                o = op(u, w, 0.1 if door else 1.15, 6.1 + w / 2, w / 2)
                A.wall("marmol", u - B / 2, u + B / 2, 0.0, CW - 0.3, MARBLE, 0.0, [o], 6)
                recess("marmol", o, 0.8, MARBLE_SH, None, pane=False, n=6)
                band("marmol", o, 0.2, MARBLE_L, 0.06, n=6)
                if not door:                                   # four lights: colonnettes, small round heads, three circles
                    lw = w / 4
                    for q in (-1, 0, 1):
                        bx("marmol", u + q * lw - 0.07, u + q * lw + 0.07, 1.15, 5.9, -0.42, -0.28, MARBLE_L, "xXzZ")
                    for q in range(4):
                        c = u + (q - 1.5) * lw
                        P = [(c + (lw / 2 - 0.05) * math.cos(t), 5.8 + (lw / 2) * math.sin(t)) for t in np.linspace(0, math.pi, 5)]
                        A.strip("marmol", P, [(x, y + 0.16) for x, y in P], MARBLE_L, -0.35)
                    for q, y, rr in ((-0.25, 6.75, 0.36), (0.25, 6.75, 0.36), (0, 7.15, 0.3)):
                        A.ring("marmol", u + q * w, y, rr * 0.62, rr, MARBLE_L, -0.34, 8)
                bx("marmol", u - B / 2 - 0.22, u - B / 2 + 0.22, 0, CW - 0.6, 0, 0.12, MARBLE_L, "xXZ")
            corn([-L / 2, L / 2], CW, 0.0, 0.9)
    deck("losas", CI, 0.04, PAVING)
    # roofs: long plates, hipped at the corners
    CO = ccw(O)
    E0, E1, md = offset(CO, 0.55), offset(CI, 0.5), offset(CO, -5.6)
    Rg = [((np.array(E0[k]) + np.array(E1[k])) / 2 + np.array(md[k])) / 2 for k in range(4)]
    for k in range(4):
        j = (k + 1) % 4
        for E in (E0, E1):
            sheets([(E[k][0], CW + 0.2, E[k][1]), (E[j][0], CW + 0.2, E[j][1]), (Rg[j][0], CR, Rg[j][1]), (Rg[k][0], CR, Rg[k][1])], ROOF, 1.5, 2)
        limb("lead", (Rg[k][0], CR, Rg[k][1]), (Rg[j][0], CR, Rg[j][1]), 0.16, 0.16, LEAD_D, 4)
    # Cappella Dal Pozzo with its small dome (east end)
    pz = ccw([tuple(p) for p in DATA["pozzo"]])
    A.mould("plaster", pz, [(0, -2.0), (0, 10.9), (0.3, 11.1), (0.3, 11.4)], [(0.80, 0.74, 0.64), MARBLE_D, MARBLE_D], LEAD_D)
    pc = np.mean(np.array(pz), 0)
    A.prism("plaster", 3.5, 3.5, 11.4, 14.2, (0.82, 0.77, 0.68), 16, *pc)
    A.prism("marmol", 3.85, 3.85, 14.2, 14.5, MARBLE_D, 16, *pc)
    lat("lead", [(3.7, 14.5), (3.45, 15.7), (2.6, 16.9), (1.2, 17.75), (0.5, 17.95)], (0.66, 0.62, 0.55), 16, *pc)
    A.prism("marmol", 0.55, 0.55, 17.8, 19.0, MARBLE_L, 8, *pc)
    lat("lead", [(0.8, 19.0), (0.45, 19.5), (0, 20.2)], LEAD, 8, *pc)


def ccw(r):
    return list(r) if ring_area(r) > 0 else list(r)[::-1]


def mesh_down(ring, y, c, holes):
    A.mesh("madera", cap(ring, y, c, holes=holes, up=False))


# ── The square ───────────────────────────────────────────────────────────────
def city_wall(P, h=9.6, t=2.0, c=(0.66, 0.60, 0.51)):
    """The medieval wall of Pisa along a line, with its battlements."""
    for a, b in zip(P, P[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        with A.side(a, b):
            for q in (0, 180):
                with at(q):
                    rect("sillares", -L / 2, L / 2, -2.0, h, c, t / 2)
                    bays([(0.0, h - 0.3), (0.18, h - 0.15), (0.18, h), (0, h)], np.array(c) * 1.08, [-L / 2, L / 2], t / 2, "sillares")
                    n = int(L / 9)
                    for i in range(n):
                        u = -L / 2 + (i + 0.5) * L / n
                        if q == 0:
                            rect("sillares", u - 0.12, u + 0.12, 5.4, 6.7, DARK, t / 2 + 0.03)
            up("sillares", [(-L / 2, h, -t / 2), (L / 2, h, -t / 2), (L / 2, h, t / 2), (-L / 2, h, t / 2)], c)
            n = int(L / 2.7)
            for i in range(n):
                u = -L / 2 + (i + 0.5) * L / n
                for w in (t / 2 - 0.55,):
                    bx("sillares", u - 0.75, u + 0.75, h, h + 1.35, w, w + 0.5, np.array(c) * R.uniform(0.92, 1.08), "xXzZY")
            for u in (-L / 2, L / 2):
                with at(90 if u > 0 else -90, u):
                    rect("sillares", -t / 2, t / 2, -2, h, c, 0)


def fountain(x, z):
    """Fontana dei Putti (Vaccà, 1746): three children holding a coat of arms on a rocky base over an oval basin."""
    A.prism("losas", 2.7, 2.7, 0.0, 0.3, STEP, 8, x, z)
    lat("marmol", [(1.5, 0.3), (1.9, 0.8), (2.0, 1.05), (1.8, 1.08), (1.7, 0.85)], MARBLE, 12, x, z)
    lat("water", [(1.72, 0.92), (0.0, 0.93)], (0.35, 0.55, 0.58), 12, x, z)
    bx("marmol", x - 0.75, x + 0.75, 0.3, 2.9, z - 0.75, z + 0.75, MARBLE, "xXzZ")
    A.mould("marmol", [(x - 0.75, z - 0.75), (x + 0.75, z - 0.75), (x + 0.75, z + 0.75), (x - 0.75, z + 0.75)], [(0, 2.6), (0.25, 2.8), (0.25, 3.05)], MARBLE_L, MARBLE_L)
    A.boulder("marmol", x, 3.0, z, 0.8, MARBLE_D, 3)
    for k in range(3):
        a = k * 120
        t = math.radians(a)
        A.figure("marmol", x + 0.4 * math.sin(t), 3.5, z + 0.4 * math.cos(t), 1.5, MARBLE_L, a, 6, la=((0.2, 0.85, 0.05), (0.12, 1.05, -0.05)), ra=((-0.2, 0.82, 0.05), (-0.1, 1.05, -0.05)), seg=5)
    with at(20, x, z):
        A.slab("marmol", [(-0.4, 5.5), (0, 5.0), (0.4, 5.5), (0.35, 6.2), (-0.35, 6.2)], -0.12, 0.12, MARBLE_L)
        fan4("marmol", 0, 0, 6.2, 0.3, 0.5, MARBLE_L)


def square():
    deck("losas", FOOTPRINT, 0.0, PAVING)
    A.mould("losas", FOOTPRINT, [(0, -0.6), (0, 0.0)], PAVING)
    for ring in DATA["lawns"].values():
        P = ccw([tuple(p) for p in ring])
        deck("cesped", P, 0.13, GRASS)
        for a, b, L in A.sides(P):                             # kerb of marble round every lawn
            with A.side(a, b):
                bx("losas", -L / 2, L / 2, 0, 0.2, -0.3, 0.0, MARBLE_D, "zZY")
    city_wall([(12.5, 299.0), (-20, 299.6), (-52.9, 299.8), (-76.7, 300.0)][::-1])
    city_wall([(-76.0, 300.0), (-81.6, 243.0)][::-1])
    city_wall([(-86.6, 228.6), (-92.7, 229.0), (-120.0, 232.7), (-147.4, 235.8)][::-1])
    # Torre del Leone at the corner
    T = ccw([(-86.3, 242.6), (-79.9, 241.9), (-80.7, 234.0), (-87.1, 234.6)])
    A.mould("sillares", T, [(0, -2.0), (0, 12.4), (0.3, 12.8), (0.3, 13.3)], np.array((0.66, 0.60, 0.51)), (0.6, 0.55, 0.47))
    for a, b, L in A.sides(grow(T, 0.3)):
        with A.side(a, b):
            for i in range(3):
                u = -L / 2 + (i + 0.5) * L / 3
                bx("ladrillo", u - 0.7, u + 0.7, 13.3, 14.5, -0.5, 0, BRICK, "xXzZY")
    fountain(52.4, 24.6)
    # visitors
    pal = [(0.75, 0.2, 0.2), (0.2, 0.32, 0.6), (0.9, 0.88, 0.84), (0.25, 0.26, 0.28), (0.85, 0.65, 0.3), (0.3, 0.5, 0.38)]
    spots = [(-31, 131, 12, 26), (-6, 100, 3, 20), (8, 30, 6, 16), (-8, 178, 14, 10), (22, 22, 9, 16), (-20, 180, 10, 10), (-73, 140, 3, 12)]
    for x, z, s, n in spots:
        for _ in range(n):
            px, pz, h = R.normal(x, s * 0.6), R.normal(z, s), R.uniform(1.55, 1.85)
            if math.hypot(px, pz) < 13.5 or (-50 < px < -11 and 20 < pz < 124) or math.hypot(px - BX, pz - BZ) < 20.5:
                continue
            c = np.array(pal[R.integers(6)])
            A.prism("tela", 0.13, 0.2, 0.16, h * 0.5, c * 0.5 + 0.1, 4, px, pz)
            A.prism("tela", 0.2, 0.16, h * 0.5, h * 0.84, c, 4, px, pz)
            A.prism("tela", 0.1, 0.09, h * 0.86, h, (0.72, 0.55, 0.44), 4, px, pz)


def main():
    moved(lambda: (tower_storeys(), tower_belfry()), lean)
    catino()
    cathedral_body()
    facade()
    dome()
    baptistery()
    camposanto()
    square()
    save("Q39054", FOOTPRINT, vary=0.08, freq=0.05, plain=("gilt", "water", "glass"), join={"plaster": "marmol", "madera": "hierro", "glass": "hierro"})


if __name__ == "__main__":
    main()
