"""
Presa de Puentes Viejas (the dam of the Embalse de Puentes Viejas, Q8775374), Puentes Viejas — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The work: the curved gravity dam of the Canal de Isabel II on the river Lozoya, concrete of Portland cement between
facings of artificial ashlar; first stage 1914–1925 (43.5 m), raised 1932–1936, finished 1939, spillway gates of
the early 1960s, mini hydro plant of 1995; a 20th-century engineering work, taken as protected.

Measurements (see meta.json for the sources):
- OpenStreetMap way 57902519 (waterway=dam) and the road M-135 on its crest (way 20677334): the dam is a long arch,
  convex upstream (west), of about 181–187 m radius in its middle and straighter at its south end; the crest road
  turns north at the left abutment over the gated spillway.
- Wikipedia (es, de): gravity dam of curved plan, 66 m high over its foundation, crest at 955 m, 324 m long and
  5 m wide at the top; normal water level about 951 m; a bottom outlet and a gated surface spillway on the left
  bank (north); the mini hydro plant at the foot of the dam (1995) and a new intake tower.
- IGN MDT05 (terrain.json): the reservoir at 952 m, the pool below the dam (the tail of El Villar) at 904 m
  (y = 0), the esplanade at the toe at 909–911 m, the gorge and both abutments.
- PNOA orthophoto: the crest road, the gate piers of the spillway, the curved esplanade at the toe with the power
  house and the valve chamber, the round intake tower in the reservoir and its long footbridge.
- Photos on Commons: the downstream face of artificial ashlar on a curved profile, the arcade of tall blind arches
  on corbels under the crest parapet, the spillway (round-nosed piers, red steel gates, the gantry with its hoists),
  the power house of ashlar with its band of windows, the intake tower with its pillared top and its footbridge.

Axes (docs/MODEL_SPEC.md): +Y up, the downstream face (middle of the arch) faces +Z, +X along the dam towards the
left bank (north); origin on the dam at 40.99317, -3.57107 (OSM, the tour stop); y = 0 is the water of the pool
below the dam (904 m, ground_at / ground_elev). The reservoir water is drawn by the game.

    python model_sources/Q8775374_presa_de_puentes_viejas.py   -> models/Q8775374/model.glb
"""
from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import damkit as K  # noqa: E402
from meshkit import Mesh, merge, box, cyl, triangulate, extrude, fbm, noise3, write_glb  # noqa: E402

OUT = ROOT / "models" / "Q8775374"

LAT0, LON0 = 40.99317, -3.57107
E0 = 904.0                      # the pool below the dam = y 0
Y_C = 955.0 - E0                # the crest road (51 m)
Y_SILL = 946.5 - E0             # sill of the spillway gates
Y_GATE = 951.2 - E0             # top of the gates (normal water level about 951 m)
Y_ESP = 910.5 - E0              # the esplanade at the toe

FACE = np.array((0.82, 0.785, 0.71))     # artificial ashlar of the downstream face
UPC = np.array((0.64, 0.63, 0.59))
CREST = np.array((0.80, 0.775, 0.715))
CONC = np.array((0.80, 0.77, 0.69))
HOUSE = np.array((0.74, 0.67, 0.56))    # the ashlar of the power house
ROAD = (0.66, 0.65, 0.60)
DARK = (0.08, 0.08, 0.08)
RED = (0.62, 0.17, 0.12)
STEEL = (0.36, 0.39, 0.41)
ROOF = (0.50, 0.48, 0.44)

# ── The upstream face of the crest: the road (OSM way 20677334) moved 3 m upstream ─────────────────────
ROAD_PTS = [(-33.2, -136.9), (-37.6, -115.8), (-40.3, -95.8), (-41.6, -79.9), (-42.1, -68.1), (-41.5, -55.7),
            (-39.9, -43.9), (-37.3, -30.0), (-34.3, -18.1), (-27.6, 0.6), (-21.0, 16.7), (-10.1, 34.8),
            (0.5, 49.4), (10.4, 60.0), (21.0, 69.1), (30.7, 76.4), (42.2, 82.2), (54.0, 86.0)]
UP_OFF = 3.0


def _resample(pts, step=1.0, smooth=9):
    P = np.asarray(pts, float)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s = np.arange(0, L[-1] + 1e-9, step)
    Q = np.stack([np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1])], 1)
    if smooth > 1:                                   # moving average, ends kept
        k = smooth
        pad = np.vstack([np.repeat(Q[:1], k, 0), Q, np.repeat(Q[-1:], k, 0)])
        ker = np.ones(2 * k + 1) / (2 * k + 1)
        Q2 = np.stack([np.convolve(pad[:, i], ker, "valid") for i in range(2)], 1)
        w = np.clip(np.minimum(s, s[-1] - s) / (k * step), 0, 1)[:, None]
        Q = Q2 * w + Q * (1 - w)
    return Q


_R = _resample(ROAD_PTS)
_T = np.gradient(_R, axis=0)
_T /= np.linalg.norm(_T, axis=1)[:, None]
_N = np.stack([_T[:, 1], -_T[:, 0]], 1)            # downstream (to the right going north)
CURVE = _R - _N * UP_OFF                           # upstream face at the crest
_L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(CURVE, axis=0), axis=1))])


def _nearest(e, n):
    d2 = (CURVE[:, 0] - e) ** 2 + (CURVE[:, 1] - n) ** 2
    i = int(np.argmin(d2))
    return i


_i0 = _nearest(0.0, 0.0)
S0 = float(_L[_i0])
S_S = -S0                                          # south end (local s)
S_N = float(_L[-1]) - S0                           # north end, at the spillway


def arch_world(s, d):
    s = np.asarray(s, float) + S0
    d = np.asarray(d, float)
    e = np.interp(s, _L, CURVE[:, 0]) + d * np.interp(s, _L, _N[:, 0])
    n = np.interp(s, _L, CURVE[:, 1]) + d * np.interp(s, _L, _N[:, 1])
    return e, n


def local_of(e, n):
    i = _nearest(e, n)
    v = np.array((e, n)) - CURVE[i]
    return float(_L[i] - S0 + np.dot(v, _T[i])), float(np.dot(v, _N[i]))


# heading: the downstream normal halfway along the dam
_im = int(np.searchsorted(_L, _L[-1] / 2))
HEADING = round(math.degrees(math.atan2(_N[_im, 0], _N[_im, 1])) % 360, 1)
_h = math.radians(HEADING)


def to_model(e, n):
    e, n = np.asarray(e, float), np.asarray(n, float)
    return (-e * math.cos(_h) + n * math.sin(_h), e * math.sin(_h) + n * math.cos(_h))


def arch_xz(s, d):
    return to_model(*arch_world(s, d))


def place(m):
    x, z = arch_xz(m.v[:, 0], m.v[:, 2])
    m.v = np.stack([x, m.v[:, 1], z], 1)
    return m


def wplace(m):
    x, z = to_model(m.v[:, 0], m.v[:, 2])
    m.v = np.stack([x, m.v[:, 1], z], 1)
    m.f = m.f[:, ::-1]
    return m


# ── Terrain (terrain.json, IGN MDT05) ────────────────────────────────────────────────────────────────
def load_terrain():
    t = json.loads((OUT / "terrain.json").read_text("utf-8"))
    n = t["n"]
    q = np.frombuffer(base64.b64decode(t["h"]), "<i2").reshape(n, n).astype(np.float64)
    h = np.where(q == -32768, np.nan, t["off"] + q / 10)

    def TW(east, north):
        east, north = np.broadcast_arrays(np.asarray(east, float), np.asarray(north, float))
        fi = (east - t["x0"]) / t["c"]
        fj = (t["y0"] - north) / t["c"]
        i0 = np.clip(np.floor(fi).astype(int), 0, n - 2)
        j0 = np.clip(np.floor(fj).astype(int), 0, n - 2)
        a = np.clip(fi - i0, 0, 1)
        b = np.clip(fj - j0, 0, 1)
        return (h[j0, i0] * (1 - a) * (1 - b) + h[j0, i0 + 1] * a * (1 - b)
                + h[j0 + 1, i0] * (1 - a) * b + h[j0 + 1, i0 + 1] * a * b)
    return TW


TW = load_terrain()


def ground(s, d):
    return TW(*arch_world(s, d)) - E0


# ── The cross-section ────────────────────────────────────────────────────────────────────────────────
D0 = 5.6
Y_D = Y_C - 4.6              # the face flares below the arcade
UP_B = 0.04


def d_up(y):
    return -UP_B * (Y_C - np.asarray(y, float))


PROF_Y = np.array((-30.0, 6.0, 11.9, 18.6, 25.7, 32.9, 36.8, 40.4, 43.2, Y_D))        # measured on the IGN relief, 1 m proud of it
PROF_D = np.array((71.0, 38.5, 33.2, 27.2, 21.2, 15.2, 11.9, 8.9, 6.9, D0))


def d_dn(y):
    return np.interp(np.asarray(y, float), PROF_Y, PROF_D)


def ybot(s):
    s = np.atleast_1d(np.asarray(s, float))
    ds = np.linspace(-2, 50.0, 26)
    g = np.min([ground(s, np.full_like(s, d)) for d in ds], axis=0)
    return np.minimum(g - 4.0, Y_C - 6.0)


# ── Mesh helpers ─────────────────────────────────────────────────────────────────────────────────────
def orient(m, out):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    if float(np.dot(np.cross(b - a, c - a).sum(0), out)) < 0:
        m.f = m.f[:, ::-1]
    return m


def clean(m):
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    m.f = m.f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-6]
    return m


def sheet(P, out, col=(0.5, 0.5, 0.5)):
    nu, nv = P.shape[0] - 1, P.shape[1] - 1
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    m = Mesh(P.reshape(-1, 3), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]), col)
    return clean(orient(m, out))


def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def strip(s0, s1, y0, y1, d0, d1, c, step=5.0):
    ss = np.linspace(s0, s1, max(1, int(math.ceil((s1 - s0) / step))) + 1)
    return [B(a, b + 0.02, y0, y1, d0, d1, c) for a, b in zip(ss[:-1], ss[1:])]


def poly_x(poly, x, out, col):
    pts, tris = triangulate(poly)
    m = Mesh(np.stack([np.full(len(pts), x), pts[:, 1], pts[:, 0]], 1), tris, col)
    return orient(m, (out, 0, 0))


def ashlar(base, seed, course=0.8):
    base = np.asarray(base, float)

    def fn(v):
        n1 = fbm(v, 0.05, seed, 3) - 0.5
        n2 = noise3(v, 0.5, seed + 5) - 0.5
        st = fbm(v, (0.25, 0.03, 0.25), seed + 9, 2) - 0.5
        row = np.where(np.floor(v[:, 1] / course + 1e-6).astype(int) % 2 == 0, 1.02, 0.97)
        k = (1 + 0.16 * n1 + 0.08 * n2 - 0.22 * np.clip(st, 0, 1)) * row
        return np.clip(np.outer(k, base), 0, 1)
    return fn


def tone(base, amp=0.08, seed=5, freq=0.2):
    base = np.asarray(base, float)
    return lambda v: np.clip(np.outer(1 + amp * (fbm(v, freq, seed, 2) - 0.5) * 2, base), 0, 1)


def svals(a, b, step):
    n = max(1, int(math.ceil(abs(b - a) / step)))
    return np.linspace(a, b, n + 1)


def arch_open(sc, y0, y1, w, d, col=DARK, seg=7, out=1):
    arc = [(sc + w * math.cos(t), y1 + w * math.sin(t)) for t in np.linspace(0, math.pi, seg)]
    V = [(sc - w, y0, d), (sc + w, y0, d)] + [(x, y, d) for x, y in arc]
    F = [(0, 1, 2)] + [(0, 2 + k, 3 + k) for k in range(len(arc) - 1)]
    return orient(Mesh(V, F, col), (0, 0, out))


# ── The dam body ─────────────────────────────────────────────────────────────────────────────────────
def body(s0, s1, step=1.8, dy=1.6):
    ss = svals(s0, s1, step)
    yb = ybot(ss)
    lv = np.arange(math.floor(yb.min()), Y_C, dy)
    lv = np.unique(np.append(lv, [Y_D, Y_C]))
    Y = np.clip(np.maximum(lv[None, :], yb[:, None]), None, Y_C)
    S = np.repeat(ss[:, None], len(lv), 1)
    up = sheet(np.stack([S, Y, d_up(Y)], -1), (0, 0, -1)).paint(K.weathered(UPC, 3, Y_C, 0.8, 0.5, 0.4, 9))
    dn = sheet(np.stack([S, Y, d_dn(Y)], -1), (0, 0, 1)).paint(K.weathered(FACE, 11, Y_D, 0.8, 0.8, 0.45, 19, wet=8.0))
    top = sheet(np.stack([np.stack([ss, ss], 1), np.full((len(ss), 2), Y_C),
                          np.stack([np.full(len(ss), float(d_up(Y_C))), np.full(len(ss), float(d_dn(Y_C)))], 1)], -1),
                (0, 1, 0)).paint(tone(CREST, 0.05, 4))
    out = [up, dn, top]
    for k, s in ((0, s0), (1, s1)):
        ybk = float(ybot(np.array([s]))[0])
        lv2 = np.unique(np.append(np.arange(ybk, Y_D, 2.0), [Y_D]))
        prof = [(float(d_up(ybk)), ybk)] + [(float(d_dn(y)), float(y)) for y in lv2] + \
               [(float(d_dn(Y_C)), Y_C), (float(d_up(Y_C)), Y_C)]
        out.append(poly_x(prof, s, -1 if k == 0 else 1, CREST * 0.9))
    return out


def crest_furniture(s0, s1):
    """Paving, upstream parapet, and the arcade of tall real arches on corbels that carries the downstream walk and parapet."""
    zf, back = D0 + 1.15, D0 - 0.05
    road = strip(s0, s1, Y_C - 0.02, Y_C + 0.04, 0.6, D0 - 0.4, ROAD)
    out = [m.paint(tone(CREST, 0.05, 6)) for m in strip(s0, s1, Y_C, Y_C + 1.0, -0.2, 0.5, CREST)]
    out += strip(s0, s1, Y_C + 1.0, Y_C + 1.15, -0.3, 0.6, CREST * 1.03)
    out += strip(s0, s1, Y_C - 0.25, Y_C + 0.2, D0 - 0.4, zf - 0.55, CREST * 0.95)              # footway
    out += strip(s0, s1, Y_C - 5.0, Y_C - 4.7, D0 - 0.3, zf + 0.12, CREST * 0.9)                 # the ledge of the piers
    n = int((s1 - s0) // 1.95)
    st, bk = K.arcade(s0, s1, n, Y_C - 4.7, Y_C - 1.75, 0.62, Y_C - 0.65, zf, back, CREST * 0.95, back=CREST * 0.55)
    out += [m.paint(tone(CREST * 0.95, 0.07, 7, 0.4)) for m in st] + bk
    out += strip(s0, s1, Y_C - 0.65, Y_C - 0.4, zf - 0.6, zf + 0.18, CREST * 1.03)               # string course
    out += [m.paint(tone(CREST, 0.05, 8)) for m in strip(s0, s1, Y_C - 0.4, Y_C + 1.05, zf - 0.55, zf, CREST)]
    out += strip(s0, s1, Y_C + 1.05, Y_C + 1.25, zf - 0.65, zf + 0.12, CREST * 1.03)
    p = (s1 - s0) / n
    for i in range(n + 1):
        sc = min(max(s0 + i * p, s0 + 0.25), s1 - 0.25)
        out.append(B(sc - 0.24, sc + 0.24, Y_C - 5.7, Y_C - 5.0, D0 - 0.3, zf - 0.1, CREST * 0.82))       # corbels
        out.append(B(sc - 0.42, sc + 0.42, Y_C - 1.9, Y_C - 1.75, back, zf + 0.07, CREST))                 # imposts
    return road, out


# ── Works in world coordinates (x = east, z = north) ─────────────────────────────────────────────────
def poly_world(pts, y0, y1, col, top_col=None):
    return wplace(extrude([(e, n) for e, n in pts], y0, y1, col, top_c=top_col))


def seg_box(p, q, w, y0, y1, col):
    p, q = np.asarray(p, float), np.asarray(q, float)
    t = q - p
    t /= float(np.linalg.norm(t))
    nrm = np.array([-t[1], t[0]]) * w / 2
    ring = [tuple(p + nrm), tuple(q + nrm), tuple(q - nrm), tuple(p - nrm)]
    return poly_world(ring, y0, y1, col)


# the spillway: its gate line on the upstream side of the road, from south to north (orthophoto)
G0 = np.array((53.6, 88.5))
G1 = np.array((51.6, 117.5))
_gt = (G1 - G0) / np.linalg.norm(G1 - G0)
_gn = np.array((_gt[1], -_gt[0]))                  # downstream (east)
NBAY = 7


def gp(u, v):
    """A point u m along the gate line from G0, v m downstream of it."""
    return tuple(G0 + _gt * u + _gn * v)


def spillway():
    out = []
    Lg = float(np.linalg.norm(G1 - G0))
    pier = 1.6
    bay = (Lg - (NBAY + 1) * pier) / NBAY
    ylo = Y_SILL - 12.0
    # the sill and the ogee falling to the east, between the training walls
    out.append(poly_world([gp(0, -1), gp(Lg, -1), gp(Lg, 6), gp(0, 6)], ylo, Y_SILL, CONC * 0.95, CONC))
    for k in range(5):
        v0, v1 = 6 + 2.5 * k, 6 + 2.5 * (k + 1)
        out.append(poly_world([gp(0, v0), gp(Lg, v0), gp(Lg, v1), gp(0, v1)], ylo, Y_SILL - 1.2 * (k + 1) ** 1.3,
                              CONC * 0.93, CONC * 0.97))
    # the piers (round nose upstream), the red gates, the deck, the road bridge and the gantry
    for i in range(NBAY + 1):
        u = i * (pier + bay) + pier / 2
        out.append(poly_world([gp(u - pier / 2, 0), gp(u + pier / 2, 0), gp(u + pier / 2, 9.5), gp(u - pier / 2, 9.5)],
                              Y_SILL - 1.0, Y_C - 0.9, CONC).paint(tone(CONC, 0.06, 41 + i, 0.2)))
        cx, cz = to_model(*gp(u, 0))
        out.append(cyl(pier / 2, pier / 2, Y_C - 0.9 - Y_SILL + 1.0, CONC, seg=10).T(float(cx), Y_SILL - 1.0, float(cz)))
        if i < NBAY:
            ua, ub = u + pier / 2, u + pier / 2 + bay
            out.append(poly_world([gp(ua, 0.3), gp(ub, 0.3), gp(ub, 0.7), gp(ua, 0.7)], Y_SILL, Y_GATE, RED))
    out.append(poly_world([gp(-1, -0.6), gp(Lg + 1, -0.6), gp(Lg + 1, 2.6), gp(-1, 2.6)], Y_C - 0.9, Y_C, CREST * 0.92))
    out.append(poly_world([gp(-1, 2.6), gp(Lg + 1, 2.6), gp(Lg + 1, 11.5), gp(-1, 11.5)], Y_C - 1.0, Y_C, CREST * 0.9))
    out.append(poly_world([gp(-1, 3.4), gp(Lg + 1, 3.4), gp(Lg + 1, 10.6), gp(-1, 10.6)], Y_C, Y_C + 0.04, ROAD))
    for v in (2.8, 11.2):
        out.append(seg_box(gp(-1, v), gp(Lg + 1, v), 0.4, Y_C, Y_C + 1.0, CREST))
    # the gantry over the gates: a steel walkway with its railings and the hoists
    out.append(poly_world([gp(-0.5, -0.4), gp(Lg + 0.5, -0.4), gp(Lg + 0.5, 2.2), gp(-0.5, 2.2)], Y_C + 1.6, Y_C + 1.8, STEEL))
    for i in range(NBAY + 1):
        u = i * (pier + bay) + pier / 2
        out.append(poly_world([gp(u - 0.15, -0.3), gp(u + 0.15, -0.3), gp(u + 0.15, 2.1), gp(u - 0.15, 2.1)], Y_C, Y_C + 1.6, STEEL))
        if i < NBAY:
            uc = u + pier / 2 + bay / 2
            out.append(poly_world([gp(uc - 1.0, 0.2), gp(uc + 1.0, 0.2), gp(uc + 1.0, 1.6), gp(uc - 1.0, 1.6)],
                                  Y_C + 1.8, Y_C + 2.9, (0.30, 0.42, 0.50)))
    for v in (-0.35, 2.15):
        out.append(seg_box(gp(-0.5, v), gp(Lg + 0.5, v), 0.06, Y_C + 1.8, Y_C + 2.9, STEEL))
    for u in (2.0, Lg / 2, Lg - 2.0):                                       # the lamp masts
        cx, cz = to_model(*gp(u, 2.0))
        out.append(cyl(0.12, 0.09, 7.0, STEEL, seg=6).T(float(cx), Y_C + 1.8, float(cz)))
    # training walls at both ends, down the rock to the east
    for u in (-1.0, Lg + 1.0):
        out.append(seg_box(gp(u, -1.0), gp(u, 20.0), 1.4, Y_SILL - 12.0, Y_C + 0.9, CREST * 0.9))
    return out


def dirs(P):
    """The sides of a world ring as (a, b) model points turned so that A.side looks outwards."""
    yield from outs([tuple(float(v) for v in to_model(*p)) for p in P])


def outs(Q):
    c = np.mean(Q, axis=0)
    for a, b in zip(Q, Q[1:] + Q[:1]):
        n = np.array((-(b[1] - a[1]), b[0] - a[0]))
        if np.dot(n, np.add(a, b) / 2 - c) < 0:
            a, b = b, a
        yield a, b


def ring_m(P):
    return [tuple(float(v) for v in to_model(*p)) for p in P]


def grown(P, k):
    return A.grow(ring_m(P), k)


IRON, GLASS = (0.22, 0.25, 0.27), (0.13, 0.16, 0.18)


def rail(a, b, y, c=IRON, h=1.05):
    with A.side(a, b):
        L = math.dist(a, b) / 2
        for k in (0.5, 1.0):
            A.bx("hierro", -L, L, y + h * k - 0.03, y + h * k + 0.03, -0.05, 0.0, c, "zZY")
        for u in np.linspace(-L, L, max(2, int(L * 2 / 1.8) + 1)):
            A.bx("hierro", u - 0.03, u + 0.03, y, y + h, -0.05, 0.0, c, "xXzZ")


def esplanade():
    """The curved esplanade at the toe with its low wall, the power house of 1995, the valve chamber, the access road and the house
    against the dam on the right (orthophoto, photographs)."""
    ESP = [(-12.0, 6.0), (14.0, 3.8), (27.5, -1.2), (32.0, -11.0), (33.5, -20.5), (40.0, -31.0), (31.0, -48.0),
           (20.0, -48.5), (2.0, -44.0), (-12.0, -38.0)]
    R_ = ring_m(ESP)
    for a, b in dirs(ESP):
        with A.side(a, b):
            L = math.dist(a, b) / 2
            A.rect("arenisca", -L, L, -3.0, Y_ESP, FACE * 0.86, 0.0)
    A.deck("suelo", R_, Y_ESP, CONC * 1.06)
    for p, q in zip(ESP[2:6], ESP[3:7]):
        for a, b in [tuple(ring_m((p, q)))]:
            with A.side(a, b):
                L = math.dist(a, b) / 2
                A.bx("arenisca", -L - 0.1, L + 0.1, Y_ESP, Y_ESP + 0.9, -0.2, 0.2, CREST, "xXzZY")
    y = Y_ESP

    def block(P, y0, y1, band, bays, roof, plinth=True):
        """Ashlar between concrete slabs; band = (y0, y1) of the windows, recessed between posts."""
        w0, w1 = band
        for a, b in dirs(P):
            L = math.dist(a, b) / 2
            with A.side(a, b):
                A.rect("sillares", -L, L, y0, w0, HOUSE, 0.0)
                A.bx("hormigon", -L - 0.1, L + 0.1, w0 - 0.3, w0, -0.6, 0.18, CONC, "xXzZyY")
                A.rect("vidrio", -L + 0.3, L - 0.3, w0, w1, GLASS, -0.45)
                n = max(1, int(round(L * 2 / bays)))
                for u in np.linspace(-L, L, n + 1):
                    A.bx("hormigon", max(u - 0.22, -L), min(u + 0.22, L), w0, w1, -0.6, 0.0, CONC * 0.97, "xXzZ")
                for u in np.linspace(-L, L, 3 * n + 1):
                    A.bx("hierro", max(u - 0.04, -L), min(u + 0.04, L), w0, w1, -0.45, -0.38, IRON, "xXZ")
                A.bx("hierro", -L, L, (w0 + w1) / 2 - 0.04, (w0 + w1) / 2 + 0.04, -0.45, -0.38, IRON, "yYZ")
                if w1 < y1 - 0.05:
                    A.rect("sillares", -L, L, w1, y1, HOUSE, 0.0)
        g = grown(P, 0.55)
        A.mould("hormigon", A.grow(ring_m(P), 0.0), [(0.0, y1), (0.55, y1), (0.55, y1 + 0.55), (0.3, y1 + 0.75), (-0.2, y1 + 0.75), (-0.2, y1 + 0.45)], CONC * 1.02)
        A.deck("suelo", grown(P, 0.0), y1 + 0.45, roof)

    PH = [(17.5, -22.5), (36.9, -30.0), (27.5, -46.9), (12.5, -40.0)]
    block(PH, -3.0, y + 10.6, (y + 7.3, y + 9.8), 3.6, ROOF)
    PQ = [tuple(p) for p in PH]
    # the lower wing towards the dam
    c = np.mean(PH, axis=0)
    t = np.subtract(PH[1], PH[0]); t = t / np.linalg.norm(t)
    # the side of the main block that looks at the dam
    sides = sorted(zip(PQ, PQ[1:] + PQ[:1]), key=lambda s_: float(to_model(*np.mean(s_, axis=0))[1]))
    a, b = (np.asarray(v, float) for v in sides[0])
    d = (a + b) / 2 - c
    e = (b - a) / np.linalg.norm(b - a)
    nrm = np.array((-e[1], e[0])); nrm = nrm if np.dot(nrm, d) > 0 else -nrm
    if float(to_model(*a)[0]) > float(to_model(*b)[0]):
        a, b, e = b, a, -e
    W0, W1 = a + e * 8.0 + nrm * 0.1, b + nrm * 0.1
    block([tuple(W0), tuple(W1), tuple(W1 + nrm * 6.5), tuple(W0 + nrm * 6.5)], -1.0, y + 5.2, (y + 2.6, y + 4.6), 3.4, ROOF)
    # narrow slits in the ashlar, on the river side
    a2, b2 = [s_ for s_ in dirs(PH)][int(np.argmax([np.mean(s_, axis=0)[1] for s_ in dirs(PH)]))]
    with A.side(a2, b2):
        L = math.dist(a2, b2) / 2
        for u in np.linspace(-L + 3.5, L - 3.5, 4):
            A.recess("sillares", A.op(u, 0.35, y + 2.0, y + 5.2, 0), 0.4, HOUSE, HOUSE * 0.6, 0.0, 1, GLASS)
        A.bx("hormigon", -L - 1.0, L + 6.0, -3.0, y - 1.4, 0.0, 1.8, CONC * 0.92, "xXzZY")
        rail((a2[0], a2[1] + 1.8), (b2[0], b2[1] + 1.8), y - 1.4)
        A.prism("madera", 1.05, 1.05, 0.6, 2.7, (0.24, 0.45, 0.66), 14, L + 4.0, 1.6)                      # the blue outlet
    # the valve chamber near the face
    VC = [(11.2, -0.6), (21.2, -5.6), (18.8, -10.6), (8.8, -5.6)]
    block(VC, -1.0, y + 3.6, (y + 2.4, y + 3.2), 5.0, (0.60, 0.50, 0.42))
    # the house against the dam, on the right abutment
    HS = [(-85.0, -8.6), (-71.2, -8.6), (-71.2, 0.8), (-85.0, 0.8)]
    g = min(g_xz(x, z) for x, z in HS)
    y0, y1 = g - 2.0, g_xz(-78, 1.0) + 4.4
    with A.at(0):
        for a, b in outs(HS):
            with A.side(a, b):
                L = math.dist(a, b) / 2
                A.rect("sillares", -L, L, y0, y1, HOUSE, 0.0)
        with A.side(HS[3], HS[2]):
            for u in np.linspace(-5.4, 5.4, 5):
                A.recess("sillares", A.op(u, 0.55, y1 - 3.0, y1 - 0.7, 0), 0.35, HOUSE * 1.05, HOUSE * 0.6, 0.0, 1, GLASS)
        A.mould("hormigon", HS[::-1], [(0.0, y1), (0.5, y1), (0.5, y1 + 0.4), (0.0, y1 + 0.5)], CONC, ROOF)
        A.deck("suelo", HS[::-1], y1 + 0.5, ROOF)
    # the retaining walls that go down the hillside from it
    line = [(-71.0, -3.0), (-62.0, 5.5), (-53.5, 12.0), (-46.0, 12.5), (-43.5, 20.0)]
    for a, b in zip(line, line[1:]):
        n = max(1, int(math.dist(a, b) / 3.0))
        for k in range(n):
            u, v = np.add(a, np.subtract(b, a) * (k / n)), np.add(a, np.subtract(b, a) * ((k + 1) / n))
            h = sorted((g_xz(*u), g_xz(*v)))
            with A.side(tuple(u), tuple(v)):
                L = math.dist(u, v) / 2
                A.bx("mamposter", -L - 0.02, L + 0.02, h[0] - 3, h[1] + 1.6, -0.4, 0.4, FACE * 0.84, "xXzZY")
    for x, z, r, s_ in ((36.0, 6.5, 3.6, 1), (44.0, 16.0, 3.0, 2), (-68.0, 12.0, 3.2, 3), (-42.5, 26.0, 2.6, 4), (18.0, 24.0, 2.8, 5), (58.0, 17.0, 3.0, 6)):
        K.oak(x, z, g_xz(x, z) - 0.3, r, s_)


def g_xz(x, z):
    e, n = -x * math.cos(_h) + z * math.sin(_h), x * math.sin(_h) + z * math.cos(_h)
    return float(TW(e, n)) - E0


def footbridge(p, q, w, y, step, r, solid=False):
    """A deck between two world points on round piers, with its railings."""
    (a, b) = ring_m((p, q))
    with A.side(a, b):
        L = math.dist(a, b) / 2
        A.bx("hormigon", -L, L, y - 0.75, y, -w / 2, w / 2, CONC, "xXzZyY")
        A.bx("suelo", -L, L, y, y + 0.02, -w / 2 + 0.25, w / 2 - 0.25, CONC * 1.04, "Y")
    d = np.subtract(b, a) / math.dist(a, b)
    nn = np.array((-d[1], d[0])) * (w / 2 - 0.08)
    for k in (-1, 1):
        rail(tuple(np.add(a, nn * k)), tuple(np.add(b, nn * k)), y)
    for u in np.arange(step * 0.6, math.dist(a, b) - 4.0, step):
        x, z = np.add(a, d * u)
        y0 = min(g_xz(x, z) - 2.0, y - 4.0)
        A.prism("hormigon", r, r, max(y0, 18.0), y - 0.75, CONC * 0.97, 12, float(x), float(z))


def intake_tower():
    """The round intake tower in the reservoir: the drum, the gallery, the lantern of tall fins and the flat saucer roof; its long
    footbridge to the south-west shore; and the small gate platform by the north shore (orthophoto, photographs)."""
    x, z = (float(v) for v in to_model(-94.5, -20.0))
    y = Y_C + 0.8
    A.lat("hormigon", [(5.0, 20.0), (5.0, y - 1.2), (5.7, y - 0.5), (5.7, y), (4.0, y)], CONC, 28, x, z)
    A.lat("vidrio", [(4.1, y), (4.1, y + 5.6)], (0.24, 0.27, 0.28), 28, x, z)
    A.lat("hormigon", [(4.35, y), (4.35, y + 1.3), (4.1, y + 1.3)], CONC, 28, x, z)
    A.lat("hormigon", [(4.1, y + 5.3), (6.1, y + 5.75), (6.3, y + 6.0), (6.3, y + 6.3), (0.0, y + 6.75)], CONC * 0.98, 32, x, z)
    for k in range(20):
        with A.at(k * 18.0, x, z):
            A.bx("hormigon", -0.17, 0.17, y, y + 5.5, 4.0, 5.0, (0.86, 0.85, 0.81), "xXZ")
    for k in range(24):
        a0, a1 = 2 * math.pi * k / 24, 2 * math.pi * (k + 1) / 24
        P = [(x + 5.6 * math.cos(t), z + 5.6 * math.sin(t)) for t in (a0, a1)]
        rail(P[1], P[0], y)
    footbridge((-97.0, -26.0), (-140.0, -113.0), 3.7, y, 14.0, 0.75)
    # the gate platform by the shore
    def w(xm, zm):
        return (-xm * math.cos(_h) + zm * math.sin(_h), xm * math.sin(_h) + zm * math.cos(_h))
    P = [(92.6, -94.0), (95.4, -92.2), (88.6, -80.0), (85.6, -81.4)]
    with A.at(0):
        for a, b in outs(P):
            with A.side(a, b):
                L = math.dist(a, b) / 2
                A.rect("hormigon", -L, L, 26.0, y - 0.3, CONC * 0.95, 0.0)
            rail(a, b, y - 0.3)
        A.deck("suelo", P[::-1], y - 0.3, CONC)
        for t in (0.25, 0.5, 0.75):
            a = np.add(P[0], np.subtract(P[3], P[0]) * t) + np.array((1.3, 0.9))
            A.bx("hierro", a[0] - 0.5, a[0] + 0.5, y - 0.3, y + 0.9, a[1] - 0.5, a[1] + 0.5, STEEL, "xXzZY")
    footbridge(w(93.6, -86.0), w(122.0, -71.5), 1.3, y - 0.3, 9.0, 0.35)


def footprint():
    up, dn = [], []
    for s in np.linspace(S_S, S_N, 24):
        dd = np.linspace(0, 60, 80)
        g = ground(np.full(80, s), dd)
        ys = np.linspace(-5, Y_D, 300)
        face = np.interp(dd, d_dn(ys)[::-1], ys[::-1])
        below = np.where((face < g) & (dd > D0))[0]
        dt = float(dd[below[0]]) if len(below) else 45.0
        up.append(arch_xz(s, -4.0)); dn.append(arch_xz(s, dt + 2.0))
    return [[round(float(x), 1), round(float(z), 1)] for x, z in up + dn[::-1]]


def main():
    def go(ms, mat):
        for m in ms:
            c = np.asarray(m.c)[0] if hasattr(m, "c") else None
            K.put("hierro" if c is not None and np.allclose(c[:3], STEEL, atol=0.02) else mat, m)
    b = [place(m) for m in body(S_S, S_N)]
    go(b[:2] + b[3:], "arenisca")
    go(b[2:3], "suelo")
    road, rest = crest_furniture(S_S, S_N)
    go([place(m) for m in road], "suelo")
    go([place(m) for m in rest], "arenisca")
    go(spillway(), "hormigon")
    esplanade()
    intake_tower()
    A.save("Q8775374", footprint=footprint(), vary=0.05, freq=0.05)


if __name__ == "__main__":
    main()
