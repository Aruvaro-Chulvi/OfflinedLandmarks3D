#!/usr/bin/env python3
"""
Seat a model on the terrain it stands on (MODEL_SPEC §3.2): the building never bends; what takes up the
difference between the model and the ground is made for it.

    python tools/seat.py Q47476            # adds the seat to models/Q47476/model.glb and meta.json, then checks it
    python tools/seat.py Q47476 --check    # only the check (nothing written)

Run it after the model's generator (model_sources/…py) and after tools/terrain.py: it needs models/Q…/terrain.json,
the same detailed relief Offlined puts under the model. Running it again replaces the seat it added before.

Three zones:

  inside the outline   the model owns the ground. Offlined hides its terrain there (meta "ground_hole"), so the
                       model must cover all of it: open spots without a floor get one (node seat_floor), laid on
                       terrain.json; also those under a tree, an arch or a porch.
  the building         rigid. Where its lowest part stays above its edge (the terrain dips at the foot of a wall),
                       a plinth goes down to 1 m under the ground (node seat_plinth).
  the skirt            a band of SKIRT m around the outline (node seat_skirt, material "lm_skirt"): its inner edge
                       is glued to the model's ground at the outline and never moves; outwards it reaches the
                       terrain and goes on just under it. It is the only thing Offlined bends: each vertex carries in
                       TEXCOORD_0 (u = metres from the outline, negative inside; v = height of the model's ground at
                       the outline), and Offlined moves the outer part onto the terrain it really draws.

meta.json gets "seat" {"v", "skirt", "hole"} and "ground_hole" (rings in model metres: where Offlined hides the
terrain: the outline grown HOLE m, so the terrain overlaps the skirt and no seam shows).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glbtool  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

CELL = 1.0          # m: raster of the model seen from above
NEAR = 2.5          # m: a part whose bottom is this close to the terrain stands on it (walls, floors, trunks)
CLOSE = 2.0         # m: gaps between parts narrower than this are inside the outline
COURTYARD_MAX = 10000.0   # m²: an enclosed open space bigger than this (and mostly open) is not a courtyard
MIN_AREA = 150.0    # m²: smaller islands (a lone tree, a lamp post) stand on the terrain, no outline
BURIED = 0.2        # m: a part whose top is this far under the ground is not on the outline
EDGE = 2.5          # m
SUNK = 1.0          # m: the same for any part of a bridge or a dam, reached from outside (a foot under the reservoir)
RIM = 4.0           # m: how far in from the edge of the rock that is looked at
HOLE = 2.0          # m: the terrain is hidden this far out of the outline (the skirt is under it)
SKIRT = 8.0         # m: width of the skirt
STEP = 3.0          # m: skirt and plinth columns along the outline
ROWS = (-2.0, 0.0, 1.5, 4.0, SKIRT)            # m from the outline (negative: under the model; the inner row
#                                                 stops short where the model is thinner than that)
TER_FADE = 200.0    # m: Offlined blends terrain.json into its own relief over its last metres (fs-worker TER_FADE)
SINK = 0.15         # m: the skirt runs this far under the terrain
PLINTH_DEPTH = 1.0  # m: the plinth goes this far under the ground at the outline
UNDER = 0.8         # m: a surface up to this high over the terrain is the ground itself; higher, there must be a floor under it
STEP_OPEN = 0.8     # m: a step between two grounds higher than this, with no wall, gets one
FLOOR_DY = 0.04     # m: added floors sit this much above terrain.json
SLAB_OPEN = 0.3     # m: the same beside a floor laid here, which has no side of its own
UNDER_DY = -0.10    # m: and those under a tree or an arch, this much under it
SEAT_TRI_MAX = 20000   # or what the model leaves up to MODEL_TRI_MAX, if more
MODEL_TRI_MAX = 150000
SEAT_V = 1
DEFAULT_GROUND = (0.20, 0.18, 0.15)            # linear: dusty paving, if the model shows no ground of its own


def seat_budget(model_tris):
    """Triangles the seat may have: 20,000, or whatever the model leaves up to 150,000 if that is more."""
    return max(SEAT_TRI_MAX, MODEL_TRI_MAX - model_tris)


# natural rock, by the name of its node (the same names Offlined paints as rock)
ROCK_NODE = re.compile(r"^(rock|roca|rocks|rocas|cliff|crag|pena|peña)(_|$)", re.I)
ROCK_ALPHA = 0.75   # alpha of the skirt's colour where it goes on from rock (1 a floor, 0 the foot of a wall)


class SeatTooBig(Exception):
    pass


class SeatSkip(Exception):
    pass


# ── raster helpers (numpy, no scipy) ────────────────────────────────────────
def _disk(r):
    k = int(math.ceil(r))
    return [(dj, di) for dj in range(-k, k + 1) for di in range(-k, k + 1) if dj * dj + di * di <= r * r + 1e-9]


def _shift_or(a, offs):
    out = np.zeros_like(a)
    H, W = a.shape
    for dj, di in offs:
        out[max(0, dj):H + min(0, dj), max(0, di):W + min(0, di)] |= a[max(0, -dj):H + min(0, -dj), max(0, -di):W + min(0, -di)]
    return out


def dilate(a, r):
    return _shift_or(a, _disk(r / CELL)) if r > 0 else a.copy()


def erode(a, r):
    return ~dilate(~a, r)


def _flood(seed, allowed):
    """Cells of `allowed` 4-connected to `seed`. (Whole runs along the rows, then along the columns, until nothing
    changes: cell by cell took minutes on a big precinct.)"""
    out = seed & allowed
    runs = []
    for A in (allowed, allowed.T):
        wall = ~A
        ids = np.cumsum(wall.ravel()).reshape(A.shape) + np.arange(A.shape[0])[:, None]      # a run never goes on into the next row
        runs.append((ids, int(ids[-1, -1]) + 1))
    n = -1
    while n != (k := int(out.sum())):
        n = k
        for T_, (ids, m) in enumerate(runs):
            A, O = (allowed.T, out.T) if T_ else (allowed, out)
            hit = np.zeros(m, bool)
            hit[ids[O]] = True
            new = hit[ids] & A
            out = new.T if T_ else new
    return out.copy()


def fill_holes(m):
    border = np.zeros_like(m)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    return ~_flood(border, ~m)


def components(m):
    H, W = m.shape
    lab = np.zeros(m.shape, np.int32)
    n = 0
    sizes = [0]
    for j, i in zip(*np.nonzero(m)):
        if lab[j, i]:
            continue
        n += 1
        lab[j, i] = n
        q = deque([(j, i)])
        s = 0
        while q:
            a, b = q.popleft()
            s += 1
            for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= c < H and 0 <= d < W and m[c, d] and not lab[c, d]:
                    lab[c, d] = n
                    q.append((c, d))
        sizes.append(s)
    return lab, np.array(sizes)


def contours(m):
    """Boundary loops of a mask (cell corners, CCW around the inside with x right / z down), as lists of (i, j)."""
    H, W = m.shape
    p = np.zeros((H + 2, W + 2), bool)
    p[1:-1, 1:-1] = m
    nxt = {}

    def edge(a, b):
        nxt.setdefault(a, []).append(b)
    # directed edges with the inside on the left: walk around each inside cell's border where outside is across
    for j, i in zip(*np.nonzero(m)):
        jj, ii = j + 1, i + 1
        if not p[jj - 1, ii]:
            edge((i + 1, j), (i, j))          # top edge, right -> left
        if not p[jj + 1, ii]:
            edge((i, j + 1), (i + 1, j + 1))  # bottom edge, left -> right
        if not p[jj, ii - 1]:
            edge((i, j), (i, j + 1))          # left edge, top -> bottom
        if not p[jj, ii + 1]:
            edge((i + 1, j + 1), (i + 1, j))  # right edge, bottom -> top
    loops = []
    for s in list(nxt):
        while nxt[s]:
            loop, a, b = [s], s, nxt[s].pop()
            while b != s:
                loop.append(b)
                # two cells that touch only at a corner: two edges leave it, and the one of the same cell is taken
                # (one overwrote the other and the outline was cut short with a straight line: El Atazar)
                same = (b[0] + b[1] - a[1], b[1] - b[0] + a[0])
                out = nxt[b]
                a, b = b, out.pop(out.index(same) if same in out else -1)
            if len(loop) >= 4:
                loops.append(loop)
    return loops


def dp_simplify(P, tol):
    """Douglas–Peucker on a closed ring (array n×2)."""
    if len(P) < 4:
        return P
    # split at the two farthest points so a closed ring works
    i0 = 0
    i1 = int(np.argmax(np.sum((P - P[0]) ** 2, 1)))

    def rec(a, b, keep):
        if b <= a + 1:
            return
        seg = P[b % len(P)] - P[a]
        L = np.hypot(*seg) or 1e-9
        idx = np.arange(a + 1, b)
        q = P[idx % len(P)] - P[a]
        d = np.abs(q[:, 0] * seg[1] - q[:, 1] * seg[0]) / L
        k = int(np.argmax(d))
        if d[k] > tol:
            m = idx[k]
            keep.add(m % len(P))
            rec(a, m, keep)
            rec(m, b, keep)
    keep = {i0, i1}
    rec(i0, i1, keep)
    rec(i1, len(P) + i0, keep)
    return P[sorted(keep)]


def resample(P, step):
    """Closed ring → points every ~step m along it (arc length: short zigzags do not add columns)."""
    Q = np.vstack([P, P[:1]])
    seg = np.diff(Q, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(L)])
    tot = cum[-1]
    n = max(4, int(round(tot / step)))
    t = np.arange(n) * (tot / n)
    k = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(P) - 1)
    f = (t - cum[k]) / np.maximum(L[k], 1e-12)
    return P[k] + seg[k] * f[:, None]


def chaikin(P, n=1):
    for _ in range(n):
        Q = np.roll(P, -1, 0)
        P = np.vstack([0.75 * P + 0.25 * Q, 0.25 * P + 0.75 * Q]).reshape(2, -1, 2).transpose(1, 0, 2).reshape(-1, 2)
    return P


def ring_area(P):
    x, z = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z))


# ── the model seen from above ───────────────────────────────────────────────
class Raster:
    def __init__(self, scene, T, pad):
        lo, hi = glbtool.bounds(scene)
        # anchored to whole cells, so every raster of this model (seat and check) has the same cells
        self.x0, self.z0 = math.floor((lo[0] - pad) / CELL) * CELL, math.floor((lo[2] - pad) / CELL) * CELL
        self.W = int(math.ceil((hi[0] + pad - self.x0) / CELL)) + 1
        self.H = int(math.ceil((hi[2] + pad - self.z0) / CELL)) + 1
        cx = self.x0 + (np.arange(self.W) + 0.5) * CELL
        cz = self.z0 + (np.arange(self.H) + 0.5) * CELL
        X, Z = np.meshgrid(cx, cz)
        self.T = np.asarray(T(X, Z), float)
        sh = (self.H, self.W)
        self.near = np.zeros(sh, bool)       # a part standing on the ground covers it (floor, ground, wall line)
        self.cover = np.zeros(sh, bool)      # anything not vertical over it (floor, roof, canopy)
        self.ground = np.zeros(sh, bool)     # a surface at the ground or under it: nothing is missing there
        self.wall = np.zeros(sh, bool)       # the line of a wall standing on the ground
        self.gtop = np.full(sh, -np.inf)     # the highest surface that is ground (see UNDER)
        self.face = np.zeros(sh, np.uint64)  # the metres of height (bit 0 = 48 m under the terrain) with a wall or a steep face
        self.floor_y = np.full(sh, np.inf)   # the model's own ground (up-facing, near the terrain)
        self.floor_c = np.zeros(sh + (3,))
        self.low = np.full(sh, np.inf)       # lowest part of the model there
        self.top = np.full(sh, -np.inf)      # and the highest
        self.rock = np.zeros(sh, bool)       # natural rock (a node named rock…) is what shows there
        self.low_c = np.zeros(sh + (3,))

    def ij(self, x, z):
        return np.floor((np.asarray(x) - self.x0) / CELL).astype(int), np.floor((np.asarray(z) - self.z0) / CELL).astype(int)

    def bits(self, j, i, y0, y1):
        """One bit per metre between two heights, seen from the terrain of the cell."""
        a = np.clip(np.floor(y0 - self.T[j, i] + 48.5), 0, 63).astype(np.uint64)
        b = np.clip(np.floor(y1 - self.T[j, i] + 48.5), 0, 63).astype(np.uint64)
        one = np.uint64(1)
        return np.where(b > a, (one << b) - (one << a), np.uint64(0)).astype(np.uint64)

    def _best(self, c, y, sign):
        """For each cell in `c`, the first sample with the lowest (sign 1) or highest (-1) y: cells, sample numbers."""
        o = np.lexsort((np.arange(len(c)), sign * y, c))
        first = np.r_[True, c[o][1:] != c[o][:-1]]
        return c[o][first], o[first]

    def add(self, pos, idx, col, rock=False, ground=False):
        """All the triangles of a part, in blocks (one by one, a big precinct took minutes)."""
        P = pos[idx].astype(float)                       # n×3×3
        C = col[idx][:, :, :3].mean(1) if col is not None else np.full((len(idx), 3), 0.5)
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        ln = np.linalg.norm(n, axis=1)
        ny = np.abs(n[:, 1]) / np.maximum(ln, 1e-12)
        ok = ln > 1e-9
        self._walls(P, C, np.nonzero(ok & (ny < 0.15))[0], rock)
        flat = np.nonzero(ok & (ny >= 0.15))[0]
        up = n[:, 1] / np.maximum(ln, 1e-12)
        wide = (up > 0.95) & (ln > 8.0)                  # a level piece of 4 m² or more: a ground a little higher than the relief
        floor = (up > 0.5) | ((ny > 0.5) & (col is not None))
        lo, hi = P.min(1), P.max(1)
        i0, j0 = self.ij(lo[:, 0], lo[:, 2])
        i1, j1 = self.ij(hi[:, 0], hi[:, 2])
        i0, j0 = np.maximum(i0, 0), np.maximum(j0, 0)
        i1, j1 = np.minimum(i1, self.W - 1), np.minimum(j1, self.H - 1)
        flat = flat[(i0[flat] <= i1[flat]) & (j0[flat] <= j1[flat])]
        size = (i1 - i0 + 1) * (j1 - j0 + 1)
        cum = np.cumsum(size[flat]) // 2000000
        for blk in np.split(flat, np.nonzero(np.diff(cum))[0] + 1) if len(flat) else []:
            self._flats(P, C, blk, i0, j0, i1, size, ny, floor, lo[:, 1], hi[:, 1], rock, ground, wide)

    def _walls(self, P, C, T_, rock):
        """Wall-like triangles: their line seen from above."""
        for s in range(0, len(T_), 20000):
            t = T_[s:s + 20000]
            U = P[t][:, [0, 1, 2]].reshape(-1, 3)
            V = P[t][:, [1, 2, 0]].reshape(-1, 3)
            tt = np.repeat(t, 3)
            k = np.maximum(1, (np.hypot(V[:, 0] - U[:, 0], V[:, 2] - U[:, 2]) / (CELL * 0.5)).astype(int))
            e = np.repeat(np.arange(len(k)), k + 1)
            f = (np.arange(len(e)) - np.repeat(np.cumsum(k + 1) - (k + 1), k + 1)) / k[e]
            i, j = self.ij(U[e, 0] + (V[e, 0] - U[e, 0]) * f, U[e, 2] + (V[e, 2] - U[e, 2]) * f)
            ok = (i >= 0) & (j >= 0) & (i < self.W) & (j < self.H)
            i, j, tr = i[ok], j[ok], tt[e[ok]]
            if not len(i):
                continue
            ya, yb = P[tr][:, :, 1].min(1), P[tr][:, :, 1].max(1)
            Tc = self.T[j, i]
            for arr, m in ((self.near, ya <= Tc + NEAR), (self.wall, ya <= Tc + 0.5)):
                arr[j[m], i[m]] = True
            np.bitwise_or.at(self.face, (j, i), self.bits(j, i, ya, yb))
            c = j * self.W + i
            self._ends(c, ya, yb, C[tr], rock)

    def _ends(self, c, ya, yb, col, rock):
        cc, k = self._best(c, yb, -1)
        m = yb[k] > self.top.flat[cc]
        self.rock.flat[cc[m]] = rock
        self.top.flat[cc[m]] = yb[k][m]
        cc, k = self._best(c, ya, 1)
        m = ya[k] < self.low.flat[cc]
        self.low.flat[cc[m]] = ya[k][m]
        self.low_c.reshape(-1, 3)[cc[m]] = col[k][m]

    def _flats(self, P, C, t, i0, j0, i1, size, ny, floor, ylo, yhi, rock, ground, wide):
        """Floors, roofs, slopes: the cells whose centre they cover (a sliver smaller than a cell: its own)."""
        s = size[t]
        r = np.repeat(np.arange(len(t)), s)
        q = np.arange(len(r)) - np.repeat(np.cumsum(s) - s, s)
        w = (i1 - i0 + 1)[t][r]
        ii, jj = i0[t][r] + q % w, j0[t][r] + q // w
        A, B, D = P[t, 0], P[t, 1], P[t, 2]
        det = (B[:, 2] - D[:, 2]) * (A[:, 0] - D[:, 0]) + (D[:, 0] - B[:, 0]) * (A[:, 2] - D[:, 2])
        good = np.abs(det) >= 1e-12
        det = np.where(good, det, 1.0)
        px = self.x0 + (ii + 0.5) * CELL - D[r, 0]
        pz = self.z0 + (jj + 0.5) * CELL - D[r, 2]
        w1 = ((B[:, 2] - D[:, 2])[r] * px + (D[:, 0] - B[:, 0])[r] * pz) / det[r]
        w2 = ((D[:, 2] - A[:, 2])[r] * px + (A[:, 0] - D[:, 0])[r] * pz) / det[r]
        w3 = 1 - w1 - w2
        ins = (w1 >= -1e-6) & (w2 >= -1e-6) & (w3 >= -1e-6) & good[r]
        y = (w1 * A[r, 1] + w2 * B[r, 1] + w3 * D[r, 1])[ins]
        ii, jj, r = ii[ins], jj[ins], r[ins]
        lone = np.nonzero(good & ~np.isin(np.arange(len(t)), r))[0]
        if len(lone):
            M_ = P[t[lone]].mean(1)
            a, b = self.ij(M_[:, 0], M_[:, 2])
            m = (a >= 0) & (b >= 0) & (a < self.W) & (b < self.H)
            ii, jj = np.r_[ii, a[m]], np.r_[jj, b[m]]
            y, r = np.r_[y, M_[m, 1]], np.r_[r, lone[m]]
        if not len(y):
            return
        k = t[r]
        Tc = self.T[jj, ii]
        c = jj * self.W + ii
        self.cover[jj, ii] = True
        gr = (y <= Tc + UNDER) | ground | (wide[k] & (y <= Tc + NEAR))
        self.ground[jj[gr], ii[gr]] = True
        np.maximum.at(self.gtop, (jj[gr], ii[gr]), y[gr])
        m = gr & (ny[k] < 0.7)
        if m.any():
            dy = CELL * np.sqrt(1 - ny[k[m]] ** 2) / ny[k[m]]
            np.bitwise_or.at(self.face, (jj[m], ii[m]), self.bits(jj[m], ii[m], np.maximum(y[m] - dy, ylo[k[m]]), np.minimum(y[m] + dy, yhi[k[m]])))
        st = y <= Tc + NEAR
        self.near[jj[st], ii[st]] = True
        self._ends(c, y, y, C[k], rock)
        fl = np.nonzero(floor[k] & st & (y >= Tc - 8.0))[0]
        if len(fl):
            cc, b = self._best(c[fl], y[fl], 1)
            m = y[fl][b] < self.floor_y.flat[cc]
            self.floor_y.flat[cc[m]] = y[fl][b][m]
            self.floor_c.reshape(-1, 3)[cc[m]] = C[k][fl][b][m]


def nearest_fill(valid, values):
    """For every cell, the value of the nearest valid cell (BFS, 8-connected). values: H×W×k."""
    H, W = valid.shape
    out = values.copy()
    seen = valid.copy()
    q = deque(zip(*np.nonzero(valid)))
    while q:
        j, i = q.popleft()
        for a, b in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1), (j + 1, i + 1), (j - 1, i - 1), (j + 1, i - 1), (j - 1, i + 1)):
            if 0 <= a < H and 0 <= b < W and not seen[a, b]:
                seen[a, b] = True
                out[a, b] = out[j, i]
                q.append((a, b))
    return out, seen


# ── geometry of the seat ────────────────────────────────────────────────────
def smooth01(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def skirt_y(d, y_in, Tp):
    """Height of a skirt vertex: glued to the model's ground at the outline, down/up to the terrain, then just under it."""
    if d < 0:
        return y_in - SINK
    if d == 0:
        return y_in - 0.02
    Lt = float(np.clip(2 * abs(y_in - Tp), 3.0, SKIRT))
    s = float(smooth01(min(d / Lt, 1.0)))
    return y_in + (Tp - SINK - y_in) * s


BARE_EARTH = ("ign", "usgs")      # terrain.json sources that are the bare ground (tools/terrain.py)


def bare_earth(qid):
    """Is the model's terrain.json the bare ground (no bridges, no water surface raised by the piers)?"""
    p = ROOT / "models" / qid / "terrain.json"
    return p.is_file() and json.loads(p.read_text("utf-8")).get("source") in BARE_EARTH


def seat(qid, write=True, step=STEP, lean=0.0):
    global CELL
    d = ROOT / "models" / qid
    meta = json.loads((d / "meta.json").read_text("utf-8"))
    # a bridge, a dam or a pier ("ground_fit": false) is seated too, but only where it stands on the ground: its
    # abutments, piers, anchorages, the wings of a dam. The outline is what stands within NEAR m of terrain.json
    # (a bare-earth relief: MDT05, 3DEP), so the deck and the arches over the river or the valley stay out of it
    if meta.get("ground_fit") is False and meta.get("seat_skip"):
        raise SeatSkip(f"{qid}: not seated (\"seat_skip\": {meta['seat_skip']})")
    if meta.get("ground_fit") is False and not bare_earth(qid):
        raise SeatSkip(f"{qid}: a bridge, dam or pier is seated only on a bare-earth terrain.json (IGN MDT05, USGS "
                       f"3DEP); its terrain is a 30 m one, which has the river, the deck "
                       f"and the piers in it")
    if meta.get("ground") != "keep":
        # a model made for flat ground: seated like the rest, y = 0 on the ground at ground_at (its origin unless set)
        meta["ground"] = "keep"
    if not (d / "terrain.json").is_file():
        raise SystemExit(f"{qid}: no terrain.json (run tools/terrain.py {qid})")
    T = terrain_height(qid)
    src = d / "model.glb"
    raw = src.read_bytes()
    g, binc = glbtool._chunks(raw)
    g, binc = strip_seat(g, binc)
    scene = glbtool.read_glb(src)
    prims = [p for p in scene["prims"] if not p["node"].startswith("seat_")]
    scene["prims"] = prims
    # terrain.json must reach past the whole model, its skirt and the TER_FADE m where Offlined blends it into its
    # own relief: beyond, Offlined draws a different ground and the seat would stand on one it never shows
    half = -float(json.loads((d / "terrain.json").read_text("utf-8"))["x0"])
    gx, gz = meta.get("ground_at") or [0, 0]
    need = max(abs(float(v)) for p in prims for v in (p["pos"][:, 0].min() - gx, p["pos"][:, 0].max() - gx,
                                                     p["pos"][:, 2].min() - gz, p["pos"][:, 2].max() - gz)) + SKIRT + TER_FADE
    if need > half:
        raise SystemExit(f"{qid}: terrain.json reaches {half:.0f} m from the model's origin and it needs {need:.0f} m: set "
                         f"\"terrain_radius\": {math.ceil(need / 100) * 100} in meta.json and run tools/terrain.py {qid} again")

    R = Raster(scene, T, pad=SKIRT + HOLE + 4)
    for p in prims:
        R.add(p["pos"], p["idx"], p["col"], bool(ROCK_NODE.match(p["node"] or "")))

    # the outline: what stands on the ground, gaps under CLOSE closed, courtyards inside, small islands out
    # (a bridge or a dam: no gap is closed, each pier stands on its own: closed, the space under a low arch would be
    # inside the outline and the plinth would wall it up from the arch down)
    # a cell where the whole model is under the ground (the rim of a rock tucked under a beach) is the terrain's: with it
    # inside, the terrain was cut there and the skirt climbed out of a ditch around the rock
    # (only natural rock, and only its rim: a slope the model carves a little lower than the relief is still the model's)
    rim = dilate(~erode(dilate(R.near, CLOSE), CLOSE), RIM)
    stands = R.near & ~(rim & R.rock & (R.top < R.T - BURIED))
    sunk = np.zeros_like(R.near)
    if meta.get("ground_fit") is False:
        # the foot of a dam widens under the water: with it inside, the reservoir was cut there (El Atazar)
        sunk = R.near & _flood(~R.near, ~R.near | (R.top < R.T - SUNK))
        stands &= ~sunk
    M = stands.copy() if meta.get("ground_fit") is False else erode(dilate(stands, CLOSE), CLOSE)
    # what the outline closes in: a courtyard (small, or mostly covered by the model) is the model's; a big open
    # precinct (the park inside the walls of the Temple of Heaven, a town inside its walls) stays the map's terrain
    inner = fill_holes(M) & ~M
    if inner.any():
        lab_i, sizes_i = components(inner)
        for k in range(1, len(sizes_i)):
            cells = lab_i == k
            if sizes_i[k] * CELL * CELL < COURTYARD_MAX or R.cover[cells].mean() > 0.5:
                M |= cells
    lab, sizes = components(M)
    big = np.nonzero(sizes * CELL * CELL >= MIN_AREA)[0]
    big = big[big > 0]
    if not len(big) and len(sizes) > 1:                   # a small landmark (a gate, an arch, a lighthouse): its parts
        big = np.nonzero(sizes >= 0.3 * sizes[1:].max())[0]
        big = big[big > 0]
    M = np.isin(lab, big)
    min_ring = min(MIN_AREA, float(M.sum()) * CELL * CELL) * 0.5

    # the model's ground everywhere (nearest), for colours and heights at the edge
    has_floor = np.isfinite(R.floor_y)
    fc, _ = nearest_fill(has_floor, R.floor_c) if has_floor.any() else (np.tile(np.array(DEFAULT_GROUND), R.T.shape + (1,)), None)
    if not has_floor.any():
        fc = np.broadcast_to(np.array(DEFAULT_GROUND), R.T.shape + (3,)).copy()

    parts = []

    def floors(open_, RR, FC, outside=False, free=None, dy=FLOOR_DY):
        """Floors over the cells open to the sky (no floor, no roof, no canopy), laid on terrain.json. Those outside the
        outline join the skirt (as its outer edge: Offlined lays them on the terrain it draws, in the colour of its map);
        as grey slabs they stuck out of the foot of the walls on a slope (Alhambra, north front).
        `free`: cells a slab may run on under, hidden by a ground that is there already (fewer, larger slabs)."""
        if not open_.any():
            return 0
        Fv, Ff, Fc = [], [], []
        done = np.zeros_like(open_)
        want, open_ = open_, open_ if free is None else open_ | free
        for j, i in zip(*np.nonzero(want)):
            if done[j, i]:
                continue
            w = 1
            while w < 32 and i + w < RR.W and open_[j, i + w] and not done[j, i + w]:
                w += 1
            h = 1
            while h < 32 and j + h < RR.H and open_[j + h, i:i + w].all() and not done[j + h, i:i + w].any():
                h += 1
            done[j:j + h, i:i + w] = True
            if w * h * CELL * CELL <= lean / 4:              # (small steps go first: they show less)
                continue
            xa, xb = RR.x0 + i * CELL, RR.x0 + (i + w) * CELL
            za, zb = RR.z0 + j * CELL, RR.z0 + (j + h) * CELL
            q = np.array([[xa, za], [xb, za], [xb, zb], [xa, zb]])
            y = np.asarray(T(q[:, 0], q[:, 1]), float) + dy
            if free is not None:
                # under every ground it runs on under (the slab is flat, they are not)
                u, v = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
                flat = (y[0] * (1 - u) + y[1] * u) * (1 - v) + (y[3] * (1 - u) + y[2] * u) * v
                y -= max(0.0, float(np.where(free[j:j + h, i:i + w], flat - RR.gtop[j:j + h, i:i + w] + 0.25, -9.0).max()))
            slab[j:j + h, i:i + w] = np.where(want[j:j + h, i:i + w], float(y.mean()), slab[j:j + h, i:i + w])
            b = len(Fv)
            Fv += [(q[k, 0], y[k], q[k, 1]) for k in range(4)]
            Ff += [(b, b + 2, b + 1), (b, b + 3, b + 2)]          # facing up (z grows southwards: check below)
            c = FC[j:j + h, i:i + w].reshape(-1, 3).mean(0)
            Fc += [c] * 4
        if not Ff:
            return 0
        Fv = np.array(Fv)
        Ff = np.array(Ff)
        nrm = np.cross(Fv[Ff[:, 1]] - Fv[Ff[:, 0]], Fv[Ff[:, 2]] - Fv[Ff[:, 0]])
        flip = nrm[:, 1] < 0
        Ff[flip] = Ff[flip][:, ::-1]
        k = next((k for k, p in enumerate(parts) if p[0] == "seat_skirt"), None) if outside else None
        if k is not None:
            name, V, F, C, U, mat = parts[k]
            Y = Fv[:, 1] - dy
            Fv[:, 1] = Y - SINK
            parts[k] = (name, np.vstack([V, Fv]), np.vstack([F, Ff + len(V)]),
                        np.vstack([C, np.hstack([np.array(Fc), np.zeros((len(Fv), 1))])]),
                        np.vstack([U, np.stack([np.full(len(Fv), SKIRT), Y], 1)]), mat)
        else:
            parts.append(("seat_floor", Fv, Ff, np.array(Fc), None, "stone"))
        return len(Ff)

    def steps(G, RR, FC, hid, laid):
        """A wall between two neighbouring grounds of different height, where the model left the step open.
        Under a wall between them too: a retaining wall need not reach down to the lower ground (the Generalife)."""
        if meta.get("seat_steps") is False:                       # an overhang: the rock above and the floor below it are not a step
            return 0
        Wv, Wf, Wc = [], [], []
        fa = RR.face.copy()
        for ax in (0, 1):                                  # the wall may stand in the next cell
            for s in (1, -1):
                fa |= np.roll(RR.face, s, ax)
        G = G.copy()
        for _ in range(2):                                 # the cells of a wall take the lowest ground beside them
            near = np.full(G.shape, np.inf)
            for ax, s in ((0, 1), (0, -1), (1, 1), (1, -1)):
                N = np.roll(G, s, ax)
                near = np.minimum(near, np.where(np.isfinite(N), N, np.inf))
            m = ~np.isfinite(G) & hid & np.isfinite(near)
            G[m] = near[m]
        least = np.where(laid, SLAB_OPEN, STEP_OPEN)
        J, I = np.mgrid[0:RR.H, 0:RR.W]
        for ax in (0, 1):
            La, Lb = (least[:, :-1], least[:, 1:]) if ax == 0 else (least[:-1].T, least[1:].T)
            Ga, Gb = (G[:, :-1], G[:, 1:]) if ax == 0 else (G[:-1].T, G[1:].T)
            cut = (lambda A: A[:, :-1]) if ax == 0 else (lambda A: A[:-1].T)
            with np.errstate(invalid="ignore"):
                low, up_ = np.minimum(Ga, Gb), np.maximum(Ga, Gb)
                e = np.isfinite(low) & np.isfinite(up_)
                e &= np.where(e, up_, 0) - np.where(e, low, 0) > np.minimum(La, Lb)
                small = e & (up_ - low <= STEP_OPEN)        # too low for the test by metres below
                want = RR.bits(cut(J), cut(I), np.where(e, low + 0.5, 0), np.where(e, up_ - 0.5, 0))
                e &= small | ((want & ~cut(fa)) != 0)
            e = e.T                                        # [line, along]
            low, up_ = low.T, up_.T
            for k, line in enumerate(e):
                i = 0
                while i < len(line):
                    if not line[i]:
                        i += 1
                        continue
                    a = i
                    while i < len(line) and line[i] and i - a < 8 and abs(up_[k, i] - up_[k, a]) < 0.5:
                        i += 1
                    c0 = (RR.x0 if ax == 0 else RR.z0) + (k + 1) * CELL
                    s0, s1 = [(RR.z0 if ax == 0 else RR.x0) + q * CELL for q in (a, i)]
                    y0, ya, yb = low[k, a:i].min() - 0.3, up_[k, a], up_[k, i - 1]
                    if (s1 - s0) * (max(ya, yb) - y0 - 0.3) <= lean:
                        continue
                    b = len(Wv)
                    Wv += [(c0, y, s) if ax == 0 else (s, y, c0) for s, y in ((s0, y0), (s1, y0), (s1, yb), (s0, ya))]
                    Wf += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
                    Wc += [(FC[a, k] if ax == 0 else FC[k, a]) * 0.85] * 4
        if not Wv:
            return 0
        Wv, Wc = np.array(Wv), np.array(Wc)
        k = next((k for k, p in enumerate(parts) if p[0] == "seat_plinth"), None)
        if k is None:
            parts.append(("seat_plinth", Wv, np.array(Wf), Wc, None, "stone"))
        else:
            name, V, F, C, U, mat = parts[k]
            parts[k] = (name, np.vstack([V, Wv]), np.vstack([F, np.array(Wf) + len(V)]), np.vstack([np.asarray(C)[:, :3], Wc]), U, mat)
        return len(Wf)

    # 2) the outline as smooth rings, columns every STEP m with their outward normal
    rings = []
    for loop in contours(M):
        P = np.array([(R.x0 + i * CELL, R.z0 + j * CELL) for i, j in loop], float)
        P = dp_simplify(P, 1.5 * CELL)
        P = chaikin(P, 2)
        if abs(ring_area(P)) < min_ring:
            continue
        rings.append(resample(P, step))
    if not rings:
        raise SeatSkip(f"{qid}: nothing it stands on is wide enough for an outline (each part under "
                       f"{MIN_AREA:.0f} m²): it stands as it is; add \"seat_skip\" to meta.json")
    # boundary samples (dense, of the outline itself, not the smoothed rings) for distances out of it
    raw = [np.array([(R.x0 + i * CELL, R.z0 + j * CELL) for i, j in loop], float) for loop in contours(M)]
    B = np.vstack([resample(r, 0.5) for r in raw]) if raw else np.zeros((0, 2))

    def dist_out(Q):
        out = np.empty(len(Q))
        for s in range(0, len(Q), 2048):
            q = Q[s:s + 2048]
            out[s:s + 2048] = np.sqrt(((q[:, None, :] - B[None]) ** 2).sum(-1)).min(1)
        return out

    def in_M(Q):
        i, j = R.ij(Q[:, 0], Q[:, 1])
        ok = (i >= 0) & (j >= 0) & (i < R.W) & (j < R.H)
        r = np.zeros(len(Q), bool)
        r[ok] = M[j[ok], i[ok]]
        return r

    def at(F, Q):
        i, j = R.ij(Q[:, 0], Q[:, 1])
        i = np.clip(i, 0, R.W - 1)
        j = np.clip(j, 0, R.H - 1)
        return F[j, i]

    wet = dilate(sunk, SKIRT) if sunk.any() else sunk     # by a sunken foot: the face of a dam is no floor to go on from
    Sv, Sf, Sc, Su = [], [], [], []
    Pv, Pf, Pc, Pr = [], [], [], []
    stats = {"edge_floor": 0, "edge_wall": 0, "plinth_cols": 0, "sunken_edge": 0, "deep_cols": 0}
    for r in rings:
        n = len(r)
        tng = np.roll(r, -1, 0) - np.roll(r, 1, 0)
        nrm = np.stack([tng[:, 1], -tng[:, 0]], 1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        # outward: a step along the normal must leave the outline
        probe = in_M(r + nrm * 1.2)
        if probe.mean() > 0.5:
            nrm = -nrm
        # smooth the normals a little (fewer folds at inner corners)
        nrm = (np.roll(nrm, 1, 0) + 2 * nrm + np.roll(nrm, -1, 0))
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        # the smoothing may have taken a column out of the outline: back onto it, or a slit opens between the model
        # and the skirt (and the hidden terrain shows the void)
        r = r.copy()
        out_ = ~in_M(r - nrm * 0.3)
        if out_.any():
            r[out_] -= nrm[out_] * (dist_out(r[out_]) + 0.5)[:, None]
        # how deep the inner row can go: up to -ROWS[0] m, never through to the other side of a thin part
        inner = np.full(n, -ROWS[0])
        for k in range(n):
            for dd in np.arange(0.25, -ROWS[0] + 1e-6, 0.25):
                if not in_M((r[k] - nrm[k] * dd)[None])[0]:
                    inner[k] = max(0.3, dd - 0.5)
                    break
        Tb = np.asarray(T(r[:, 0], r[:, 1]), float)
        # the model's ground just inside the edge
        y_in = Tb.copy()
        is_floor = np.zeros(n, bool)
        c_in = np.zeros((n, 3))
        low_b = np.full(n, np.inf)
        deep = np.full(n, np.nan)                # the model's ground there, where it lies well under the terrain
        is_rock = np.zeros(n, bool)
        lowc = np.zeros((n, 3))
        for k in range(n):
            ins = r[k] - nrm[k] * np.array([[0.5], [1.0], [1.5]])
            fy = at(R.floor_y, ins)
            okf = np.isfinite(fy)
            if okf.any() and abs(fy[okf].min() - Tb[k]) <= 0.75 and not at(wet, r[k][None])[0]:
                y_in[k] = fy[okf].min()
                is_floor[k] = True
                stats["edge_floor"] += 1
            else:
                stats["edge_wall"] += 1
                if okf.any() and fy[okf].min() < Tb[k] - 0.75:
                    stats["sunken_edge"] += 1
            tp = at(R.top, r[k] - nrm[k] * np.array([[1.0], [1.5], [2.0], [3.0]]))
            tp = tp[np.isfinite(tp)]
            if len(tp) and tp.max() < Tb[k] - 0.75 and not is_floor[k]:
                deep[k] = tp.min()
            c_in[k] = at(fc, ins[:2]).mean(0)
            is_rock[k] = bool(at(R.rock, ins).any())
            lw = at(R.low, ins[:2])
            if np.isfinite(lw.min()) and lw.min() > y_in[k] + 2.5:
                # only something high up here (the eaves of a house): its wall stands a little further in, and a plinth
                # up to the eaves would be a wedge across the façade
                far_ = r[k] - nrm[k] * np.array([[0.5], [1.0], [1.5], [2.0], [2.5]])
                lf = at(R.low, far_)
                if lf.min() < min(y_in[k] + 0.5, lw.min()) or lf.min() < lw.min() - 2.5:
                    ins, lw = far_, lf
            kk = int(np.argmin(lw))
            low_b[k] = lw[kk]
            if np.isfinite(lw[kk]) and lw[kk] > y_in[k] + 2.5 and at(R.top, ins[kk:kk + 1])[0] - lw[kk] < max(2.0, 0.35 * (lw[kk] - y_in[k])):
                low_b[k] = np.inf         # a cornice or the edge of a roof, thin and high: not a wall that falls short
            lowc[k] = at(R.low_c, ins[kk:kk + 1])[0]
        # skirt rows
        cols = []
        for k in range(n):
            col = []
            for dd in ROWS:
                if dd < 0:
                    dd = -float(inner[k])
                p = r[k] + nrm[k] * dd
                if dd > 0:
                    # slide onto the distance dd from the outline, but never far from where the normal puts it (in a
                    # tight corner the distance barely grows and the slide would throw a spike out)
                    p0 = p.copy()
                    for _ in range(3):
                        e = dd - dist_out(p[None])[0]
                        p = p + nrm[k] * e * 0.8
                    off = p - p0
                    L_ = float(np.hypot(*off))
                    if L_ > 0.5 * dd:
                        p = p0 + off * (0.5 * dd / L_)
                Tp = float(T(p[0], p[1]))
                col.append((p[0], skirt_y(dd, y_in[k], Tp), p[1], dd))
            cols.append(col)
        b0 = len(Sv)
        nr = len(ROWS)
        for k in range(n):
            for q, (x, y, z, dd) in enumerate(cols[k]):
                Sv.append((x, y, z))
                Su.append((dd, y_in[k]))
                # alpha: 1 where the skirt goes on from a floor of the model, 0 at the foot of a wall (Offlined paints
                # the skirt with the colour of its map there, and blends into it over the hole where it goes on a floor)
                Sc.append(np.r_[c_in[k] * (1.0 - 0.06 * min(1.0, max(0.0, dd) / SKIRT)), ROCK_ALPHA if is_rock[k] else 1.0 if is_floor[k] else 0.0])
        for k in range(n):
            k2 = (k + 1) % n
            for q in range(nr - 1):
                a, b, c, e = b0 + k * nr + q, b0 + k * nr + q + 1, b0 + k2 * nr + q + 1, b0 + k2 * nr + q
                Sf += [(a, b, c), (a, c, e)]
        # where the model's ground lies under the terrain (a moat, a sunken court), a wall from the skirt's inner edge
        # down to it: open, the sky showed through the step
        for k in range(n):
            k2 = (k + 1) % n
            if not (np.isfinite(deep[k]) and np.isfinite(deep[k2])) or at(wet, np.array([r[k], r[k2]])).any():
                continue
            pa, pb = cols[k][0], cols[k2][0]
            b = len(Pv)
            Pv += [(pa[0], deep[k] - 0.4, pa[2]), (pb[0], deep[k2] - 0.4, pb[2]), (pb[0], pb[1], pb[2]), (pa[0], pa[1], pa[2])]
            Pc += [c_in[k] * 0.85] * 4
            Pf += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
            Pr += [bool(is_rock[k] and is_rock[k2])] * 2
            stats["deep_cols"] += 1
        # plinth where the model's lowest part stays above the skirt's inner edge
        need = np.isfinite(low_b) & (low_b > y_in - SINK + 0.05)
        if meta.get("seat_plinth") is False:                      # a wall founded deep: nothing to fill
            need[:] = False
        stats["plinth_cols"] += int(need.sum())
        for k in range(n):
            k2 = (k + 1) % n
            if not (need[k] or need[k2]):
                continue
            top = [max(low_b[k], y_in[k]) + 0.05 if np.isfinite(low_b[k]) else y_in[k], max(low_b[k2], y_in[k2]) + 0.05 if np.isfinite(low_b[k2]) else y_in[k2]]
            # one column hangs high up and the next one stands on the ground: that is an eave ending at a wall, not a
            # foot in the air, and closing it would draw a wedge across the wall
            if need[k] != need[k2] and max(top[0] - y_in[k], top[1] - y_in[k2]) > 2.5:
                continue
            # both hang higher than a foot in the air ever does: eaves or an overhang, open underneath
            if min(top[0] - y_in[k], top[1] - y_in[k2]) > 4.5:
                continue
            bot = [y_in[k] - PLINTH_DEPTH, y_in[k2] - PLINTH_DEPTH]
            # a hand's breadth out of the outline, so it shows in front of what it closes
            pa = r[k] + nrm[k] * 0.05
            pb = r[k2] + nrm[k2] * 0.05
            b = len(Pv)
            Pv += [(pa[0], bot[0], pa[1]), (pb[0], bot[1], pb[1]), (pb[0], top[1], pb[1]), (pa[0], top[0], pa[1])]
            cc = (lowc[k] if np.isfinite(low_b[k]) else c_in[k]) * 0.85
            Pc += [cc] * 4
            Pf += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
            Pr += [bool(is_rock[k] and is_rock[k2])] * 2
    if Sv:
        Sv = np.array(Sv)
        Sf = np.array(Sf)
        if sunk.any():                                    # and no skirt there: it showed through the water in splinters
            Sf = Sf[~at(sunk & ~M, Sv[Sf][:, :, [0, 2]].mean(1))]
        nrm = np.cross(Sv[Sf[:, 1]] - Sv[Sf[:, 0]], Sv[Sf[:, 2]] - Sv[Sf[:, 0]])
        flip = nrm[:, 1] < 0
        Sf[flip] = Sf[flip][:, ::-1]
        parts.append(("seat_skirt", Sv, Sf, np.array(Sc), np.array(Su), "lm_skirt"))
    if Pv:
        Pv = np.array(Pv)
        Pf = np.array(Pf)
        Pr = np.array(Pr)
        # under a rock it is rock too (Offlined paints "seat_rock" like the model's own), not a wall of masonry
        for name, sel in (("seat_plinth", ~Pr), ("seat_rock", Pr)):
            if sel.any():
                used, inv = np.unique(Pf[sel], return_inverse=True)
                parts.append((name, Pv[used], inv.reshape(-1, 3), np.array(Pc)[used], None, "stone"))

    # where the terrain is hidden: the outline grown HOLE m
    holes = []
    Mh = dilate(M, HOLE)
    if sunk.any():
        # by a sunken foot the water, or the hillside the end of a dam goes into, comes up to the face: the hole does not
        # grow there (the skirt has no triangles over it, and the sky showed through)
        foot = dilate(sunk & ~M, HOLE + 1.0)
        Mh &= ~foot | (M & (R.top >= R.T))
    for loop in contours(Mh):
        P = np.array([(R.x0 + i * CELL, R.z0 + j * CELL) for i, j in loop], float)
        P = dp_simplify(P, 0.5 * CELL)
        P = chaikin(P, 1)
        P = dp_simplify(P, 0.25)
        if abs(ring_area(P)) < min_ring:
            continue
        holes.append([[round(float(x), 1), round(float(z), 1)] for x, z in P])

    # 1) floors: wherever the terrain will be hidden and nothing of the model (skirt included) covers it — on a
    # raster of half a metre, so no slit is left between a wall and the skirt
    # (what counts as inside: EDGE m from the outline; the skirt's rings are smoothed and cut the corners off)
    M_in = erode(M, EDGE)
    c1, CELL = CELL, 0.5
    try:
        R2 = Raster(scene, T, pad=SKIRT + HOLE + 4)
        for p in prims:
            R2.add(p["pos"], p["idx"], p["col"])
        for name, V, F, C, U, mat in parts:
            R2.add(np.asarray(V, float), np.asarray(F), np.hstack([np.asarray(C, float)[:, :3], np.ones((len(V), 1))]), ground=name == "seat_skirt")
        cx = R2.x0 + (np.arange(R2.W) + 0.5) * CELL
        cz = R2.z0 + (np.arange(R2.H) + 0.5) * CELL
        i1 = np.clip(np.floor((cx - R.x0) / c1).astype(int), 0, R.W - 1)
        j1 = np.clip(np.floor((cz - R.z0) / c1).astype(int), 0, R.H - 1)
        fc2 = fc[j1[:, None], i1[None, :]]
        hid, in2 = hole_mask(R2, holes), M_in[j1[:, None], i1[None, :]]
        # under a tree, an arch, a porch or an eave there is something above and no floor: seen from the side, the sky
        # showed through the ground. Whatever is reached from outside without crossing a wall gets its floor too (the
        # inside of a closed building does not need one)
        open_ = hid & ~R2.cover
        sky = ~hid | ~R2.cover | R2.ground & (R2.top <= R2.gtop + 0.05)   # also from inside a closed courtyard
        under = _flood(sky & ~R2.wall, ~R2.wall) & hid & R2.cover & ~R2.ground
        if sunk.any():
            # beside a foot that goes into the hillside (the end of a dam) the terrain is hidden and all there is of the
            # model is deep under it: that is open ground too
            open_ |= hid & wet[j1[:, None], i1[None, :]] & (R2.top < R2.T - SUNK)
        if lean:                                             # a huge site: all of them run on under the grounds
            under, open_ = under | open_ & in2, open_ & ~in2
        slab = np.full(hid.shape, np.nan)                    # the height of the floors laid, steep or lowered
        floor_tris = floors(open_ & in2, R2, fc2) + floors(open_ & ~in2, R2, fc2, outside=True)
        # those under something run on a little lower, under the grounds beside them
        free = hid & R2.ground & (R2.gtop > R2.T - 0.6)
        floor_tris += floors(under & in2, R2, fc2, free=free & in2, dy=UNDER_DY) + floors(under & ~in2, R2, fc2, outside=True)
        laid = np.isfinite(slab)
        G = np.where(laid, slab, np.where(open_ | under, R2.T + FLOOR_DY, R2.gtop))
        G[~hid] = -np.inf
        step_tris = steps(G, R2, fc2, hid, laid)
    finally:
        CELL = c1

    seat_tris = sum(len(p[2]) for p in parts)
    model_tris = sum(len(p["idx"]) for p in prims)
    info = {"outline_m2": round(float(M.sum()) * CELL * CELL), "rings": len(rings), "floor_tris": floor_tris, "step_tris": step_tris,
            "skirt_tris": int(len(Sf)) if len(Sv) else 0, "plinth_tris": int(len(Pf)) if len(Pv) else 0,
            "seat_tris": seat_tris, "step": step, "model_tris": model_tris, **stats,
            "hole_rings": len(holes), "hole_points": sum(len(h) for h in holes)}
    if not write:
        return info
    budget = seat_budget(model_tris)
    if seat_tris > budget:
        e = SeatTooBig(f"{qid}: the seat needs {seat_tris} triangles (> {budget})")
        fixed = floor_tris + step_tris                       # only the columns get fewer with a longer step
        e.step = step * (seat_tris - fixed) / max(budget - fixed, 1)
        raise e
    write_with_seat(src, g, binc, parts)
    if "triangles" in meta:
        meta["triangles"] = model_tris + seat_tris
    meta["seat"] = {"v": SEAT_V, "skirt": SKIRT, "hole": HOLE}
    meta["ground_hole"] = holes
    (d / "meta.json").write_bytes((json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return info


def hole_mask(R, holes):
    """Cells of the raster whose centre is inside the rings (even-odd), as Offlined hides the terrain.
    (Drawn with Pillow: testing every cell against every edge took hours on a big precinct.)"""
    from PIL import Image, ImageDraw
    H = np.zeros((R.H, R.W), bool)
    for ring in holes:
        P = np.array(ring, float)
        im = Image.new("1", (R.W, R.H), 0)
        # cell (i, j) has its centre at x0 + (i + 0.5) * CELL: in pixel units the ring is shifted half a cell
        pts = [((x - R.x0) / CELL - 0.5, (z - R.z0) / CELL - 0.5) for x, z in P]
        ImageDraw.Draw(im).polygon(pts, fill=1)
        H ^= np.array(im, bool)
    return H


# ── glTF: add the seat as nodes of their own, or take it away ───────────────
def strip_seat(g, binc):
    s = (g.get("asset", {}).get("extras") or {}).get("seat_base")
    if not s:
        return g, binc
    g = json.loads(json.dumps(g))
    for k in ("accessors", "bufferViews", "meshes", "nodes", "materials"):
        if k in g:
            g[k] = g[k][:s[k]]
    sc = g["scenes"][g.get("scene", 0)]
    sc["nodes"] = [n for n in sc["nodes"] if n < s["nodes"]]
    binc = binc[:s["bin"]]
    g["buffers"][0]["byteLength"] = len(binc)
    del g["asset"]["extras"]["seat_base"]
    if not g["asset"]["extras"]:
        del g["asset"]["extras"]
    return g, binc


def write_with_seat(path, g, binc, parts):
    g = json.loads(json.dumps(g))
    binbuf = bytearray(binc)
    while len(binbuf) % 4:
        binbuf.append(0)
    base = {k: len(g.get(k, [])) for k in ("accessors", "bufferViews", "meshes", "nodes", "materials")}
    base["bin"] = len(binc)
    g.setdefault("asset", {}).setdefault("extras", {})["seat_base"] = base
    mats = g.setdefault("materials", [])
    names = {m.get("name"): i for i, m in enumerate(mats)}
    if "stone" not in names:
        names["stone"] = len(mats)
        mats.append({"name": "stone", "doubleSided": True, "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.9}})
    names["lm_skirt"] = len(mats)
    mats.append({"name": "lm_skirt", "doubleSided": True, "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.95}})

    def view(data, target):
        while len(binbuf) % 4:
            binbuf.append(0)
        off = len(binbuf)
        binbuf.extend(data)
        g["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        return len(g["bufferViews"]) - 1

    sc = g["scenes"][g.get("scene", 0)]
    for name, V, F, C, U, mat in parts:
        pos = np.asarray(V, np.float32)
        nor = glbtool._normals(pos.astype(np.float64), np.asarray(F)).astype(np.float32)
        C = np.asarray(C, float)
        if C.shape[1] == 3:
            C = np.hstack([C, np.ones((len(C), 1))])
        col = np.clip(np.round(C * 255), 0, 255).astype(np.uint8)
        idx = np.asarray(F, np.uint32).ravel()
        A = g["accessors"]
        a0 = len(A)
        A.append({"bufferView": view(pos.tobytes(), 34962), "componentType": 5126, "count": len(pos), "type": "VEC3",
                  "min": pos.min(0).tolist(), "max": pos.max(0).tolist()})
        A.append({"bufferView": view(nor.tobytes(), 34962), "componentType": 5126, "count": len(pos), "type": "VEC3"})
        A.append({"bufferView": view(col.tobytes(), 34962), "componentType": 5121, "normalized": True, "count": len(pos), "type": "VEC4"})
        attrs = {"POSITION": a0, "NORMAL": a0 + 1, "COLOR_0": a0 + 2}
        if U is not None:
            attrs["TEXCOORD_0"] = len(A)
            A.append({"bufferView": view(np.asarray(U, np.float32).tobytes(), 34962), "componentType": 5126, "count": len(pos), "type": "VEC2"})
        A.append({"bufferView": view(idx.tobytes(), 34963), "componentType": 5125, "count": len(idx), "type": "SCALAR"})
        g["meshes"].append({"name": name, "primitives": [{"attributes": attrs, "indices": len(A) - 1, "material": names[mat]}]})
        g["nodes"].append({"name": name, "mesh": len(g["meshes"]) - 1})
        sc["nodes"].append(len(g["nodes"]) - 1)
    while len(binbuf) % 4:
        binbuf.append(0)
    g["buffers"][0]["byteLength"] = len(binbuf)
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(binbuf)
    with open(path, "wb") as fh:
        fh.write(b"glTF" + struct.pack("<II", 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(binbuf), 0x004E4942) + bytes(binbuf))


# ── the check ───────────────────────────────────────────────────────────────
def check(qid, cell=0.5):
    """What a seated model must meet: the hidden ground all covered, no gap under the edge, the seat small.
    (On a raster finer than the seat's own: a slit narrower than a metre would not show on that one.)"""
    global CELL
    old, CELL = CELL, cell
    try:
        return _check(qid)
    finally:
        CELL = old


def _check(qid):
    d = ROOT / "models" / qid
    meta = json.loads((d / "meta.json").read_text("utf-8"))
    errs, notes = [], []
    if meta.get("ground_fit") is False and meta.get("seat_skip"):
        return [], [f"{qid}: not seated (\"seat_skip\")"]
    if meta.get("ground_fit") is False and not bare_earth(qid):
        return [], [f"{qid}: a bridge, dam or pier on a terrain that is not bare earth: not seated"]
    if "seat" not in meta or not meta.get("ground_hole"):
        return [f"{qid}: not seated (run tools/seat.py {qid})"], notes
    T = terrain_height(qid)
    scene = glbtool.read_glb(d / "model.glb")
    seat_p = [p for p in scene["prims"] if p["node"].startswith("seat_")]
    R = Raster(scene, T, pad=SKIRT + HOLE + 4)
    for p in scene["prims"]:
        R.add(p["pos"], p["idx"], p["col"])
    # 1) every cell where the terrain is hidden has something of the model over it
    H = hole_mask(R, meta["ground_hole"])
    bare = H & ~R.cover
    if bare.sum():
        (errs if bare.sum() * CELL * CELL > 4 else notes).append(f"{qid}: {bare.sum() * CELL * CELL:.0f} m² of hidden terrain with nothing of the model over it")
    # 2) the seat within its budget
    st = sum(len(p["idx"]) for p in seat_p)
    mt = sum(len(p["idx"]) for p in scene["prims"]) - st
    if st > seat_budget(mt):
        errs.append(f"{qid}: seat of {st} triangles (> {seat_budget(mt)})")
    notes.append(f"{qid}: model {mt} triangles + seat {st}; hidden ground {H.sum() * CELL * CELL:.0f} m²")
    # 3) the skirt reaches under the terrain.json at its outer edge
    sk = [p for p in seat_p if p["node"] == "seat_skirt"]
    if sk and sk[0]["uv"] is not None:
        p = sk[0]
        outer = p["uv"][:, 0] >= SKIRT - 1e-3
        if outer.any():
            q = p["pos"][outer]
            err = q[:, 1] - np.asarray(T(q[:, 0], q[:, 2]), float)
            if np.abs(err + SINK).max() > 0.2:
                errs.append(f"{qid}: skirt edge {np.abs(err + SINK).max():.2f} m off the terrain")
    return errs, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("qids", nargs="+")
    ap.add_argument("--check", action="store_true", help="only check, write nothing")
    a = ap.parse_args()
    bad = 0
    for q in a.qids:
        if not a.check:
            info = None
            least = 0.0
            # "seat_step" in meta.json: not closer than that (a light model on a huge site: Hipódromo de la Zarzuela)
            first = float(json.loads((ROOT / "models" / q / "meta.json").read_text("utf-8")).get("seat_step") or STEP)
            for step in sorted({first, *(x for x in (4.0, 5.0, 6.0, 8.0, 10.0, 12.0) if x > first)}):   # long outlines: columns further apart
                if step < 0.95 * least:                      # it will not fit: straight to one that may
                    continue
                try:
                    info = seat(q, step=step)
                    break
                except SeatTooBig as e:
                    least = e.step
                    print(f"  {e}; trying columns further apart")
            for lean in (0.1, 1.0, 1.3, 1.6, 2.0, 3.0, 4.0, 6.0) if info is None else ():   # a huge site: without the smallest floors and steps (m²)
                try:
                    info = dict(seat(q, step=12.0, lean=lean), lean=lean)
                    break
                except SeatTooBig as e:
                    print(f"  {e}; leaving out more of the smallest pieces")
            if info is None:
                raise SystemExit(f"{q}: the seat does not fit in {SEAT_TRI_MAX} triangles")
            print(q, json.dumps(info))
        errs, notes = check(q)
        for n in notes:
            print("  ", n)
        for e in errs:
            print("  ERROR", e)
        bad += len(errs)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
