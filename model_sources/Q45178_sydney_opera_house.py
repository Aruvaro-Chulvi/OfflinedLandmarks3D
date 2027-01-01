"""
Sydney Opera House (Q45178) — the shells, the podium, the monumental steps and Bennelong Point, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Jørn Utzon (design 1957, the shells and the podium, died 2008) with Ove Arup & Partners
(engineering); finished 1967–1973 by Peter Hall (died 1995) with Lionel Todd and David Littlemore (glass walls,
interiors). Opened 1973. Protected by copyright (Utzon died less than 70 years ago): status "protected".

What is modelled:
- The shells, built the way Utzon's «spherical solution» (1961–62) defines them: every half-shell is a
  spherical triangle cut from a sphere of the same radius, 75.2 m (246 ft). It stands on a vertex, the
  pedestal on the podium, which is a pole of its sphere: the concrete ribs are great circles of the sphere
  through that pole, 3.65° apart, so they fan out from the pedestal and get wider up the shell; the ridge is
  the cut of the sphere by the vertical plane of the hall axis (Lewis 1973, Arup). Each half-shell is given by
  its pedestal P, its tip T and the rear end of its ridge B; the sphere of radius 75.2 m through P, T and B
  gives the centre, and the surface is swept rib by rib from P to the ridge. The other half is its mirror image.
  · Concert Hall (west): three shells open to the harbour, the third the highest point of the building (67 m above the sea), and
    one open to the steps; between them the side shells, curved triangles on low glazed arches.
  · Joan Sutherland Theatre (east): the same family, smaller, on its own axis. Bennelong restaurant: two small shells back to back.
  · Tips, ridges, pedestals and the swelling roof of the podium fitted on a photograph from the west (Commons, «Sydney (AU), Opera
    House -- 2019 -- 2130»), which also gives the position of the shells on the podium: some 11 m further north than in the
    previous version, placed on an orthophoto where the tips lean.
  · The mouths: glass walls hung inside the shells, leaning out below as a bronze skirt over the foyers; the ribbed underside,
    the edge beams, the pedestals; the tiles with their cream lid lines.
- The podium of granite-aggregate panels with its slit windows, the glazed gallery of the western broadwalk, the rounded northern
  foyers in layers of glass, granite and sunshades; the monumental steps; Bennelong Point with its sea wall, globe lamps, parasols
  and visitors.
- Not modelled: the interiors, the Utzon Room colonnade, the forecourt furniture, the city streets.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap relation 9596872 (outline of the building, wikidata Q45178), relations 9596870 (Upper
  Podium), 9596871 (Lower Podium), 4645750 (Monumental Steps), 9599723/9599724 (Northern/Western Broadwalk),
  19933113 (eastern broadwalk), 17582116 (Forecourt), the shell building:part relations 9596873–9677509 (the
  ridge lines of both halls) and the glass-wall ways 690624100/690624152. Tips and mouths of the shells were
  placed on an Esri World Imagery orthophoto (reference only). Hall axes from the OSM ridge lines: Concert Hall
  at 2.0° true (towards the mouths), Joan Sutherland Theatre at 24.4°; the steps face 193.3°.
- Sphere radius 75.2 m (246 ft), rib spacing 3.65°, the largest shell 54.6 m (179 ft) from its springing
  point to its top, the longest rib 64 m (210 ft) (M. Lewis, «Roof cladding of the Sydney Opera House»,
  J. Proc. Royal Society of NSW 106, 1973). Highest point 67 m above sea level (en.wikipedia), so the podium
  where the shells spring is at ≈ 12.4 m above sea level; the forecourt and the broadwalk at ≈ 3.5 m
  (en.wikipedia gives 4 m for the site) — the steps are «two storeys high» (UNESCO nomination), 9 m here.
- Building 183 m long and 120 m wide (en.wikipedia); 1,056,006 tiles in two colours, glossy white and matt
  cream, in a chevron pattern (en.wikipedia, Lewis 1973).
- The heights of the other shells were measured on photographs (Wikimedia Commons: «Aerial view of the Sydney
  Opera House.jpg», from the Harbour Bridge; «Sydney Opera House, botanic gardens 1.jpg», from the east),
  scaled on the 54.6 m of the highest shell: Concert Hall A1/A2/A3/louvre/A4 ≈ 34/44/54.6/40/31 m above the
  podium, Joan Sutherland Theatre ≈ 30/39/48/35/27 m, Bennelong ≈ 11.5 m (north shell, over the upper podium)
  and 18 m (south shell, over the lower podium) (±10 %). The pedestals are estimated from the same photographs
  (±3 m); those of A1 sit where the north glass walls (OSM ways 690624100/690624152) meet the podium.

Axes (docs/MODEL_SPEC.md): +Y up, the monumental steps (the main approach from the city) face +Z, heading
193.3°; +X points to 103.3° (east-south-east). Origin at the centroid of the OSM outline of the building
(relation 9596872), y = 0 at the level of the forecourt and the broadwalk (≈ 3.5 m above sea level).

    python model_sources/Q45178_sydney_opera_house.py   -> models/Q45178/model.glb   (--footprint prints it)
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
from meshkit import Mesh, cap  # noqa: E402

QID = "Q45178"
Y_POD = 9.0            # upper podium, springing of the shells (≈ RL 12.4)
Y_LOW = 4.5            # lower podium (south-west and south-east) and the landing of the steps
Y_SEA = -3.4           # mean sea level
Y_FOUND = -6.0         # sea walls and podium walls go down to here
R_SPH = 75.2           # the sphere of every shell (Lewis 1973: 246 ft)
RIB_DEG = 3.65         # rib spacing
def sphere_centre(P, T, B, R, out):
    """Centre of the sphere of radius R through P, T, B, on the side opposite to the direction out."""
    a, b = T - P, B - P
    n = np.cross(a, b)
    nn = np.dot(n, n)
    c0 = P + (np.dot(b, b) * np.cross(n, a) + np.dot(a, a) * np.cross(b, n)) / (2 * nn)   # circumcentre
    r0 = np.linalg.norm(c0 - P)
    h = math.sqrt(max(R * R - r0 * r0, 0.0))
    n = n / math.sqrt(nn)
    C1, C2 = c0 + h * n, c0 - h * n
    return C1 if np.dot(C1 - c0, out) < 0 else C2


def rodrigues(v, k, ang):
    return v * math.cos(ang) + np.cross(k, v) * math.sin(ang) + k * np.dot(k, v) * (1 - math.cos(ang))


class HalfShell:
    """A half-shell in hall coordinates (u along the hall axis towards the mouth of north-facing shells, y up,
    w across; the ridge is the plane w = 0). P pedestal, T tip, B rear end of the ridge."""

    def __init__(self, P, T, B, R=R_SPH):
        self.P, self.T, self.B = (np.array(p, float) for p in (P, T, B))
        self.sig = 1.0 if self.P[2] > 0 else -1.0
        out = np.array([0.0, 1.0, self.sig])
        self.C = sphere_centre(self.P, self.T, self.B, R, out)
        self.R = R
        self.n = (self.C - self.P) / R
        dT = self._tdir(self.T); dB = self._tdir(self.B)
        axis = np.cross(dT, dB); s = np.linalg.norm(axis)
        self.axis = axis / s
        self.phi = math.atan2(s, float(np.dot(dT, dB)))
        self.dT = dT

    def _tdir(self, X):
        v = X - self.P
        v = v - np.dot(v, self.n) * self.n
        return v / np.linalg.norm(v)

    def rib(self, frac, ts):
        """Points of the rib at fraction frac (0 = front edge through T, 1 = back edge through B), at the
        fractions ts of its length from the pedestal to the ridge."""
        d = rodrigues(self.dT, self.axis, frac * self.phi)
        tt = np.linspace(0, math.pi, 721)
        X = self.C[None, :] - self.R * np.outer(np.cos(tt), self.n) + self.R * np.outer(np.sin(tt), d)
        w = X[:, 2] * self.sig
        i = int(np.argmax(w <= 0)) if np.any(w <= 0) else len(tt) - 1
        t0, t1 = tt[max(i - 1, 0)], tt[i]
        for _ in range(30):                                   # bisection on w = 0
            tm = 0.5 * (t0 + t1)
            xm = self.C - self.R * np.cos(tm) * self.n + self.R * np.sin(tm) * d
            if xm[2] * self.sig > 0:
                t0 = tm
            else:
                t1 = tm
        tr = 0.5 * (t0 + t1)
        t = np.asarray(ts) * tr
        return self.C[None, :] - self.R * np.outer(np.cos(t), self.n) + self.R * np.outer(np.sin(t), d)

    def ribs_count(self):
        return max(4, int(round(math.degrees(self.phi) / RIB_DEG)))

    def mesh(self, J=22, thick=1.3, web=0.55, colour=True):
        """Outer tiled surface, ribbed underside and the edge beams (front, back, ridge)."""
        nr = self.ribs_count()
        K = 2 * nr                                    # rib lines on even k, middle of the lids on odd k
        ts = np.linspace(0, 1, J + 1) ** 0.85         # a little denser near the pedestal
        P = np.stack([self.rib(k / K, ts) for k in range(K + 1)])           # (K+1, J+1, 3)
        Nrm = (P - self.C[None, None, :]) / self.R                          # outward normals of the sphere
        # tiles: cream lid borders on the rib lines, white fields with cream chevrons
        kk = np.arange(K + 1)[:, None] * np.ones((1, J + 1))
        jj = np.ones((K + 1, 1)) * np.arange(J + 1)[None, :]
        col = np.empty(P.shape)
        border = (kk % 2 == 0)
        chev = (kk % 2 == 1) & (jj % 2 == 1)
        col[...] = TILE_W
        col[chev] = (np.array(TILE_W) * 0.55 + np.array(TILE_C) * 0.45)
        col[border] = TILE_C
        col[:, 0] = TILE_C
        outer = grid_mesh(P, col)
        # underside: the ribs (rib lines deep, the lids between them thin), so they show at the open ends
        depth = np.where(kk % 2 == 0, thick, web) * (0.55 + 0.45 * (1 - jj / J))
        depth[0, :] = thick; depth[-1, :] = thick
        Q = P - Nrm * depth[..., None]
        qc = np.empty(P.shape); qc[...] = RIB_D; qc[kk % 2 == 0] = RIB
        inner = grid_mesh(Q, qc); inner.f = inner.f[:, ::-1]
        # edge beams: front rib (k = 0), back rib (k = K), ridge (j = J)
        front = quadstrip(P[0], Q[0], RIM)
        back = quadstrip(P[-1], Q[-1], RIM)
        ridge = quadstrip(P[:, -1], Q[:, -1], RIM)
        self.grid = P; self.under = Q
        return merge([outer, inner, front, back, ridge])

    def front_edge(self, n=24):
        return self.rib(0.0, np.linspace(0, 1, n + 1))

    def back_edge(self, n=24):
        return self.rib(1.0, np.linspace(0, 1, n + 1))


def hall_frame(origin, s):
    s = np.array(s, float); s /= np.linalg.norm(s)
    l = np.array([-s[1], s[0]])
    return np.array(origin, float), s, l


BEN_FRAME = hall_frame((-28.9, 48.3), (0.0, -1.0))
UPPER = [(-46.2, 45.2), (-46.2, -21.6), (-46.8, -22.9), (-48.8, -27.3), (-52.8, -36.2), (-52.4, -48.4),
         (-52.3, -55.2), (-57.6, -55.1), (-57.7, -74.1), (-54.0, -76.5), (-47.6, -79.3), (-42.4, -81.5),
         (-36.1, -83.5), (-29.4, -84.8), (-23.2, -85.7), (-12.7, -85.7), (-4.1, -84.7), (-2.6, -81.2),
         (0.1, -74.9), (2.8, -66.8), (-0.5, -65.5), (2.1, -58.8), (4.6, -52.3), (9.2, -52.1), (19.2, -74.7),
         (22.6, -75.0), (26.9, -75.9), (33.5, -76.0), (38.6, -75.2), (43.9, -74.1), (48.6, -72.6), (52.5, -71.1),
         (56.6, -68.2), (56.6, -38.8), (50.5, -23.8), (50.3, 45.2)]
LOW_W = [(-46.5, 83.8), (-46.5, 45.2), (-12.8, 45.2), (-12.8, 83.8)]           # Bennelong platform
LOW_E = [(39.7, 83.8), (39.7, 45.2), (50.3, 45.2), (49.8, 60.5), (40.1, 60.6), (40.1, 75.8)]
STAIR_X = (-12.8, 39.7)
STAIR_PROFILE = [(45.2, Y_POD), (58.0, 6.6), (62.0, 6.6), (79.5, Y_LOW), (83.8, Y_LOW), (101.4, 0.0)]
SITE = [(-71.1, -72.9), (-71.1, -84.7), (-71.0, -88.7), (-70.3, -90.2), (-69.5, -91.3), (-67.5, -91.7),
        (-65.6, -91.8), (-62.8, -91.5), (-62.8, -89.6), (-62.7, -87.6), (-52.4, -87.7), (-52.6, -91.2),
        (-51.0, -92.5), (-43.6, -97.1), (-32.5, -103.7), (-27.1, -106.7), (-19.7, -109.5), (-13.9, -111.0),
        (-5.7, -112.4), (3.6, -112.9), (14.6, -112.5), (22.2, -111.4), (27.8, -109.6), (33.5, -106.9),
        (38.9, -103.2), (44.2, -97.8), (48.1, -92.4), (57.1, -74.5), (61.2, -74.6), (61.1, -43.0), (52.3, -23.2),
        (52.6, -9.7), (53.4, 71.5), (56.2, 71.6), (63.0, 88.9), (64.3, 92.2), (67.8, 101.3), (72.1, 112.8),
        (75.5, 116.3), (77.6, 118.5), (81.5, 123.4), (78.0, 126.5), (-71.2, 126.5), (-71.2, 53.1), (-71.3, -10.2)]
NORTH_ARCS = [  # the north faces of the podium under the glass walls (OSM outline), with the hall centres
    ([(-57.7, -74.1), (-54.0, -76.5), (-47.6, -79.3), (-42.4, -81.5), (-36.1, -83.5), (-29.4, -84.8), (-23.2, -85.7),
      (-12.7, -85.7), (-4.1, -84.7), (-2.6, -81.2)], (-25.0, -40.0)),
    ([(19.2, -74.7), (22.6, -75.0), (26.9, -75.9), (33.5, -76.0), (38.6, -75.2), (43.9, -74.1), (48.6, -72.6),
      (52.5, -71.1), (56.6, -68.2)], (35.0, -35.0)),
]


GRAN, GRAN_D, PAVE = np.array((0.62, 0.49, 0.40)), np.array((0.50, 0.39, 0.32)), np.array((0.72, 0.61, 0.52))
TILE, CREAM, RIBC, RIBD = np.array((0.92, 0.90, 0.845)), np.array((0.81, 0.775, 0.685)), np.array((0.72, 0.69, 0.62)), np.array((0.42, 0.40, 0.36))
RIM, BRONZE, TOPAZ, DKGLASS, DARK = np.array((0.80, 0.765, 0.68)), np.array((0.34, 0.20, 0.14)), np.array((0.17, 0.12, 0.10)), np.array((0.07, 0.11, 0.11)), np.array((0.09, 0.085, 0.08))
SKIN, CONC = "tiles", "concrete"

# ── The shells in hall coordinates: u along the axis from the tip of the first shell (towards the harbour), heights above the podium ──
CH_FRAME = hall_frame((-30.2, -80.4), (-0.195, -0.981))
JST_FRAME = hall_frame((38.8, -71.8), (0.194, -0.981))
# tips, rear ends of the ridges and pedestals fitted on a photograph from the west (boat on Sydney Cove) and on the orthophoto
CH = [dict(uT=0.0, hT=31.7, uB=-31.0, hB=28.0, uP=-25.2, yP=7.6, a=20.5), dict(uT=-25.5, hT=40.6, uB=-51.5, hB=32.2, uP=-49.0, yP=2.6, a=22.5),
      dict(uT=-45.0, hT=54.6, uB=-85.0, hB=20.8, uP=-71.5, yP=0.0, a=23.0), dict(uT=-114.0, hT=25.4, uB=-85.0, hB=20.8, uP=-107.0, yP=0.0, a=18.5)]
JST = [dict(s, uT=s["uT"] * 0.84, uB=s["uB"] * 0.84, uP=s["uP"] * 0.84, hT=(s["hT"] - s["yP"]) * 0.86 + s["yP"] * 0.95, hB=s["hB"] * 0.87, yP=s["yP"] * 0.95, a=s["a"] * 0.80) for s in CH]
BEN = [dict(uT=15.0, hT=13.7, uB=-1.0, hB=10.2, uP=0.2, yP=0.0, a=12.0), dict(uT=-26.0, hT=13.9, uB=-1.0, hB=10.2, uP=-15.5, yP=-2.2, a=12.5)]


def levels_(z):
    """The level of the podium roof: it swells under the northern foyers."""
    return Y_POD + float(np.interp(z, [-90, -76, -62, -44, -28, -12], [4.6, 5.4, 7.0, 7.0, 3.2, 0.0]))


class Hall:
    """A family of shells along one axis, each half a triangle of the sphere of 75.2 m, drawn with its tiles, ribs and glass."""

    def __init__(self, specs, frame, y0, k=1.0):
        self.f, self.y0, self.specs, self.k = frame, y0, specs, k
        self.h = [HalfShell((s["uP"], y0 + s["yP"] + 0.6, -s["a"]), (s["uT"], y0 + s["hT"], 0.0), (s["uB"], y0 + s["hB"], 0.0)) for s in specs]

    def out(self, P):
        P = np.asarray(P, float)
        o, s, l = self.f
        return np.stack([o[0] + P[..., 0] * s[0] + P[..., 2] * l[0], P[..., 1], o[1] + P[..., 0] * s[1] + P[..., 2] * l[1]], -1)

    def sheet(self, mat, G, C, up):
        """A grid of points (hall coordinates) and its mirror image; up = a point the faces look away from, or None for both sides."""
        K, J = G.shape[0] - 1, G.shape[1] - 1
        i = (np.arange(K)[:, None] * (J + 1) + np.arange(J)[None]).ravel()
        F = np.vstack([np.stack([i, i + J + 1, i + J + 2], 1), np.stack([i, i + J + 2, i + 1], 1)])
        C = np.broadcast_to(C, G.shape).reshape(-1, 3)
        for s in (1, -1):
            V = G.reshape(-1, 3) * (1, 1, s)
            a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            n = np.cross(b - a, c - a)
            ref = (a + b + c) / 3 - np.asarray(up, float) * (1, 1, s)
            W = self.out(V)
            g = F.copy()
            # the map to the model keeps the handedness
            bad = np.einsum("ij,ij->i", n, ref) < 0
            g[bad] = g[bad][:, ::-1]
            A.mesh(mat, Mesh(W, g, C))

    def shell(self, hs, J=11, thick=1.25, web=0.45):
        nr = max(4, int(round(math.degrees(hs.phi) / RIB_DEG)))
        fr = np.concatenate([[k, k + 0.09, k + 0.5, k + 0.91] for k in range(nr)] + [[nr]]) / nr
        ts = np.linspace(0.035, 1, J + 1) ** 0.9
        P = np.stack([hs.rib(f, ts) for f in fr])
        kk, jj = np.meshgrid(np.arange(len(fr)) % 4, np.arange(J + 1), indexing="ij")
        C = np.empty(P.shape); C[...] = TILE
        C[kk == 0] = CREAM
        C[(kk == 2) & (jj % 2 == 1)] = TILE * 0.72 + CREAM * 0.28
        C[:, 0] = CREAM; C[0] = C[-1] = CREAM * 1.02
        self.sheet(SKIN, P, C, hs.C)
        fq = np.arange(2 * nr + 1) / (2 * nr)                         # the ribbed underside
        Q = np.stack([hs.rib(f, ts) for f in fq])
        N = (Q - hs.C) / hs.R
        d = np.where(np.arange(2 * nr + 1)[:, None] % 2 == 0, thick, web) * (0.45 + 0.55 * np.linspace(0, 1, J + 1))[None]
        d[0] = d[-1] = thick * (0.5 + 0.5 * np.linspace(0, 1, J + 1))
        Q = Q - N * d[..., None]
        Cq = np.empty(Q.shape); Cq[...] = RIBD; Cq[::2] = RIBC
        far = 2 * Q.mean((0, 1)) - hs.C                               # seen from inside
        self.sheet(CONC, Q, Cq, far)
        for a, b, s in ((P[0], Q[0], 1), (P[-1], Q[-1], -1)):         # the edge beams
            i = len(fq) // 2
            self.sheet(CONC, np.stack([a, b]), RIM, (P[len(fr) // 2].mean(0)))
        return P, Q

    def top(self, hs, u, w):
        r = hs.R ** 2 - (u - hs.C[0]) ** 2 - (abs(w) * -1 - hs.C[2]) ** 2
        return hs.C[1] + math.sqrt(max(r, 0.0)) - 1.5

    def curtain(self, i, uk, bow, yk, mat, col, flare=None, n=14, sg=1):
        """A hanging glass wall in the mouth of shell i: vertical at u = uk (bowed back at the sides), and, where flare = (reach, y, half
        width), leaning out below the knee yk as a bronze skirt to the canopy over the foyer."""
        hs, y0 = self.h[i], self.y0
        W = self.specs[i]["a"]
        f = lambda w: (uk - sg * bow * (w / W) ** 2)                   # noqa: E731
        ws = np.linspace(0, W * (1.0 if flare else 1.25), 200)
        ok = [w for w in ws if self.top(hs, f(w), w) > yk + 0.3]
        wk = ok[-1] if ok else W * 0.5
        w = np.linspace(-wk, wk, n + 1)
        T = np.array([(f(x), max(self.top(hs, f(x), x), yk + 0.3), x) for x in w]); K_ = np.array([(f(x), yk, x if flare else x * min(1.0, W * 0.9 / wk)) for x in w])
        rows = [(T, K_, mat, col)]
        if flare:
            reach, yc, wc = flare
            E = np.array([(uk + sg * (reach - (reach + bow * 1.6) * abs(x / wk) ** 2.4), yc, x / wk * wc) for x in w])
            m = K_ * 0.55 + E * 0.45; m[:, 1] -= 0.10 * (yk - yc)
            rows += [(K_, m, "glass", TOPAZ), (m, E, "glass", TOPAZ)]
            lip = E + (sg * 0.1, -0.5, 0)
            rows += [(E, lip, "hierro", BRONZE)]
            base = lip.copy(); base[:, 0] -= sg * 1.6; base[:, 2] *= 0.95; base[:, 1] = yc - 2.6
            rows += [(lip, base, "hierro", DARK)]
        for a, b, mt, c in rows:
            for j in range(n):
                P = self.out([a[j], a[j + 1], b[j + 1], b[j]])
                d = self.out([(sg, 0.4, 0.0)])[0] - self.out([(0, 0, 0)])[0]
                A.add(mt, P[:3], c, d); A.add(mt, P[[0, 2, 3]], c, d)
        bars = [(T, K_)] + ([(K_, m), (m, E)] if flare else [])
        for a, b in bars:                                              # the mullions
            for j in range(0, n + 1):
                o = np.array([sg * 0.12, 0.05, 0])
                A.limb("hierro", *self.out([a[j] + o, b[j] + o]), 0.11, 0.11, BRONZE, 3)
        if flare:
            for L in (K_, m):
                for j in range(n):
                    A.limb("hierro", *self.out([L[j] + (sg * 0.12, 0.05, 0), L[j + 1] + (sg * 0.12, 0.05, 0)]), 0.09, 0.09, BRONZE, 3)

    def between(self, i, j, n=12, m=6, shared=False):
        """The side shells between two shells: curved triangles from the rear edge of one to the foot of the next, on low arches
        glazed underneath."""
        a, b, s = self.h[i], self.h[j], self.specs[j]
        t = np.linspace(0.0, 1.0, n + 1)
        L1 = a.rib(1.0, t) - 0.4 * (a.rib(1.0, t) - a.C) / a.R
        if shared:
            L2 = b.rib(1.0, t) - 0.4 * (b.rib(1.0, t) - b.C) / b.R
        else:                                                         # it goes on under the next shell up to the ridge
            e = b.rib(0.10, np.linspace(0, 1, 200))
            e = e - 1.3 * (e - b.C) / b.R
            q = L1[-1] + (-4.0, -1.5, 0)
            e = e[:max(4, int(np.argmax(e[:, 1] > q[1] - 1.0)))]
            e = np.stack([np.interp(t, np.linspace(0, 1, len(e)), e[:, k]) for k in range(3)], 1)
            g = np.clip((t - 0.45) / 0.55, 0, 1)[:, None] ** 2
            L2 = e * (1 - g) + (q + (e - e[-1]) * 0.25) * g
            L2[-1] = q
        fr = np.linspace(0, 1, 2 * m + 1)
        G = np.zeros((2 * m + 1, n + 1, 3))
        for r, f in enumerate(fr):
            lo = 0.05 + (0.13 * abs(math.sin(2 * math.pi * f)) if shared else 0.15 * math.sin(math.pi * f))
            tt = lo + (1 - lo) * t
            p = np.stack([np.interp(tt, t, L1[:, k]) * (1 - f) + np.interp(tt, t, L2[:, k]) * f for k in range(3)], 1)
            g = 4 * f * (1 - f) * (1 - tt) ** 0.7
            p += np.outer(g, (0, 0.5, -1.0)) * (1.6 if shared else 1.1)
            G[r] = p
        C = np.empty(G.shape); C[...] = TILE; C[::2] = TILE * 0.6 + CREAM * 0.4; C[:, 0] = CREAM; C[m] = CREAM
        mid = G.mean((0, 1))
        self.sheet(SKIN, G, C, mid + (0, -25, 22))
        self.sheet(CONC, np.stack([G[:, 0], G[:, 0] + (0, -0.5, 0.9)]), RIM, mid + (0, 12, 22))       # the beam over the foyer glass
        g0 = G[:, 0] + (0, -0.3, 0.9)
        foot = g0.copy(); foot[:, 1] = self.y0 + np.interp(fr, [0, 1], [self.specs[i]["yP"], s["yP"]]) - 0.3
        self.sheet("glass", np.stack([g0, foot]), DKGLASS, mid + (0, 0, 25))
        for r in range(1, 2 * m, 2):
            for sg in (1, -1):
                A.limb("hierro", *self.out(np.stack([g0[r], foot[r]]) * (1, 1, sg) + (0, 0, -0.12 * sg)), 0.1, 0.1, BRONZE, 3)

    def pedestals(self):
        for hs, s in zip(self.h, self.specs):
            for sg in (1, -1):
                d = hs.rib(0.5, [0.05, 0.1])[1] * (1, 1, sg)
                a, b = self.out([hs.P * (1, 1, sg) + (0, -1.5, 0), d])
                A.limb(CONC, a, b, 1.5, 1.15, RIM, 6)


def glazing(h):
    k = h.k
    h.curtain(0, -9.5 * k, 9 * k, h.y0 + 15.2 * k, "glass", DKGLASS, (10.5 * k, h.y0 + 6.6, 22.5 * k), 16)
    h.curtain(1, -33.5 * k, 6 * k, h.y0 + 8, "glass", DKGLASS, n=10)
    h.curtain(2, -54.0 * k, 7 * k, h.y0 + 6, "glass", DKGLASS, n=12)
    h.curtain(3, -109.0 * k, 3 * k, h.y0 + 6.0, "glass", DKGLASS, (4.0 * k, h.y0 + 2.9, 17.5 * k), 12, sg=-1)


def halls():
    for specs, fr, k in ((CH, CH_FRAME, 1.0), (JST, JST_FRAME, 0.84)):
        h = Hall(specs, fr, Y_POD, k)
        for s in h.h:
            h.shell(s)
        h.between(0, 1); h.between(1, 2); h.between(2, 3, shared=True)
        h.pedestals(); glazing(h)
    h = Hall(BEN, BEN_FRAME, Y_POD)
    for s in h.h:
        h.shell(s, 9, 0.9, 0.35)
    h.between(0, 1, 9, 4, True); h.pedestals()
    h.curtain(0, 8.0, 5, h.y0 + 5.4, "glass", DKGLASS, (6.5, h.y0 + 2.9, 11.5), 10); h.curtain(1, -19.5, 4, h.y0 + 5.0, "glass", DKGLASS, (9.0, h.y0 + 1.6, 12.0), 10, sg=-1)


# ── The podium ───────────────────────────────────────────────────────────────
def deck_z(ring, yf, cuts, c):
    """A paved roof whose level depends on z, folded along the lines z = cuts."""
    from meshkit import triangulate
    R = [tuple(map(float, p)) for p in ring]
    res = triangulate(R)
    V, F = res if isinstance(res, tuple) else (R, res)
    V = np.asarray(V, float)
    edges = [-1e6] + sorted(cuts) + [1e6]
    for t in F:
        T = [tuple(V[i]) for i in t]
        for a, b in zip(edges, edges[1:]):
            P = T
            for lim, s in ((a, 1), (b, -1)):
                Q = []
                for p, q in zip(P, P[1:] + P[:1]):
                    dp, dq = s * (p[1] - lim), s * (q[1] - lim)
                    if dp >= 0:
                        Q.append(p)
                    if dp * dq < 0:
                        k = dp / (dp - dq); Q.append((p[0] + (q[0] - p[0]) * k, lim))
                P = Q
                if not P:
                    break
            if len(P) > 2:
                A.add("losas", [(x, yf(z), z) for x, z in P], c, (0, 1, 0))


CUTS = [-76, -62, -44, -28, -12]


def podium_wall(a, b, yf, slits=(), gallery=None, low=0.0):
    """A wall of tall granite-aggregate panels from a to b, with its slit windows and, on the west, the glazed gallery."""
    L = math.dist(a, b)
    z = lambda u: a[1] + (b[1] - a[1]) * (u / L + 0.5)                 # noqa: E731
    us = sorted({-L / 2, L / 2} | {(c - a[1]) / (b[1] - a[1]) * L - L / 2 for c in CUTS if abs(b[1] - a[1]) > 1 and min(a[1], b[1]) < c < max(a[1], b[1])})
    with A.side(a, b):
        for p, q in zip(us, us[1:]):
            n = max(1, int(round((q - p) / 2.4)))
            for i in range(n):
                u0, u1 = p + (q - p) * i / n, p + (q - p) * (i + 1) / n
                y0, y1 = yf(z(u0)) + 1.05, yf(z(u1)) + 1.05
                c = GRAN * (0.965 if i % 2 else 1.035)
                lo = 2.9 if gallery and gallery[0] <= (u0 + u1) / 2 <= gallery[1] else -1.0
                A.add(CONC, [(u0, lo, 0), (u1, lo, 0), (u1, y1, 0), (u0, y0, 0)], c, (0, 0, 1))
                A.rect("hierro", u1 - 0.05, u1 + 0.05, lo, min(y0, y1), GRAN_D * 0.6, 0.02)
            A.add(CONC, [(p, yf(z(p)) + 1.05, 0), (q, yf(z(q)) + 1.05, 0), (q, yf(z(q)) + 1.05, -0.5), (p, yf(z(p)) + 1.05, -0.5)], GRAN * 1.1, (0, 1, 0))
            A.add(CONC, [(p, yf(z(p)) - 0.1, -0.5), (q, yf(z(q)) - 0.1, -0.5), (q, yf(z(q)) + 1.05, -0.5), (p, yf(z(p)) + 1.05, -0.5)], GRAN * 0.9, (0, 0, -1))
        for u0, u1, y0, y1, aw in slits:
            if u1 <= L / 2 and u0 >= -L / 2:
                A.rect("glass", u0, u1, y0, y1, DKGLASS, 0.05); bx(CONC, u0 - 0.2, u1 + 0.2, y1, y1 + 0.18, 0.0, 0.3 + aw, GRAN * 1.08, "ZyYxX")
        if gallery:
            g0, g1 = gallery
            A.rect("glass", g0, g1, 0, 2.9, DKGLASS, -1.6); A.add(CONC, [(g0, 2.9, 0), (g1, 2.9, 0), (g1, 2.9, -1.6), (g0, 2.9, -1.6)], GRAN_D, (0, -1, 0))
            bx(CONC, g0 - 0.4, g1 + 0.4, 2.9, 3.35, 0.0, 1.5, GRAN * 1.06, "ZyYxX")
            n = int((g1 - g0) / 4.2)
            for i in range(n + 1):
                u = g0 + (g1 - g0) * i / n
                bx(CONC, u - 0.3, u + 0.3, 0, 2.9, -1.5, 0.05, GRAN, "xXZ")


def north_ends():
    """The rounded northern foyers: layers of glass, granite spandrels and sunshades, the floors set back as they rise."""
    for arc, c in NORTH_ARCS:
        P = np.array(arc, float)
        o = P - np.array(c); o /= np.linalg.norm(o, axis=1, keepdims=True)
        at_ = lambda d: P + o * d                                     # noqa: E731
        ch = arc[0][0] < -20
        L = [(2.6, 0.0, 2.6, 2.7, "glass", DKGLASS), (2.6, 2.7, 4.2, 2.9, CONC, GRAN * 1.06), (4.2, 2.9, 4.0, 7.3 if ch else 8.6, CONC, GRAN), (4.0, 7.3 if ch else 8.6, 2.0, 7.5 if ch else 8.8, CONC, GRAN * 1.1)]
        y = L[-1][3]
        L += [(2.0, y, 2.0, y + 1.5, "glass", DKGLASS), (2.0, y + 1.5, 3.4, y + 1.6, CONC, GRAN * 0.8), (3.4, y + 1.6, 3.2, y + 2.1, CONC, GRAN * 1.05), (3.2, y + 2.1, 1.4, y + 3.3, CONC, GRAN * 1.08),
              (1.4, y + 3.3, 1.2, 14.3, "glass", DKGLASS), (1.2, 14.3, -0.6, 14.35, CONC, GRAN)]
        for d0, y0, d1, y1, mat, col in L:
            a, b = at_(d0), at_(d1)
            for i in range(len(P) - 1):
                n = o[i] + o[i + 1]
                up = (y1 - y0) < 0.35
                A.add(mat, [(a[i][0], y0, a[i][1]), (a[i + 1][0], y0, a[i + 1][1]), (b[i + 1][0], y1, b[i + 1][1]), (b[i][0], y1, b[i][1])], col, (0, 1.0 if d1 < d0 else -1.0, 0) if up else (n[0], 0.3, n[1]))
        for d, y0, y1, m, k in ((2.65, 0.0, 2.7, "hierro", 2), (4.24, 2.9, 7.3 if ch else 8.6, "hierro", 3), (2.05, y, y + 1.5, "hierro", 2)):
            a = at_(d)
            for i in range(len(P) - 1):
                for j in range(k):
                    q = a[i] + (a[i + 1] - a[i]) * j / k
                    A.limb(m, (q[0], y0, q[1]), (q[0], y1, q[1]), 0.06, 0.06, GRAN_D * 0.7, 3)
        for e in (0, -1):                                             # the ends of the layers, closed against the podium
            s = 1 if e == 0 else -1
            p, q = P[e], P[e] + o[e] * 4.0
            t = P[1] - P[0] if e == 0 else P[-2] - P[-1]
            A.add(CONC, [(p[0], 0, p[1]), (q[0], 0, q[1]), (q[0], y, q[1]), (p[0], y, p[1])], GRAN * 0.97, (-t[0], 0, -t[1])); q = P[e] + o[e] * 2.4
            A.add(CONC, [(p[0], y, p[1]), (q[0], y, q[1]), (q[0], 14.3, q[1]), (p[0], 14.3, p[1])], GRAN * 0.97, (-t[0], 0, -t[1]))


def podium():
    R = [tuple(p) for p in UPPER]
    deck_z(R, levels_, CUTS, PAVE)
    arcs = {tuple(p) for a, _ in NORTH_ARCS for p in a}
    for a, b, L in A.sides(R):
        if a[1] > 44 and b[1] > 44:
            continue
        if a in arcs and b in arcs:
            with A.side(a, b):
                A.rect(CONC, -L / 2, L / 2, -1, levels_((a[1] + b[1]) / 2), GRAN, 0.0)
            continue
        slits = []
        if L > 30:
            slits = [(-L * 0.42, -L * 0.18, 6.0, 6.6, 0.1), (-L * 0.1, L * 0.16, 6.7, 7.2, 0.1), (L * 0.22, L * 0.46, 7.4, 7.9, 0.1)]
        elif L > 9:
            slits = [(-L * 0.34, L * 0.1, 4.0, 5.0, 0.5)]
        podium_wall(a, b, levels_, slits, (-L * 0.44, L * 0.44) if L > 40 and a[0] < 0 else None)
    for Q in (LOW_W, LOW_E):
        A.deck("losas", Q, Y_LOW, PAVE)
        for a, b, L in A.sides(Q):
            if min(a[1], b[1]) < 45.5 and max(a[1], b[1]) < 46 or (abs(a[0] + 12.8) < 0.1 and abs(b[0] + 12.8) < 0.1) or (abs(a[0] - 39.7) < 0.5 and abs(b[0] - 39.7) < 0.5) or (Q is LOW_W and min(a[1], b[1]) > 83):
                continue
            podium_wall(a, b, lambda z: Y_LOW)
    a, b = (-12.8, 45.2), (-46.2, 45.2)                                 # the south front of the upper podium beside the steps
    for p, q in (((-46.2, 45.2), (-12.8, 45.2)), ((39.7, 45.2), (50.3, 45.2))):
        podium_wall(p, q, lambda z: Y_POD)


def steps():
    """The monumental steps, nearly ninety metres wide, with their landings, and the flight beside Bennelong."""
    for x0, x1, prof in ((STAIR_X[0], STAIR_X[1], STAIR_PROFILE), (-46.5, STAIR_X[0], [(83.8, Y_LOW), (101.4, 0.0)])):
        side_ = [(prof[0][0], -1.0)]
        for (za, ya), (zb, yb) in zip(prof, prof[1:]):
            if abs(ya - yb) < 1e-6:
                A.add("losas", [(x0, ya, za), (x1, ya, za), (x1, ya, zb), (x0, ya, zb)], PAVE, (0, 1, 0)); side_ += [(za, ya), (zb, yb)]
                continue
            n = int(round((ya - yb) / 0.17))
            for i in range(n):
                z0, z1, y = za + (zb - za) * i / n, za + (zb - za) * (i + 1) / n, ya - (ya - yb) * i / n
                A.add(CONC, [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], PAVE * 1.03, (0, 1, 0)); A.add(CONC, [(x0, y, z1), (x1, y, z1), (x1, y - (ya - yb) / n, z1), (x0, y - (ya - yb) / n, z1)], GRAN_D, (0, 0, 1))
            side_ += [(za, ya), (zb, yb)]
        side_.append((prof[-1][0], -1.0))
        for x, s in ((x0, -1), (x1, 1)):
            m = cap([(z, y) for z, y in side_], 0.0, GRAN, up=True)
            V = np.stack([np.full(len(m.v), x + s * 0.02), m.v[:, 2], m.v[:, 0]], 1)
            t = V[m.f]; nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 0] * s
            F = m.f.copy(); F[nn < 0] = F[nn < 0][:, ::-1]
            A.mesh(CONC, Mesh(V, F, GRAN))
    for z in (62.0, 84.5):                                              # low lights and the dark mouth of the covered drive
        pass
    with at(0, 0, 0):
        A.add("hierro", [(39.73, 0.3, 64.0), (39.73, 0.3, 80.0), (39.73, 3.4, 80.0), (39.73, 3.4, 64.0)], DARK, (1, 0, 0))


def point():
    """Bennelong Point: the broadwalk, its sea wall of granite panels, the lamps, and the people."""
    A.deck("losas", SITE, 0.05, PAVE * 1.03)
    R = [tuple(p) for p in SITE]
    k = 0
    for a, b, L in A.sides(R):
        with A.side(a, b):
            A.rect(CONC, -L / 2, L / 2, Y_FOUND, -2.6, GRAN_D, 0.0); A.rect(CONC, -L / 2, L / 2, -2.6, 0.05, GRAN, 0.0)
            if (a[1] + b[1]) / 2 > 126:
                continue
            bx(CONC, -L / 2, L / 2, 0.05, 0.6, -0.6, 0.12, GRAN * 1.06, "zZYy")
            for i in range(int(L / 3)):
                A.rect("hierro", -L / 2 + 3 * i + 1.5, -L / 2 + 3 * i + 1.58, -2.6, 0.05, GRAN_D * 0.6, 0.02)
            n = int(L / 13) if L > 13 else (1 if L > 7 and k % 2 else 0)
            k += 1
            for i in range(n):                                          # the globe lamps
                with at(0, -L / 2 + L * (i + 0.5) / n, -3.0):
                    A.limb("hierro", (0, 0, 0), (0, 4.0, 0), 0.1, 0.07, DARK * 2, 5); A.ball("plaster", 0, 4.25, 0, 0.33, (0.95, 0.94, 0.88), 6)
    q = np.random.default_rng(1973)
    def crowd(n, x0, x1, z0, z1, y, ok=lambda x, z: True):
        for _ in range(n):
            x, z = float(q.uniform(x0, x1)), float(q.uniform(z0, z1))
            if ok(x, z):
                O.visitor(x, y(x, z) if callable(y) else y, z, q)
    crowd(60, -66, 62, 103, 124, 0.06)
    crowd(36, -67, -61, -60, 100, 0.06); crowd(16, -40, 20, -107, -96, 0.06, lambda x, z: math.hypot(x + 2, z + 60) < 48)
    flight = lambda x, z: float(np.interp(z, [p[0] for p in STAIR_PROFILE], [p[1] for p in STAIR_PROFILE]))                 # noqa: E731
    crowd(70, -11, 38, 47, 100, flight); crowd(26, -10, 38, 28, 44, Y_POD)
    for i in range(5):                                                   # parasols of the terrace by the water
        x, z = -62.0, 92.0 + 6.5 * i
        with at(0, x, z):
            A.limb("hierro", (0, 0, 0), (0, 2.5, 0), 0.05, 0.05, (0.8, 0.8, 0.8), 4); A.prism("plaster", 2.0, 0.05, 2.3, 3.1, (0.93, 0.92, 0.88), 6)


def main():
    halls(); podium(); north_ends(); steps(); point()
    A.save(QID, look={SKIN: {"roughness": 0.42}}, vary=0.05)


if __name__ == "__main__":
    main()
