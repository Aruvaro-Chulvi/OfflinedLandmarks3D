"""
Arch of Constantine / Arco di Costantino (Q5786), Rome — the triple arch, its order, attic, sculpture and the fenced
paved area around it, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: dedicated by the Roman Senate to Constantine the Great in AD 315 (built 312–315), architect unknown;
much of its sculpture re-used from monuments of Trajan, Hadrian and Marcus Aurelius. Public domain.

What is modelled:
- The body: three bays through four marble piers, 25.7 m wide (it.wikipedia; 25.9 m with the projecting cornice,
  en.wikipedia), wall faces 7.2 m apart (7.4 m deep with the mouldings; OpenStreetMap traces the attic at 6.94 m);
  the central bay 6.5 m wide and 11.45 m high, the side bays 3.4 m wide and 7.4 m high, with their archivolts,
  impost mouldings and keystones.
- The order on each long face: four free-standing fluted Corinthian columns of giallo antico on tall pedestals
  (with their relief panels: Victories and prisoners), pilasters behind them, and the entablature (architrave,
  frieze, cornice) breaking forward over every column.
- The attic: the inscription panel in the middle of each long face (seven lines of letter sockets), the two pairs
  of Aurelian relief panels beside it, the eight Dacian prisoners (pavonazzetto statues) standing on the forward
  breaks over the columns, the long Trajanic relief panels on the short sides, the attic cornice and the roof.
- The Hadrianic roundels (tondi), two over each side bay on both long faces and one on each short side; the
  porphyry backing still left behind the western pair of the north face; the Constantinian frieze (a narrow band of
  small figures over the side bays and round the short sides); the Victories in the spandrels of the central bay;
  the Great Trajanic Frieze panels on the walls of the central passage. All relief is shallow panels with stylised
  figures (as seen from a few dozen metres).
- The paved area inside the low iron railing (OpenStreetMap way 683585709, 34.1 × 19.8 m) with its kerb.
- Not modelled: the streets and the cobbled square around, the Meta Sudans foundations, the Colosseum (its own
  model, Q10285), the lamp posts and bollards, the medieval damage and missing heads in detail.

Measurements (see meta.json for the sources):
- Plan and orientation: OpenStreetMap way 23590989 (25.43 × 6.94 m, long axis 102.9°), so the north face (towards
  the Colosseum and the Via Sacra) faces 12.9° and the south face (towards the Via di San Gregorio) 192.9°.
- Heights measured on a near-frontal photograph of the south face (Wikimedia Commons, «Arch of Constantine (Rome)
  - South side, from Via triumphalis.jpg»), scaled by the 25.7 m width and the 21 m height (±5 %): pedestals
  0–4.4 m, column shafts to 12.0 m, capitals to 13.1 m, entablature 13.1–15.2 m, attic 15.2–20.1 m, attic cornice
  to 21.0 m; inscription panel 8.6 m wide, 16.3–19.7 m; roundels 2.36 m across, centred at 10.4 m; Constantinian
  frieze 8.1–9.1 m; Dacians about 3 m tall on plinths at 17.0 m; columns on the axes x = ±5.05 and ±11.85 m.

Colours: weathered white Proconnesian/Luna marble (warm grey-cream), giallo antico columns (pale ochre), the Dacians
in pavonazzetto (white with violet veins), red-purple porphyry, dark sockets of the lost bronze letters.

Axes (docs/MODEL_SPEC.md): +Y up, the north face faces +Z (heading 12.9°), +X points to 282.9° (west-north-west,
towards the Palatine), origin on the ground at the centre of the central bay.

    python model_sources/Q5786_arch_of_constantine.py   -> models/Q5786/model.glb (+ triangles, footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, tube, cap, walls, triangulate, fbm, write_glb, METAL  # noqa: E402

rng = np.random.default_rng(315)

# ── Colours ──────────────────────────────────────────────────────────────────
MARBLE = np.array((0.80, 0.765, 0.69))       # weathered white marble
MARBLE_L = (0.85, 0.82, 0.75)                # mouldings, cornices
MARBLE_D = (0.66, 0.63, 0.57)                # base courses, foundations, shadowed recesses
RELIEF = (0.83, 0.79, 0.71)                  # carved figures
PANEL = (0.70, 0.665, 0.60)                  # the ground of a relief panel
GIALLO = (0.84, 0.75, 0.57)                  # giallo antico columns
PAVONAZ = (0.88, 0.85, 0.83)                 # pavonazzetto statues
PORPHYRY = (0.40, 0.21, 0.23)
SOCKET = (0.47, 0.44, 0.39)                  # holes of the lost bronze letters
PAVE = (0.70, 0.675, 0.62)                   # travertine slabs inside the railing
PAVE_J = (0.55, 0.53, 0.49)
KERB = (0.60, 0.58, 0.54)
IRON = (0.17, 0.18, 0.19)
FOUND = -3.0

# ── Dimensions ───────────────────────────────────────────────────────────────
W2 = 25.7 / 2                # half width of the body (x)
D2 = 3.6                     # wall faces of the long sides (z)
DA = 3.5                     # face of the attic (OSM traces the attic: 6.94 m)
CB, CB_SPRING = 3.25, 8.2    # central bay: half span, springing (crown 11.45 m)
SBX, SB, SB_SPRING = 8.1, 1.7, 5.7     # side bays: centre, half span, springing (crown 7.4 m)
COLS = (-11.85, -5.05, 5.05, 11.85)    # column axes
CZ = D2 + 0.95               # column axis in front of the wall
Y_PED, Y_CAP0, Y_CAP1 = 4.4, 12.0, 13.1
Y_ENT = 15.2                 # top of the entablature
Y_ATT = 20.1                 # top of the attic wall
Y_TOP = 21.0
# OpenStreetMap way 683585709 (the railing round the arch), in model metres
FENCE = [(17.2, 9.7), (17.3, -10.1), (-16.7, -10.1), (-16.8, 9.7)]


# ── Small helpers ────────────────────────────────────────────────────────────
def B(x0, x1, y0, y1, z0, z1, c):
    return box(x1 - x0, y1 - y0, z1 - z0, c).T((x0 + x1) / 2, y0, (z0 + z1) / 2)


def mirror_x(m):
    n = m.copy(); n.v[:, 0] *= -1; n.f = n.f[:, ::-1]; return n


def swap_xz(m):
    n = m.copy(); n.v = n.v[:, [2, 1, 0]]; n.f = n.f[:, ::-1]; return n


def turn(ms, ry):
    return [m.copy().R(0, ry, 0) for m in ms]


def stone(k=1.0):
    return tuple(np.clip(MARBLE * k * (1 + rng.normal(0, 0.015)), 0, 1))


def sphere(r, c, seg=8, rings=5):
    prof = [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, rings + 1)]
    return lathe(prof, c, seg)


def plate(outline, za, zb, c, back=False):
    """A prism in the x-y plane between z = za and z = zb (za < zb): front face at zb, edges, optional back."""
    P = [tuple(p) for p in outline]
    a = 0.0
    for i in range(len(P)):
        a += P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1]
    if a < 0:
        P = P[::-1]
    p2, tri = triangulate(P)
    V = [(x, y, zb) for x, y in p2]
    F = [tuple(t) for t in tri]
    if back:
        o = len(V); V += [(x, y, za) for x, y in p2]; F += [(o + t[0], o + t[2], o + t[1]) for t in tri]
    for i in range(len(P)):
        (x0, y0), (x1, y1) = P[i], P[(i + 1) % len(P)]
        o = len(V)
        V += [(x0, y0, za), (x1, y1, za), (x1, y1, zb), (x0, y0, zb)]
        F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    return Mesh(V, F, c)


def arc_pts(xc, ys, r, a0, a1, n):
    return [(xc + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(a0, a1, n + 1)]


def arch_band(xc, ys, r0, r1, za, zb, c, seg=24):
    """Half annulus (an archivolt) in the x-y plane, from z = za to zb."""
    return plate(arc_pts(xc, ys, r1, 0, math.pi, seg) + arc_pts(xc, ys, r0, math.pi, 0, seg), za, zb, c)


def arch_block(x0, x1, ys, ytop, z0, z1, c, seg=24):
    """The wall over a semicircular arch: front and back faces and the soffit through the wall."""
    r, xc = (x1 - x0) / 2, (x0 + x1) / 2
    arc = [(xc + r * math.cos(a), ys + r * math.sin(a)) for a in np.linspace(math.pi, 0, seg + 1)]
    out = []
    for z, flip in ((z0, True), (z1, False)):
        V = [(x, y, z) for x, y in arc] + [(x0, ytop, z), (x1, ytop, z)]
        TL, TR, h = seg + 1, seg + 2, seg // 2
        F = [(TL, i, i + 1) for i in range(h)] + [(TL, h, TR)] + [(TR, i, i + 1) for i in range(h, seg)]
        m = Mesh(V, F, c)
        if flip:
            m.f = m.f[:, ::-1]
        out.append(m)
    V, F = [], []
    for x, y in arc:
        V += [(x, y, z0), (x, y, z1)]
    for i in range(seg):
        a = 2 * i; F += [(a, a + 3, a + 1), (a, a + 2, a + 3)]
    out.append(Mesh(V, F, c))
    return merge(out)


def coffers(xc, ys, r, z0, z1, na, nz, frame=0.15):
    """Sunk coffers of a barrel vault along z (darker panels just inside the soffit)."""
    out = []
    da, dz = math.pi / na, (z1 - z0) / nz
    for i in range(na):
        for j in range(nz):
            a0, a1 = i * da + frame / r, (i + 1) * da - frame / r
            zc0, zc1 = z0 + j * dz + frame, z0 + (j + 1) * dz - frame
            rr = r - 0.02
            V = []
            for a in (a0, (a0 + a1) / 2, a1):
                V += [(xc + rr * math.cos(a), ys + rr * math.sin(a), zc0), (xc + rr * math.cos(a), ys + rr * math.sin(a), zc1)]
            out.append(Mesh(V, [(0, 1, 3), (0, 3, 2), (2, 3, 5), (2, 5, 4)], (0.64, 0.61, 0.55)))
    return out


def quad_xy(cx, cy, z, w, h, c):
    return Mesh([(cx - w / 2, cy - h / 2, z), (cx + w / 2, cy - h / 2, z), (cx + w / 2, cy + h / 2, z), (cx - w / 2, cy + h / 2, z)],
                [(0, 1, 2), (0, 2, 3)], c)


# ── Figures (stylised sculpture) ─────────────────────────────────────────────
def person(h, c, stride=0.5, hands=None, robe=False, wings=0.0, helmet=False, shield=False, weapon=None,
           lean=0.0, turn_=0.0, seg=6, cap_=False):
    """A standing figure at the origin facing +z, h tall. hands: two (dx, dy, dz) in units of h."""
    out = []
    if robe:
        out.append(lathe([(0.16 * h, 0), (0.15 * h, 0.2 * h), (0.12 * h, 0.46 * h), (0.11 * h, 0.56 * h)], c, seg))
    else:
        for s in (-1, 1):
            out.append(tube([(s * 0.06 * h, 0.5 * h, 0), (s * 0.075 * h, 0.26 * h, s * stride * 0.11 * h),
                             (s * 0.08 * h, 0.03 * h, s * stride * 0.2 * h)], 0.042 * h, c, 5))
    out.append(lathe([(0.10 * h, 0.46 * h), (0.12 * h, 0.56 * h), (0.13 * h, 0.70 * h), (0.10 * h, 0.78 * h),
                      (0.045 * h, 0.82 * h), (0.0, 0.83 * h)], c, seg))
    out.append(sphere(0.062 * h, c, 6, 4).T(0, 0.89 * h, 0))
    if helmet:
        out.append(cyl(0.07 * h, 0.0, 0.11 * h, c, 6).T(0, 0.92 * h, 0))
    if cap_:                                       # a Phrygian cap, its tip bent forwards
        out.append(tube([(0, 0.91 * h, -0.01 * h), (0, 0.97 * h, 0.0), (0, 1.0 * h, 0.04 * h)], 0.05 * h, c, 6))
    hands = hands or [(0.17, 0.48, 0.03), (-0.17, 0.48, 0.03)]
    tips = []
    for s, (dx, dy, dz) in zip((1, -1), hands):
        sh = np.array((s * 0.13 * h, 0.77 * h, 0.0)); hd = np.array((dx * h, dy * h, dz * h))
        el = (sh + hd) / 2 + np.array((s * 0.04 * h, -0.03 * h, -0.02 * h))
        out.append(tube([sh, el, hd], 0.032 * h, c, 5))
        tips.append(hd)
    if wings:
        for s in (-1, 1):
            w = plate([(0, 0), (0.42 * h, 0.2 * h), (0.55 * h, 0.55 * h), (0.25 * h, 0.35 * h)], -0.015 * h, 0.015 * h, c, back=True)
            w.R(0, s * (0.6 - 0.4 * wings), 0)
            if s < 0:
                w.v[:, 0] *= -1; w.f = w.f[:, ::-1]
            out.append(w.T(s * 0.05 * h, 0.7 * h, -0.08 * h))
    if shield:
        out.append(cyl(0.13 * h, 0.13 * h, 0.03 * h, c, 9).R(math.pi / 2, 0, 0).T(tips[1][0], tips[1][1], tips[1][2] + 0.04 * h))
    if weapon == "spear":
        out.append(tube([tips[0] - np.array((0, 0.45 * h, 0)), tips[0] + np.array((0, 0.6 * h, 0))], 0.012 * h, c, 4))
    elif weapon == "palm":
        out.append(tube([tips[0], tips[0] + np.array((0.08 * h, 0.5 * h, 0))], 0.02 * h, c, 4))
    m = merge(out)
    return m.R(0, turn_, 0).R(0, 0, lean)


def horse(h, c, rear=0.0):
    """A horse in profile along x (h = height at the withers)."""
    out = [sphere(0.5 * h, c, 8, 5).S(1.45, 0.62, 0.55).T(0, 0.95 * h, 0)]
    out.append(tube([(0.55 * h, 1.05 * h, 0), (0.8 * h, 1.45 * h, 0), (0.95 * h, 1.4 * h, 0)], 0.16 * h, c, 6))
    for sx in (-0.5, 0.5):
        for sz in (-0.15, 0.15):
            lift = rear if sx > 0 else 0.0
            out.append(tube([(sx * h, 0.8 * h, sz * h), (sx * h + lift * 0.3 * h, (0.35 + lift * 0.4) * h, sz * h),
                             (sx * h + lift * 0.45 * h, (0.0 + lift * 0.6) * h, sz * h)], 0.07 * h, c, 5))
    out.append(tube([(-0.7 * h, 1.0 * h, 0), (-0.95 * h, 0.55 * h, 0)], 0.08 * h, c, 5))
    m = merge(out)
    if rear:
        m.R(0, 0, rear * 0.5)
    return m


def squash(ms, D, k):
    """Press figures against the wall at z = D (relief)."""
    out = []
    for m in ms:
        m = m.copy(); m.v[:, 2] = D + (m.v[:, 2] - D) * k; out.append(m)
    return out


def scene(uc, w, y0, y1, D, seed, k=0.3, horses=0.15, density=1.0):
    """A relief scene: a row of figures (and a horse or two) between u = uc ± w/2 on the face z = D."""
    rr = np.random.default_rng(seed)
    n = max(2, int(w / (0.85 * (y1 - y0) / 2.2) * density))
    figs = []
    for i in range(n):
        u = uc - w / 2 + (i + 0.5) * w / n + rr.normal(0, 0.06 * w / n)
        h = (y1 - y0) * rr.uniform(0.72, 0.88)
        if rr.random() < horses:
            figs.append(horse(h * 0.42, RELIEF, rear=rr.uniform(0, 0.5)).S(rr.choice([-1, 1]), 1, 1).T(u, y0 + 0.05, D + 0.2))
        else:
            figs.append(person(h, RELIEF, stride=rr.uniform(0.2, 0.9), robe=rr.random() < 0.45, helmet=rr.random() < 0.3,
                               weapon=rr.choice(["spear", None, None]), lean=rr.normal(0, 0.08),
                               turn_=rr.normal(0, 0.4)).T(u, y0 + 0.04, D + 0.2))
    for m in figs:
        m.v += rr.normal(0, 0.01, m.v.shape)
    return squash(figs, D, k)


def framed_panel(uc, w, y0, y1, D, seed, frame=0.14, depth=0.12, **kw):
    """A rectangular relief panel: raised frame, sunk darker ground, figures."""
    out = [B(uc - w / 2 - frame, uc + w / 2 + frame, y0 - frame, y0, D, D + depth, MARBLE_L),
           B(uc - w / 2 - frame, uc + w / 2 + frame, y1, y1 + frame, D, D + depth, MARBLE_L),
           B(uc - w / 2 - frame, uc - w / 2, y0, y1, D, D + depth, MARBLE_L),
           B(uc + w / 2, uc + w / 2 + frame, y0, y1, D, D + depth, MARBLE_L),
           quad_xy(uc, (y0 + y1) / 2, D + 0.01, w, y1 - y0, PANEL)]
    return out + scene(uc, w, y0 + 0.05, y1 - 0.05, D, seed, **kw)


def roundel(uc, yc, D, seed, r=1.18, porphyry=False):
    """A Hadrianic tondo: moulded ring, darker ground, a hunting or sacrifice scene."""
    out = []
    if porphyry:
        out.append(B(uc - r - 0.25, uc + r + 0.25, yc - r - 0.3, yc + r + 0.3, D, D + 0.04, PORPHYRY))
    ring = [(uc + (r + 0.12) * math.cos(a), yc + (r + 0.12) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 29)[:-1]]
    inner = [(uc + r * math.cos(a), yc + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 29)[:-1]]
    out.append(plate(ring, D, D + 0.14, MARBLE_L))
    disc = Mesh([(x, y, D + 0.16) for x, y in inner] + [(uc, yc, D + 0.16)],
                [(28, i, (i + 1) % 28) for i in range(28)], PANEL)
    out.append(disc)
    rr = np.random.default_rng(seed)
    figs = []
    for i in range(3):
        u = uc + (i - 1) * 0.62 + rr.normal(0, 0.05)
        h = 1.55 if i != 1 else 1.7
        if i == 1 and rr.random() < 0.5:
            figs.append(horse(0.75, RELIEF, rear=0.3).T(u, yc - 0.85, D + 0.3))
        else:
            figs.append(person(h, RELIEF, stride=0.6, robe=rr.random() < 0.4, weapon=rr.choice(["spear", None])).T(u, yc - 0.95, D + 0.3))
    return out + squash(figs, D + 0.16, 0.25)


def frieze(u0, u1, y0, y1, D, seed):
    """The Constantinian frieze: a band of small, densely packed figures."""
    out = [quad_xy((u0 + u1) / 2, (y0 + y1) / 2, D + 0.01, u1 - u0, y1 - y0, PANEL),
           B(u0, u1, y1, y1 + 0.1, D, D + 0.1, MARBLE_L), B(u0, u1, y0 - 0.1, y0, D, D + 0.1, MARBLE_L)]
    rr = np.random.default_rng(seed)
    u = u0 + 0.25
    figs = []
    while u < u1 - 0.25:
        h = (y1 - y0) * rr.uniform(0.75, 0.92)
        prof = [(0.13 * h, 0), (0.12 * h, 0.45 * h), (0.14 * h, 0.7 * h), (0.07 * h, 0.82 * h), (0.0, 0.84 * h)]
        m = merge([lathe(prof, RELIEF, 5), sphere(0.075 * h, RELIEF, 5, 3).T(0, 0.9 * h, 0)])
        figs.append(m.R(0, 0, rr.normal(0, 0.1)).T(u, y0 + 0.03, D + 0.12))
        u += rr.uniform(0.32, 0.45)
    return out + squash(figs, D, 0.5)


def victory(u, y, D, ang, h=3.2):
    """A flying Victory in the spandrel of the central bay (a flat relief), lying along the extrados, feet
    outwards, head towards the crown, a wing spread up behind her and a trophy held forwards."""
    def P(pts):
        return [(x * h, yy * h) for x, yy in pts]
    parts = [plate(P([(-0.2, 0.0), (0.05, -0.03), (0.13, 0.25), (0.11, 0.56), (-0.11, 0.56), (-0.14, 0.3)]), 0.0, 0.16, RELIEF),
             plate(P([(-0.11, 0.55), (0.11, 0.55), (0.09, 0.8), (-0.09, 0.8)]), 0.0, 0.2, RELIEF),
             plate([(0.075 * h * math.cos(a), 0.89 * h + 0.075 * h * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 11)[:-1]],
                   0.0, 0.2, RELIEF),
             plate(P([(0.06, 0.72), (0.42, 1.02), (0.5, 0.86), (0.36, 0.7), (0.16, 0.56)]), -0.02, 0.1, RELIEF),
             plate(P([(-0.06, 0.72), (-0.04, 0.78), (-0.36, 0.98), (-0.4, 0.92)]), 0.0, 0.14, RELIEF),
             plate(P([(-0.44, 0.88), (-0.34, 0.86), (-0.36, 1.08), (-0.46, 1.1)]), 0.0, 0.12, RELIEF)]
    m = merge(parts)
    m.c[:] = (0.9, 0.87, 0.80)
    if u < 0:
        m.v[:, 0] *= -1; m.f = m.f[:, ::-1]
    m.R(0, 0, ang).T(u, y, D)
    return [m]


def dacian(x, y, z):
    """A Dacian prisoner (pavonazzetto): long tunic and cloak, Phrygian cap, hands crossed in front."""
    m = person(2.95, PAVONAZ, robe=True, hands=[(0.04, 0.56, 0.12), (-0.04, 0.58, 0.12)], cap_=True, seg=8)
    cloak = plate([(-0.42, 1.0), (0.42, 1.0), (0.36, 2.35), (-0.36, 2.35)], -0.18, -0.06, PAVONAZ, back=True)
    base = B(-0.5, 0.5, 0.0, 0.22, -0.42, 0.42, MARBLE_L)
    m = merge([m.T(0, 0.22, 0), cloak.T(0, 0.22, 0), base])
    m.v += rng.normal(0, 0.008, m.v.shape)
    return m.T(x, y, z)


# ── The order ────────────────────────────────────────────────────────────────
def column(x, z):
    out = []
    # attic base: plinth and two tori
    out.append(B(x - 0.62, x + 0.62, Y_PED, Y_PED + 0.2, z - 0.62, z + 0.62, MARBLE_L))
    out.append(lathe([(0.6, Y_PED + 0.2), (0.6, Y_PED + 0.33), (0.52, Y_PED + 0.38), (0.5, Y_PED + 0.45), (0.55, Y_PED + 0.5),
                      (0.48, Y_PED + 0.58)], MARBLE_L, 16).T(x, 0, z))
    # fluted shaft of giallo antico with a slight entasis (flutes as a ribbed profile)
    seg = 24
    a = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    ys = np.linspace(Y_PED + 0.58, Y_CAP0 - 0.12, 7)
    V, F = [], []
    for y in ys:
        t = (y - ys[0]) / (ys[-1] - ys[0])
        r = 0.46 * (1 - 0.12 * t ** 1.5)
        for k, th in enumerate(a):
            rk = r * (0.95 if k % 2 else 1.0)
            V.append((x + rk * math.cos(th), y, z + rk * math.sin(th)))
    for i in range(len(ys) - 1):
        for j in range(seg):
            k = (j + 1) % seg
            p, q = i * seg + j, i * seg + k
            F += [(p, p + seg, q + seg), (p, q + seg, q)]
    col = (np.array(GIALLO) * (1 + rng.normal(0, 0.02))).clip(0, 1)
    out.append(Mesh(V, F, tuple(col)))
    out.append(lathe([(0.44, Y_CAP0 - 0.12), (0.47, Y_CAP0 - 0.05), (0.42, Y_CAP0)], MARBLE_L, 16).T(x, 0, z))
    # Corinthian capital: a bell of two rows of leaves and corner volutes under the abacus
    out.append(lathe([(0.42, Y_CAP0), (0.50, Y_CAP0 + 0.35), (0.56, Y_CAP0 + 0.5), (0.47, Y_CAP0 + 0.55), (0.55, Y_CAP0 + 0.85),
                      (0.62, Y_CAP0 + 0.95)], (0.80, 0.77, 0.70), 12).T(x, 0, z))
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(sphere(0.13, MARBLE_L, 6, 3).T(x + sx * 0.55, Y_CAP0 + 0.87, z + sz * 0.55))
    out.append(B(x - 0.72, x + 0.72, Y_CAP0 + 0.95, Y_CAP1, z - 0.72, z + 0.72, MARBLE_L))
    return out


def pedestal(x, seed):
    """The tall pedestal of a column against the wall z = D2 (+z face), with relief panels."""
    z0, z1 = D2 - 0.05, CZ + 0.85
    out = [B(x - 0.95, x + 0.95, FOUND, 0.55, z0, z1 + 0.12, MARBLE_D),
           B(x - 0.88, x + 0.88, 0.55, 0.8, z0, z1 + 0.06, MARBLE_L),
           B(x - 0.82, x + 0.82, 0.8, 3.75, z0, z1, stone(0.98)),
           B(x - 0.9, x + 0.9, 3.75, 4.0, z0, z1 + 0.07, MARBLE_L),
           B(x - 0.95, x + 0.95, 4.0, Y_PED, z0, z1 + 0.12, stone(1.03))]
    # front: a Victory with a trophy above two prisoners; sides: soldiers with prisoners (shallow)
    out.append(quad_xy(x, 2.27, z1 + 0.01, 1.3, 2.5, PANEL))
    rr = np.random.default_rng(seed)
    figs = [person(1.45, RELIEF, robe=True, wings=1.0, hands=[(0.25, 0.95, 0.1), (-0.25, 0.95, 0.1)]).T(x, 2.1, z1 + 0.15),
            person(0.95, RELIEF, robe=True).R(0, 0, 0.15).T(x - 0.4, 1.05, z1 + 0.15),
            person(0.95, RELIEF, robe=True).R(0, 0, -0.15).T(x + 0.4, 1.05, z1 + 0.15)]
    for s in (-1, 1):
        xf = x + s * 0.82
        sp = [person(2.0, RELIEF, stride=rr.uniform(0.3, 0.8), helmet=True, weapon="spear").R(0, s * math.pi / 2, 0).T(xf + s * 0.15, 1.05, (z0 + z1) / 2 + 0.3),
              person(1.6, RELIEF, robe=True).R(0, s * math.pi / 2, 0).T(xf + s * 0.15, 1.05, (z0 + z1) / 2 - 0.4)]
        for m in sp:
            m.v[:, 0] = xf + (m.v[:, 0] - xf) * 0.25
        figs += sp
    return out + squash(figs, z1, 0.25)


def face_order(seed0):
    """Columns, pedestals, pilasters and the forward breaks of the entablature on the +z face."""
    out = []
    for i, x in enumerate(COLS):
        out += pedestal(x, seed0 + i)
        out += column(x, CZ)
        # the pilaster behind the column
        out.append(B(x - 0.5, x + 0.5, Y_PED, Y_CAP0, D2, D2 + 0.12, stone(1.02)))
        out.append(B(x - 0.6, x + 0.6, Y_CAP0, Y_CAP1, D2, D2 + 0.22, MARBLE_L))
        # the forward break of the entablature over the column
        z1 = CZ + 0.72
        out.append(B(x - 0.75, x + 0.75, Y_CAP1, Y_CAP1 + 0.7, D2, z1, stone(1.02)))           # architrave
        out.append(B(x - 0.75, x + 0.75, Y_CAP1 + 0.7, Y_CAP1 + 1.3, D2, z1 - 0.03, stone(0.98)))  # frieze
        out.append(B(x - 0.95, x + 0.95, Y_CAP1 + 1.3, Y_CAP1 + 1.55, D2, z1 + 0.2, MARBLE_L))    # bed moulding
        out.append(B(x - 1.1, x + 1.1, Y_CAP1 + 1.55, Y_ENT, D2, z1 + 0.4, MARBLE_L))             # cornice
        for k in range(-2, 3):                                                                  # modillions
            out.append(B(x + k * 0.38 - 0.08, x + k * 0.38 + 0.08, Y_CAP1 + 1.32, Y_CAP1 + 1.55, z1 + 0.05, z1 + 0.3, MARBLE_L))
        # the plinth of the Dacian on the attic, rising from the break
        out.append(B(x - 0.75, x + 0.75, Y_ENT, 16.75, DA, z1 - 0.05, stone(1.0)))
        out.append(B(x - 0.85, x + 0.85, 16.75, 17.0, DA, z1 + 0.05, MARBLE_L))
        out.append(dacian(x, 17.0, CZ - 0.05))
    return out


# ── Faces ────────────────────────────────────────────────────────────────────
def long_face(seed0, porphyry_west=False):
    """Everything carved on a long face, built facing +z (D2 / DA)."""
    out = face_order(seed0)
    # archivolts, impost blocks and keystones
    out.append(arch_band(0.0, CB_SPRING, CB, CB + 0.55, D2, D2 + 0.12, MARBLE_L, 28))
    out.append(arch_band(0.0, CB_SPRING, CB + 0.55, CB + 0.75, D2, D2 + 0.2, MARBLE_L, 28))
    out.append(B(-0.42, 0.42, CB_SPRING + CB - 0.1, CB_SPRING + CB + 1.1, D2, D2 + 0.45, MARBLE_L))        # keystone (a god)
    out.append(person(1.0, RELIEF, robe=True).S(1, 1, 0.3).T(0, CB_SPRING + CB + 0.05, D2 + 0.48))
    for s in (-1, 1):
        xs = s * SBX
        out.append(arch_band(xs, SB_SPRING, SB, SB + 0.4, D2, D2 + 0.12, MARBLE_L, 20))
        out.append(arch_band(xs, SB_SPRING, SB + 0.4, SB + 0.55, D2, D2 + 0.18, MARBLE_L, 20))
        out.append(B(xs - 0.3, xs + 0.3, SB_SPRING + SB - 0.1, SB_SPRING + SB + 0.7, D2, D2 + 0.35, MARBLE_L))
        # impost mouldings of the side bay, round its two piers' fronts
        for xe in (xs - SB, xs + SB):
            lo, hi = (xe - 0.45, xe) if xe < xs else (xe, xe + 0.45)
            out.append(B(lo, hi, SB_SPRING - 0.35, SB_SPRING, D2, D2 + 0.15, MARBLE_L))
        # river gods / Victories in the side-bay spandrels (shallow), the frieze, the roundels
        out.append(quad_xy(xs - SB - 0.35, SB_SPRING + SB - 0.3, D2 + 0.01, 0.6, 1.2, PANEL))
        out.append(quad_xy(xs + SB + 0.35, SB_SPRING + SB - 0.3, D2 + 0.01, 0.6, 1.2, PANEL))
        out += frieze(s * 5.65 if s > 0 else -11.25, s * 11.25 if s > 0 else -5.65, 8.1, 9.05, D2, seed0 + 20 + s)
        for k, u in enumerate((s * 6.77, s * 9.43)):
            out += roundel(u, 10.45, D2, seed0 + 30 + 2 * s + k, porphyry=porphyry_west and s > 0)
        # «VOTIS X / VOTIS XX» (north) or «SIC X / SIC XX» (south) over the roundels
        out.append(quad_xy(xs, 11.85, D2 + 0.02, 1.6, 0.2, SOCKET))
    # impost of the central bay on the pier fronts
    for s in (-1, 1):
        out.append(B(min(s * CB, s * (CB + 0.5)), max(s * CB, s * (CB + 0.5)), CB_SPRING - 0.45, CB_SPRING, D2, D2 + 0.2, MARBLE_L))
    # the Victories in the spandrels of the central bay
    out += victory(-4.2, 10.6, D2, -0.9, 2.2) + victory(4.2, 10.6, D2, 0.9, 2.2)
    # entablature along the wall
    out.append(B(-W2, W2, Y_CAP1, Y_CAP1 + 0.7, D2, D2 + 0.12, stone(1.02)))
    out.append(B(-W2, W2, Y_CAP1 + 1.3, Y_CAP1 + 1.55, D2, D2 + 0.25, MARBLE_L))
    out.append(B(-W2 - 0.3, W2 + 0.3, Y_CAP1 + 1.55, Y_ENT, D2, D2 + 0.55, MARBLE_L))
    u = -W2 + 0.3
    while u < W2:
        if all(abs(u - x) > 1.15 for x in COLS):
            out.append(B(u - 0.07, u + 0.07, Y_CAP1 + 1.32, Y_CAP1 + 1.55, D2 + 0.2, D2 + 0.45, MARBLE_L))
        u += 0.42
    # attic: base moulding, the inscription, four Aurelian panels, cornice
    out.append(B(-W2, W2, Y_ENT, Y_ENT + 0.45, DA, DA + 0.18, MARBLE_L))
    out.append(B(-4.45, 4.45, 16.15, 19.85, DA, DA + 0.1, stone(1.04)))
    out.append(B(-4.3, 4.3, 16.3, 19.7, DA + 0.1, DA + 0.12, stone(0.97)))
    rr = np.random.default_rng(seed0 + 9)
    for k in range(7):                                         # the seven lines of letter sockets, word by word
        y = 19.35 - k * 0.47
        u, u1 = -3.95, 3.95
        while u < u1 - 0.2:
            w = min(rr.uniform(0.5, 1.5), u1 - u)
            out.append(quad_xy(u + w / 2, y, DA + 0.125, w, 0.22, SOCKET))
            u += w + 0.16
    for s in (-1, 1):
        for k, u in enumerate((s * 7.25, s * 9.65)):
            out += framed_panel(u, 2.15, 16.2, 19.55, DA, seed0 + 40 + 2 * s + k, frame=0.12, k=0.3, horses=0.12)
    out.append(B(-W2 - 0.1, W2 + 0.1, Y_ATT - 0.1, Y_ATT + 0.25, DA, DA + 0.22, MARBLE_L))
    return out


def short_face(seed0):
    """Everything carved on a short side, built facing +z at z = W2 (u along the depth)."""
    out = []
    D = W2
    # corner pilasters
    for s in (-1, 1):
        out.append(B(s * (D2 - 0.35) - 0.35, s * (D2 - 0.35) + 0.35, Y_PED, Y_CAP0, D, D + 0.1, stone(1.02)))
    out += frieze(-D2 + 0.7, D2 - 0.7, 8.1, 9.05, D, seed0)
    out += roundel(0.0, 10.45, D, seed0 + 1)
    out.append(B(-D2, D2, Y_CAP1, Y_CAP1 + 0.7, D, D + 0.12, stone(1.02)))
    out.append(B(-D2 - 0.3, D2 + 0.3, Y_CAP1 + 1.3, Y_CAP1 + 1.55, D, D + 0.25, MARBLE_L))
    out.append(B(-D2 - 0.55, D2 + 0.55, Y_CAP1 + 1.55, Y_ENT, D, D + 0.55, MARBLE_L))
    out.append(B(-DA, DA, Y_ENT, Y_ENT + 0.45, D, D + 0.18, MARBLE_L))
    out += framed_panel(0.0, 5.5, 16.15, 19.6, D, seed0 + 2, frame=0.15, k=0.3, horses=0.25)    # the Trajanic battle
    out.append(B(-DA - 0.1, DA + 0.1, Y_ATT - 0.1, Y_ATT + 0.25, D, D + 0.22, MARBLE_L))
    return out


def passage_reliefs():
    """The Great Trajanic Frieze in the central passage (LIBERATORI VRBIS / FVNDATORI QVIETIS), built on the
    passage walls, built as a +z face at z = −CB and turned."""
    out = []
    for s in (-1, 1):
        face = framed_panel(0.0, 5.6, 3.6, 7.55, -CB, 70 + s, frame=0.14, k=0.3, horses=0.3)
        face.append(quad_xy(0.0, 7.85, -CB + 0.02, 3.0, 0.22, SOCKET))
        out += turn(face, s * math.pi / 2)
    return out


# ── The body ─────────────────────────────────────────────────────────────────
def body():
    out = []
    # piers
    for x0, x1 in ((CB, SBX - SB), (SBX + SB, W2)):
        for sx in (-1, 1):
            out.append(B(min(sx * x0, sx * x1), max(sx * x0, sx * x1), FOUND, Y_ENT, -D2, D2, stone()))
    # the arches
    out.append(arch_block(-CB, CB, CB_SPRING, Y_ENT, -D2, D2, stone(), 32))
    out += coffers(0.0, CB_SPRING, CB, -D2 + 0.3, D2 - 0.3, 7, 8)
    out.append(B(-CB, CB, FOUND, 0.0, -D2, D2, MARBLE_D))
    for sx in (-1, 1):
        out.append(arch_block(sx * SBX - SB, sx * SBX + SB, SB_SPRING, Y_ENT, -D2, D2, stone(), 20))
        out += coffers(sx * SBX, SB_SPRING, SB, -D2 + 0.3, D2 - 0.3, 5, 8)
        out.append(B(sx * SBX - SB, sx * SBX + SB, FOUND, 0.0, -D2, D2, MARBLE_D))
        # impost bands inside the passages
        for xe in (sx * SBX - SB, sx * SBX + SB):
            out.append(B(xe - 0.12, xe + 0.12, SB_SPRING - 0.35, SB_SPRING, -D2, D2, MARBLE_L))
        out.append(B(sx * CB - 0.15, sx * CB + 0.15, CB_SPRING - 0.45, CB_SPRING, -D2, D2, MARBLE_L))
    # base course round the whole body
    out.append(B(-W2 - 0.12, W2 + 0.12, 0.0, 0.55, -D2 - 0.12, -D2, MARBLE_D))
    out.append(B(-W2 - 0.12, W2 + 0.12, 0.0, 0.55, D2, D2 + 0.12, MARBLE_D))
    for sx in (-1, 1):
        out.append(B(min(sx * W2, sx * (W2 + 0.12)), max(sx * W2, sx * (W2 + 0.12)), 0.0, 0.55, -D2 - 0.12, D2 + 0.12, MARBLE_D))
    # the attic block, its cornice and the roof
    out.append(B(-W2 + 0.0, W2 - 0.0, Y_ENT, Y_ATT, -DA, DA, stone(1.01)))
    out.append(B(-W2 - 0.35, W2 + 0.35, Y_ATT + 0.15, Y_ATT + 0.55, -DA - 0.35, DA + 0.35, MARBLE_L))
    out.append(B(-W2 - 0.5, W2 + 0.5, Y_ATT + 0.55, Y_TOP, -DA - 0.5, DA + 0.5, MARBLE_L))
    out.append(B(-W2 + 0.4, W2 - 0.4, Y_TOP, Y_TOP + 0.12, -DA + 0.3, DA - 0.3, (0.62, 0.6, 0.56)))       # roof slabs
    # the small windows of the attic chamber (dark), seen on the photos under the inscription's ends
    for s in (-1, 1):
        for zf in (DA + 0.005, -DA - 0.005):
            m = quad_xy(s * 4.9, 16.3, zf, 0.35, 0.4, (0.12, 0.11, 0.10))
            if zf < 0:
                m.f = m.f[:, ::-1]
            out.append(m)
    return out


# ── The paved area and the railing ───────────────────────────────────────────
def paving():
    out, iron = [], []
    hole_x, hole_z = W2 + 0.1, D2 + 0.1
    out.append(cap(FENCE, 0.03, PAVE, holes=[[(-hole_x, -hole_z), (hole_x, -hole_z), (hole_x, hole_z), (-hole_x, hole_z)]]))
    out.append(cap([(-hole_x, -hole_z), (hole_x, -hole_z), (hole_x, hole_z), (-hole_x, hole_z)], 0.02, (0.64, 0.62, 0.57)))
    # joints of the slabs: a few lines parallel to the arch
    for z in (-8.0, -6.2, 6.2, 8.0):
        out.append(cap([(-16.6, z - 0.06), (17.1, z - 0.06), (17.1, z + 0.06), (-16.6, z + 0.06)], 0.04, PAVE_J))
    # kerb and the skirt down to the foundations
    out.append(walls(FENCE, FOUND + 1.0, 0.25, KERB))
    for i in range(4):
        (xa, za), (xb, zb) = FENCE[i], FENCE[(i + 1) % 4]
        L = math.hypot(xb - xa, zb - za)
        ux, uz = (xb - xa) / L, (zb - za) / L
        nx, nz = uz, -ux                                    # inward normal (FENCE is clockwise in x-z seen from +y)
        if (nx * (0 - xa) + nz * (0 - za)) < 0:
            nx, nz = -nx, -nz
        q = [(xa, za), (xb, zb), (xb + nx * 0.35, zb + nz * 0.35), (xa + nx * 0.35, za + nz * 0.35)]
        out.append(cap(q, 0.25, KERB))
        # the railing: posts every 2.4 m, bars every 0.24 m, two rails
        mx, mz = xa + nx * 0.17, za + nz * 0.17
        n = int(L / 0.24)
        for k in range(n + 1):
            t = k / n
            x, z = mx + (xb - xa) * t, mz + (zb - za) * t
            post = k % 10 == 0
            w = 0.07 if post else 0.025
            hh = 2.45 if post else 2.3
            iron.append(B(x - w, x + w, 0.25, hh, z - w, z + w, IRON))
        ang = math.atan2(zb - za, xb - xa)
        for y in (0.45, 2.15):
            r = box(L, 0.06, 0.04, IRON).R(0, -ang, 0)
            iron.append(r.T((xa + xb) / 2 + nx * 0.17, y, (za + zb) / 2 + nz * 0.17))
    return out, iron


# ── Assembly ─────────────────────────────────────────────────────────────────
def build():
    arch = body()
    deco = []
    deco += long_face(100, porphyry_west=True)                       # north face (+z): VOTIS X / VOTIS XX
    deco += turn(long_face(200), math.pi)                             # south face (−z): SIC X / SIC XX
    deco += turn(short_face(300), math.pi / 2)                        # +x (west-north-west, the Palatine side)
    deco += turn(short_face(400), -math.pi / 2)                       # −x (east-south-east, the Colosseum side)
    deco += passage_reliefs()
    stone_m = merge(arch + deco)
    k = 0.94 + 0.08 * fbm(stone_m.v, 0.12, 7, 2)
    stone_m.c = np.clip(stone_m.c * k[:, None], 0, 1)
    ground, iron = paving()
    return [("arco", stone_m), ("area", merge(ground)), ("cancellata", merge(iron), {"material": "iron"})]


FOOTPRINT = [(18.3, 10.7), (18.3, -11.1), (-17.8, -11.1), (-17.8, 10.7)]


def main():
    out_dir = ROOT / "models" / "Q5786"
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = build()
    tris, size = write_glb(out_dir / "model.glb", parts, roughness=0.9, materials={"iron": METAL})
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.2f}..{hi[0]:.2f}, "
          f"y {lo[1]:.2f}..{hi[1]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}")
    meta = out_dir / "meta.json"
    if meta.exists():
        mj = json.loads(meta.read_text(encoding="utf-8"))
        mj["triangles"] = int(tris)
        mj["footprint"] = [list(p) for p in FOOTPRINT]
        meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
