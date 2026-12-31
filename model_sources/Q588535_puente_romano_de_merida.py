"""
Puente romano de Mérida (Q588535), over the Guadiana — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the Roman bridge of Augusta Emerita (late 1st century BC), about 60 granite arches in three stretches,
the middle one rebuilt in 1611 and repaired in the 19th century. Public domain.

Measurements (see meta.json for the sources):
- OpenStreetMap ways 25024396, 1075066789, 391413815 (the footway, 783.7 m) and their nodes bridge:support=pier.
- PNOA orthophoto (IGN, CC BY 4.0): the line and width of the deck (6.8 m), the round cutwaters of the city stretch,
  the pointed ones of 1611, the low ones of the dry stretch (one pier every 8–9.5 m), the two round balconies at
  x = -157, the small ones at x = 102 and 320, the ramps of the Humilladero (x = -258) and San Antonio (x = 112).
- IGN MDS05 and the length of the shadows: the deck about 8.5 m over the water (the older model had 12 m).
- Photographs on Wikimedia Commons: rusticated ashlar, piers a little wider than the arches they carry, a small arch
  over each pier, voussoirs, the coping of the parapets, paving, lamps with banners.
- IGN MDT05: the water at 202.0 m (y = 0), both banks.

Axes (docs/MODEL_SPEC.md): +Y up, y = 0 the water; the bridge along X (+X south-west, away from the city); the
downstream face is +Z (321.45°); the origin on the axis at the middle of the footway.

    python model_sources/Q588535_puente_romano_de_merida.py   -> models/Q588535/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import bridgekit as K  # noqa: E402
import damkit  # noqa: E402
from ground_fill import terrain_height  # noqa: E402

QID = "Q588535"
arr = np.array
GRAN = arr((0.89, 0.82, 0.705))        # rusticated granite, golden
GRAN_M = arr((0.86, 0.81, 0.72))       # the work of 1611 and of the 19th century
COPE = arr((0.78, 0.74, 0.67))         # the weathered parapet
PAVE = arr((0.70, 0.67, 0.62))
GRASS = arr((0.50, 0.51, 0.30))
S_, P_ = "sillares", "empedrado"
W = 3.4                                # half the width between the faces

# the relief keeps the foot of the bridge as a hump under the last arches
damkit.lower(QID, lambda x, z: (x > 312) & (x < 374) & (abs(z) < 13), 204.8)
TH = terrain_height(QID)
DECK = [(-400, 8.4), (-370, 8.5), (-300, 8.8), (-200, 9.2), (-100, 8.7), (0, 8.5), (100, 8.6), (250, 8.8), (315, 8.5), (350, 7.4),
        (388, 5.3), (400, 5.2)]
ZC = [(-392, 1.4), (-300, 1.15), (-150, 0.65), (0, 0.0), (150, 0.05), (250, 0.2), (330, 0.6), (392, 1.6)]
PIERS = [-370.7, -356.8, -341.8, -326.1, -311.0, -297.0, -284.0, -270.5, -255.9, -236.2, -216.4, -196.8, -177.2, -157.7, -141.0,
         -124.4, -111.9, -99.4, -87.1, -74.9, -61.0, -45.0, -30.0, -15.8, -1.0, 11.3, 22.5, 36.4, 47.7, 62.3, 74.5, 84.0,
         93.2, 102.4, 112.2, 120.0, 128.5, 137.6, 148.0, 157.2, 166.6, 176.0, 185.5, 195.0, 204.3, 213.6, 223.0, 232.4, 241.8,
         251.2, 260.8, 270.3, 279.0, 286.8, 294.5, 306.0, 314.0, 323.0, 331.0, 339.0, 346.5, 354.5, 365.0]
NE, SW = -384.0, 372.5                 # where the masonry becomes solid
END0, END1 = -391.0, 388.0


def gy(x, z):
    return float(np.asarray(TH(x, z + zc(x))).ravel()[0]) + 0.9                        # over the water


def deck(x):
    return float(np.interp(x, *zip(*DECK)))


def zc(x):
    return np.interp(x, *zip(*ZC))


def low(x):
    return min(gy(x + i, z) for i in (-3, 0, 3) for z in (-6, 0, 6)) - 1.2


def part(x):
    return "ne" if x < -262 else "1611" if x < -150 else "mid" if x < 113 else "dry"


def half(x):
    k = part(x)
    return {"ne": 2.75, "1611": 2.7, "mid": 2.35, "dry": 1.6}[k]


def arches():
    r = np.random.default_rng(588535)
    top = lambda x: deck(x) - 0.1                                                      # noqa: E731
    X = [NE - 2.75] + PIERS + [SW + 1.6]
    bays = []
    for xa, xb in zip(X, X[1:]):
        a, b = xa + half(xa + 0.1), xb - half(xb - 0.1)
        m = (a + b) / 2
        crown = min(deck(a), deck(b)) - (1.25 if part(m) != "dry" else 1.05)
        g = max(gy(m, 0), 0.0)
        ys = max(crown - (b - a) / 2, g + 0.5 if part(m) == "dry" else 0.5)
        bays.append(K.Bay(a, b, ys, crown - ys))
    imp = [min(p.ys, q.ys) for p, q in zip(bays, bays[1:])]                            # the head of each pier
    small = {}
    for i, x in enumerate(PIERS):
        if part(x) in ("ne", "mid") and x not in (-370.7, 102.4, 112.2) and abs(x + 270.5) > 1 and deck(x) - imp[i] > 4.2:
            small[i] = (0.85, imp[i] + 0.75, min(imp[i] + 2.7, deck(x) - 2.4))
    for i, b in enumerate(bays):
        c = (GRAN_M if part((b.a + b.b) / 2) == "1611" else GRAN) * r.uniform(0.985, 1.015)
        base = min(b.ys, *(imp[j] for j in (i - 1, i) if 0 <= j < len(imp)))
        K.spandrel(S_, b, X[i], X[i + 1], 0, 0, base, c, W, top, small.get(i - 1), small.get(i))
        I = K.voussoirs("dovela", b, 0.75 if part(X[i]) == "dry" else 0.95, c * 1.03, W, r)
        P = ([(b.a, base)] if base < b.ys - 0.02 else []) + I + ([(b.b, base)] if base < b.ys - 0.02 else [])
        K.vault(S_, P, c * 0.9, W, ((b.a + b.b) / 2, b.ys))
    for i, (h, y0, y1) in small.items():
        x = PIERS[i]
        o = K.hole(x - h, x + h, y0, y1)
        K.vault(S_, o, GRAN * 0.85, W, (x, y1 - 0.3))
        O = K.hole(x - h - 0.4, x + h + 0.4, y0, y1)
        for s in (1, -1):
            with A.at(0 if s > 0 else 180):
                A.strip("dovela", [(u * s, v) for u, v in o], [(u * s, v) for u, v in O], GRAN * 1.03, W + 0.06)
        A.add(S_, [(x - h, y0, W), (x + h, y0, W), (x + h, y0, -W), (x - h, y0, -W)], GRAN, (0, 1, 0))
    for i, x in enumerate(PIERS):                                                      # piers and cutwaters
        k, h, y0, y1 = part(x), half(x), low(x), imp[i]
        c = (GRAN_M if k == "1611" else GRAN) * r.uniform(0.95, 1.02)
        e, d = (0.32, 0.28) if k != "dry" else (0.12, 0.12)
        n = max(1, round((y1 - max(y0, -0.5)) / 0.9))
        ys = [y0] + list(np.linspace(max(y0, -0.5), y1, n + 1))[1:]
        for a, b in zip(ys, ys[1:]):
            j = r.uniform(-0.05, 0.05, 2)
            A.bx(S_, x - h - e + j[0], x + h + e + j[0], a, b, -W - d + j[1], W + d + j[1], c * r.uniform(0.94, 1.04), "xXzZY" if b > y1 - 0.01 else "xXzZ")
        if abs(x + 157.7) < 1 or abs(x - 102.4) < 1 or abs(x - 112.2) < 1:
            continue
        if k == "ne":
            K.nose(S_, x, -W - 0.2, -1, 2.55, 2.4, y0, y1 + 0.35, c, r, grass=GRASS)
        elif k == "1611":
            K.nose(S_, x, -W - 0.2, -1, 2.3, 3.0, y0, y1 + 1.4, c, r, "pointed", cap=1.6)
            A.bx(S_, x - 1.8, x + 1.8, y0, y1 + 1.2, W + 0.2, W + 1.1, c, "xXZ")
            A.add(S_, [(x - 1.8, y1 + 1.2, W + 1.1), (x + 1.8, y1 + 1.2, W + 1.1), (x + 1.8, y1 + 2.4, W), (x - 1.8, y1 + 2.4, W)], c, (0, 1, 1))
            for s in (-1, 1):
                A.add(S_, [(x + s * 1.8, y1 + 1.2, W + 1.1), (x + s * 1.8, y1 + 1.2, W), (x + s * 1.8, y1 + 2.4, W)], c, (s, 0, 0))
        elif k == "mid":
            K.nose(S_, x, -W - 0.2, -1, 1.9, 1.1, y0, y1 + 0.3, c, r, grass=GRASS if r.random() < 0.5 else None)
        else:
            K.nose(S_, x, -W - 0.1, -1, 0.9, 1.0, y0, min(y1 + 0.2, gy(x, -4) + 1.9), c, r, seg=6)
    # the solid ends
    for a, b, c in ((END0, X[0], GRAN), (X[-1], END1, GRAN)):
        g = min(gy(a, 0), gy(b, 0), gy(a, 5), gy(b, 5), gy(a, -5), gy(b, -5)) - 1.2
        for s in (1, -1):
            K.face(S_, [(a, g), (b, g), (b, top(b)), (a, top(a))], c, W, s)
        if a > 0:
            A.add(S_, [(b, g, W), (b, g, -W), (b, top(b), -W), (b, top(b), W)], c, (1, 0, 0))
    for x, h, y1 in ((X[0], 2.75, bays[0].ys), (X[-1], 1.6, bays[-1].ys)):             # the feet of the first and last arch
        g = low(x)
        s = 1 if x < 0 else -1
        A.bx(S_, *sorted((x, x + s * h)), g, y1, -W, W, GRAN, "XzZ" if s > 0 else "xzZ")


def top_side():
    r = np.random.default_rng(12)
    gaps = {-1: [(-261.4, -253.7), (-160.9, -154.5), (100.4, 104.4), (109.6, 115.0), (317.0, 322.8)], 1: [(-160.9, -154.5), (100.4, 104.4), (317.0, 322.8)]}
    K.road(P_, END0, END1, 12, -2.0, 2.0, PAVE, deck)
    for s in (-1, 1):
        K.road("losas", END0, END1, 12, *sorted((s * 2.0, s * 2.8)), PAVE * 1.08, deck, 0.14)
        K.along("losas", END0, END1, 12, [(2.0, 0.0), (2.0, 0.14)], PAVE * 1.02, deck, -s)
        e = [END0] + [v for g in gaps[s] for v in g] + [END1]
        for a, b in zip(e[::2], e[1::2]):
            K.along(S_, a, b, 8, [(W + 0.05, -0.12), (W + 0.05, 0.72)], COPE * 1.06, deck, s, r, 0.04)
            K.along(S_, a, b, 12, [(2.78, 0.1), (2.78, 0.72)], COPE * 1.04, deck, -s)
            K.along("stone", a, b, 2.2, [(2.74, 0.72), (2.8, 0.98), (3.1, 1.08), (3.4, 0.98), (W + 0.12, 0.72)], COPE, deck, s, r, 0.07)
            for x, n in ((a, -1), (b, 1)):
                A.add(S_, [(x, deck(x), s * 2.78), (x, deck(x), s * 3.45), (x, deck(x) + 0.98, s * 3.4), (x, deck(x) + 0.98, s * 2.8)], COPE, (n, 0, 0))
    for i, x in enumerate(np.arange(-372, 372, 26.0)):
        s = 1 if i % 2 else -1
        if any(a - 1 < x < b + 1 for a, b in gaps[s]):
            x += 5
        K.lamp(x, deck(x) + 0.14, s * 2.35, 4.3, arr((0.42, 0.13, 0.12)) if i % 3 else arr((0.16, 0.16, 0.18)), ang=0 if s < 0 else math.pi)


def balconies():
    r = np.random.default_rng(3)
    x, R = -157.7, 3.2
    y = deck(x)
    for s in (1, -1):
        K.nose(S_, x, s * (W - 0.2), s, R, R + 0.2, low(x), y - 0.1, GRAN_M, r, course=1.0, seg=12)
        q = [(math.cos(a), math.sin(a)) for a in np.linspace(0, math.pi, 13)]
        z0 = W - 0.2
        A.add(P_, [(x + R * a, y + 0.02, s * (z0 + (R + 0.2) * b)) for a, b in q], PAVE * 1.05, (0, 1, 0))
        A.add(P_, [(x - R, y + 0.01, s * 2.0), (x + R, y + 0.01, s * 2.0), (x + R, y + 0.01, s * z0), (x - R, y + 0.01, s * z0)], PAVE * 1.05, (0, 1, 0))
        for (a0, b0), (a1, b1) in zip(q, q[1:]):
            m = ((a0 + a1) / 2, 0, s * (b0 + b1) / 2)
            o = [(x + k * a, s * (z0 + (k + 0.2) * b)) for k in (R + 0.06, R - 0.55) for a, b in ((a0, b0), (a1, b1))]
            A.add(S_, [(o[0][0], y - 0.12, o[0][1]), (o[1][0], y - 0.12, o[1][1]), (o[1][0], y + 1, o[1][1]), (o[0][0], y + 1, o[0][1])], COPE * 1.05, m)
            A.add(S_, [(o[2][0], y, o[2][1]), (o[3][0], y, o[3][1]), (o[3][0], y + 1, o[3][1]), (o[2][0], y + 1, o[2][1])], COPE * 1.05, (-m[0], 0, -m[2]))
            A.add("stone", [(o[0][0], y + 1, o[0][1]), (o[1][0], y + 1, o[1][1]), (o[3][0], y + 1, o[3][1]), (o[2][0], y + 1, o[2][1])], COPE, (0, 1, 0))
    for a, b, d in ((100.4, 104.4, 1.0), (317.0, 322.8, 1.2)):                         # the two pairs of square balconies
        for s in (1, -1):
            y = min(deck(a), deck(b))
            z = lambda q: s * (W + q)                                                  # noqa: E731
            A.bx(S_, a, b, low((a + b) / 2), y - 0.1, *sorted((z(0), z(d))), GRAN, "xX" + ("Z" if s > 0 else "z"))
            A.add(P_, [(a, y + 0.01, s * 2.0), (b, y + 0.01, s * 2.0), (b, y + 0.01, z(d)), (a, y + 0.01, z(d))], PAVE * 1.05, (0, 1, 0))
            for x0, x1, q0, q1 in ((a - 0.02, b + 0.02, d - 0.5, d + 0.05), (a - 0.02, a + 0.5, -0.6, d - 0.5), (b - 0.5, b + 0.02, -0.6, d - 0.5)):
                A.bx(S_, x0, x1, y - 0.1, y + 1.0, *sorted((z(q0), z(q1))), COPE * 1.03, "xXzZY")


def ramps():
    r = np.random.default_rng(8)
    base = lambda x, z: gy(x, z) - 1.0                                                 # noqa: E731
    y = deck(-258)
    g = gy(-258, -52) + 0.1
    Z = [(-W - 0.1, y), (-9.0, y - 0.35), (-24.0, g + (y - g) * 0.62), (-38, g + (y - g) * 0.28), (-52, g)]
    XL, XR = [-261.4, -260.4, -260.2, -260.1, -260.1], [-253.7, -256.9, -256.6, -256.4, -256.3]
    K.ramp(S_, [(x, h, z) for x, (z, h) in zip(XL, Z)], [(x, h, z) for x, (z, h) in zip(XR, Z)], GRAN_M, base, PAVE * 1.08, r=r)
    y, g = deck(112), gy(112, -36) + 0.1
    Z = [(-W - 0.1, y), (-14, g + (y - g) * 0.66), (-25, g + (y - g) * 0.3), (-36, g)]
    K.ramp(S_, [(x, h, z) for x, (z, h) in zip((109.6, 109.7, 109.2, 109.0), Z)], [(x, h, z) for x, (z, h) in zip((115.0, 115.1, 115.6, 116.4), Z)], GRAN, base, PAVE * 1.05, par=0.55, r=r)
    # the floor of both landings, up to the paving of the bridge
    for a, b in ((-261.4, -253.7), (109.6, 115.0)):
        A.add(P_, [(a, deck(a) + 0.01, -2.0), (b, deck(b) + 0.01, -2.0), (b, deck(b) + 0.01, -W - 0.1), (a, deck(a) + 0.01, -W - 0.1)], PAVE * 1.06, (0, 1, 0))
    # the low remains of the Roman dyke beside the first ramp
    for z in np.arange(-68, -10, 2.6):
        for x in (-263.9, -262.3):
            if r.random() < 0.85:
                g = gy(x, z)
                A.bx("mamposter", x - r.uniform(0.5, 0.75), x + r.uniform(0.5, 0.75), g - 0.5, g + r.uniform(0.35, 1.0), z - 1.25, z + 1.2, GRAN * r.uniform(0.88, 1.0), "xXzZY")


def main():
    arches()
    top_side()
    balconies()
    ramps()
    K.bend(zc)
    A.save(QID, vary=0.10, freq=0.12)


if __name__ == "__main__":
    main()
