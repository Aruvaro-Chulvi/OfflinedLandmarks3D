"""
Great Pyramid of Giza (Q37200) — with the rest of the Giza plateau a flight would visit, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monuments: the pyramids of Khufu (architect traditionally Hemiunu, c. 2560 BC), Khafre and Menkaure, their
queens' pyramids, temples and causeway, and the Great Sphinx (4th Dynasty, c. 2600–2500 BC). Public domain.

What is modelled:
- The three great pyramids in courses of worn blocks (archkit/egyptkit): Khufu's with its original entrance and its
  chevrons and the robbers' tunnel; Khafre's with the casing that survives at the top; Menkaure's with its granite
  casing at the foot, unfinished in part, and the gash on its north face. The queens' pyramids and the foundations of
  the mortuary temples.
- The Sphinx (sculpted from its strata: paws, body, nemes, face) in its enclosure, the Sphinx and valley temples, the
  causeway of Khafre, the boat pits.
- The eastern, western and central cemeteries: 572 mastabas from OpenStreetMap, the walls, roads and car parks of the
  site, coaches, camels and visitors on the real relief of the plateau.
- Not modelled: the interiors, the rock-cut tombs seen only as doors in the cliffs, the village of Nazlet el-Samman.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap ways 4420397 (Khufu), 4420396 (Khafre), 4420398 (Menkaure), 198032492 / 219797724 /
  219797726 (G1-a/b/c), 25416060 / 25416067 / 25416093 (G3-a/b/c), 540058405 (+ parts 540058406/7, 24585237,
  Great Sphinx), 1238523832 (Valley Temple of Khafre), 1238523833 (Sphinx Temple), 97577625 and 251168393
  (mortuary temples of Khafre and Menkaure). The pyramids are placed on the centres of their OSM outlines and
  drawn as true squares of their published sizes, aligned to the cardinal points (Khufu's sides are off by
  only ~3′ of arc).
- Khufu: base 230.33 m, slope 51°50′40″ (tan 1.2727), height today 138.5 m (146.6 m originally), ~200 courses,
  original entrance 17 m up and 7.3 m east of the centre line (en.wikipedia).
- Khafre: base 215.25 m, slope 53°10′, height today 136.4 m (143.5 m), casing on the top third, bedrock 10 m
  higher than Khufu's; causeway 494.6 m (en.wikipedia).
- Menkaure: base 102.2 × 104.6 m, slope 51°20′, height today 61 m (65.5 m), 16 courses of granite casing of
  which seven remain (en.wikipedia); size of the gash estimated from photographs (±30 %).
- Queens: G1-a 49.5 m base, 30.25 m originally, two thirds of it lost (en.wikipedia); G1-b 49 m and G1-c
  46.25 m bases, heights today estimated (±30 %); G3-a 44 m base (84 cubits), 25.4 m today; G3-b/G3-c from the
  OSM outlines (~31 m), four stages, heights estimated (±30 %).
- Sphinx: 73 m long, 20 m high, 19 m wide at the haunches, facing east, ~3 m between the paws (en.wikipedia);
  the shape of the head and the enclosure (rock walls 7–10 m high) estimated from photographs and plans (±15 %).
  The Valley Temple walls ~12 m high, the Sphinx Temple lower (estimated, ±20 %).
- Ground: SRTM 30 m and ASTER 30 m (via OpenTopoData), read away from the monuments because both are surface
  models. y = 0 is Khufu's base (≈ 60 m above sea level); Khafre's base +10, Menkaure's +11, G3 queens +7,
  G1 queens −1, the causeway falls from +9.5 to −38.5, the Sphinx enclosure floor and the temples −40
  (≈ 20 m a.s.l.). Every base goes down 6–8 m below its own level so no gap shows on the uneven rock.

Axes (docs/MODEL_SPEC.md): +Y up, the north face of Khufu (with the entrance) faces +Z (heading 0), +X points
west (to Khafre and Menkaure, which lie to the south-west), the Sphinx is ~330 m east and ~430 m south (x −326,
z −431). Origin on the ground at the centre of Khufu's base.

    python model_sources/Q37200_great_pyramid_of_giza.py   -> models/Q37200/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import egyptkit as E  # noqa: E402
import ottokit as O  # noqa: E402
import townkit as K  # noqa: E402
from archkit import at, bx  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, fbm, noise3  # noqa: E402

QID = "Q37200"
PLAN = json.loads((Path(__file__).resolve().parent / "Q37200_plan.json").read_text(encoding="utf-8"))   # OpenStreetMap, model axes
LIME, LIME_L, LIME_D, SAND, ROCK = E.LIME, E.LIME_L, E.LIME_D, E.SAND, E.ROCK
GOLD_L = (0.82, 0.68, 0.46)
PAVE = (0.80, 0.73, 0.60)
BASALT = (0.24, 0.24, 0.26)
GRANITE = (0.60, 0.40, 0.34)
ALABASTER = (0.90, 0.87, 0.80)
ROAD = (0.44, 0.42, 0.40)
DARK = (0.07, 0.06, 0.05)
WOOD = (0.42, 0.31, 0.21)

KHUFU = dict(c=(0.0, 0.0), y0=0.0, half=230.33 / 2, tan=1.2727, h=138.5)
KHAFRE = dict(c=(335.45, -352.4), y0=10.0, half=215.25 / 2, tan=1.3365, h=136.4)
MENKAURE = dict(c=(574.35, -738.2), y0=12.0, half=(102.2 / 2, 104.6 / 2), tan=1.2495, h=61.0)
FLOOR = -40.0                          # the floor of the Sphinx enclosure and of the temples below it

TERRAIN = terrain_height(QID)


def box_dist(x, z, c, hx, hz):
    return np.hypot(np.maximum(np.abs(x - c[0]) - hx, 0), np.maximum(np.abs(z - c[1]) - hz, 0))


def relief(x, z):
    """The plateau: the measured relief, brought to the level of each base round the monuments that stand on a made platform."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    h = TERRAIN(x, z)
    for c, hx, hz, y, r0, r in ((KHUFU["c"], 115, 115, -0.25, 14, 45), (MENKAURE["c"], 51, 52, 11.7, 6, 40), ((-193.0, -88.0), 24, 78, -1.3, 4, 24),
                                ((-395.0, -463.0), 24, 55, FLOOR - 0.4, 2, 28)):
        t = np.clip(1 - (box_dist(x, z, c, hx, hz) - r0) / (r - r0), 0, 1)
        t = t * t * (3 - 2 * t)
        h = h * (1 - t) + y * t
    return h


GROUND = E.Desert(relief, (-480.0, 885.0, -915.0, 450.0), 15.0)
Y = GROUND.y


def ring_box(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


PIT = [(-278.0, -405.0), (-300.0, -403.5), (-340.0, -405.5), (-366.0, -407.0), (-417.0, -408.0), (-418.0, -517.0), (-370.0, -517.0),
       (-369.0, -463.0), (-330.0, -459.0), (-280.0, -458.0), (-276.5, -432.0)]      # the Sphinx and its temples
TERRACE = ring_box(KHAFRE["c"][0] - 121, KHAFRE["c"][0] + 121, KHAFRE["c"][1] - 120, KHAFRE["c"][1] + 121)
BOATS = [ring_box(-144, -136, 38, 91), ring_box(-146, -138, -87, -33), ring_box(-159.5, -155, -9, 14)]


def ground():
    GROUND.sheet("suelo", PLAN["site"], SAND, [PIT, TERRACE] + BOATS, seed=3, var=0.10, freq=0.012)
    GROUND.cut("roca", PIT, FLOOR, ROCK, floor=(0.78, 0.68, 0.51))
    GROUND.cut("sillares", TERRACE, KHAFRE["y0"], ROCK, step=5.0, floor=(0.80, 0.70, 0.53))
    for i, b in enumerate(BOATS):
        GROUND.cut("roca", b, min(Y(*p) for p in b) - 6.5, LIME_D, floor=(0.62, 0.52, 0.38), strata=False)
    for l in PLAN["roads"]:
        GROUND.path("suelo", thin(l, 8.0), 7.0, 0.13, ROAD, var=0.04)
    # Khufu: what is left of the limestone pavement; the black basalt of the temple court on the east side
    for a, b, c, d in ((-127, 127, 115.6, 126), (-127, 127, -126, -115.6), (115.6, 127, -115.6, 115.6), (-127, -115.6, -115.6, 115.6)):
        R = np.random.default_rng(int(a + c + 300))
        long_x = b - a > d - c
        L = (b - a) if long_x else (d - c)
        n = int(L / 11)
        for i in range(n):
            if R.random() < 0.3:
                continue
            s0, s1 = L * i / n + R.uniform(0, 2), L * (i + 1) / n - R.uniform(0, 1.5)
            w = R.uniform(0.45, 1.0)
            q = (a + s0, a + s1, c if d > 0 else d - (d - c) * w, c + (d - c) * w if d > 0 else d) if long_x else ((a if b > 0 else b - (b - a) * w), (a + (b - a) * w if b > 0 else b), c + s0, c + s1)
            bx("losas", q[0], q[1], -0.6, R.uniform(0.02, 0.28), q[2], q[3], np.array(PAVE) * R.uniform(0.9, 1.06))
    bx("losas", -168, -131, -1.5, 0.16, -26, 27, BASALT)
    E.ruin("sillares", [(-131, 27), (-168, 27), (-168, -26), (-131, -26)], 1.6, 0.0, 0.2, 1.0, (0.36, 0.35, 0.35), 5, gap=0.35)


def thin(l, d):
    o = [tuple(l[0])]
    for p in l[1:-1]:
        if math.dist(p, o[-1]) > d:
            o.append(tuple(p))
    return o + [tuple(l[-1])]


# ── The pyramids ──────────────────────────────────────────────────────────────
def weather(seed, c, d):
    """Large patches where the stone is darker."""
    def t(f, u, y):
        k = float(noise3(np.array([[f * 40 + u * 9.0, y * 0.07, seed]]), 0.5, seed)[0])
        return np.array(c) * (1 - d * np.clip((k - 0.45) * 3, -0.35, 1))
    return t


def khufu():
    half = E.slopes(KHUFU["half"], KHUFU["half"], KHUFU["tan"])

    def push(f, u, y):
        w = half(y)[0]
        x = u * w
        p = 0.0
        if f == 0 and abs(x + 7.3) < 8.5 and 11.5 < y < 27:      # the rough recess of the entrance
            p = 4.6 * min(1.0, (8.5 - abs(x + 7.3)) / 2.5)
        k = abs(abs(u) - 0.62) < 0.3
        return p + 0.5 * (1 - abs(u))                               # the faces are very slightly hollow
    E.stepped("sillares", 0, 0, 0.0, half, E.courses(KHUFU["h"], 1.75, 1.2, 0.2, 1), LIME, seg=11.6, rough=0.65, corner=1.9, seed=1,
              push=push, tint=weather(1, LIME, 0.2), found=7.0)
    R = np.random.default_rng(5)
    E.rocks("sillares", 26, lambda R: (R.normal(0, 2.6), 138.4, R.normal(0, 2.6)), 1.5, LIME, 5)
    A.limb("hierro", (0, 138, 0), (0, 147.2, 0), 0.07, 0.05, (0.3, 0.3, 0.3), 4)
    for a in (0, 120, 240):
        A.limb("hierro", (2.2 * math.cos(math.radians(a)), 138.3, 2.2 * math.sin(math.radians(a))), (0, 143.5, 0), 0.05, 0.05, (0.3, 0.3, 0.3), 4)
    # the original entrance: two pairs of huge slabs leaning on each other over the lintel
    with at(0, -7.3, 96.6):
        bx("sillares", -6.0, 6.0, 11.0, 15.4, -3, 3.6, LIME_L)
        bx("sillares", -6.2, -1.3, 15.4, 19.0, -3, 1.6, LIME)
        bx("sillares", 1.3, 6.2, 15.4, 19.0, -3, 1.6, LIME)
        bx("sillares", -2.4, 2.4, 17.6, 19.4, -3, 1.9, LIME_L)
        bx("stone", -1.3, 1.3, 15.4, 17.6, -3, 0.3, DARK, "Z")
        for w, dy, e in ((1.5, 0.0, 0.0), (0.4, 2.6, 0.6)):
            for s in (-1, 1):
                P = [(s * 5.6, 19.2 + dy), (s * 5.6, 21.4 + dy), (0, 25.2 + dy), (0, 22.6 + dy)]
                A.slab("sillares", P, -3, w, np.array(LIME_L) * (1 - 0.06 * (s > 0)))
    # the tunnel of al-Ma'mun, where visitors go in, and the steps up to it
    with at(0, 0, 109.4):
        bx("stone", -1.3, 1.3, 6.6, 9.3, -3, 1.0, DARK, "Z")
        for s in (-1, 1):
            bx("sillares", s * 2.0 - 0.7, s * 2.0 + 0.7, 5.5, 9.8, -3, 1.5, LIME_D)
        bx("sillares", -2.7, 2.7, 9.3, 10.4, -3, 1.6, LIME)
        bx("sillares", -4, 4, 4.6, 6.6, -3, 3.4, LIME)
        for i in range(12):
            bx("sillares", -6.5 - i * 0.9, -5.6 - i * 0.9, -0.5, 6.5 - i * 0.55, 3.0, 5.4, np.array(LIME) * (0.96 + 0.06 * (i % 2)), "xXZY")
        bx("sillares", -5.6, -2, 4.0, 6.6, 1.0, 5.4, LIME)
    E.rocks("sillares", 90, lambda R: (lambda s, e, f: ((s, -0.1, f * e) if R.random() < 0.5 else (f * e, -0.1, s)))(R.uniform(-112, 112), R.uniform(117, 122), R.choice([-1, 1])), 1.6, LIME, 8)


def khafre():
    cx, cz = KHAFRE["c"]
    y0, H = KHAFRE["y0"], KHAFRE["half"]
    full = E.slopes(H, H, KHAFRE["tan"])
    inner = lambda y: tuple(v - 1.7 for v in full(y))
    E.stepped("sillares", cx, cz, y0, inner, E.courses(95.0, 1.8, 1.35, 0.22, 2), LIME, seg=11.6, rough=0.6, corner=1.7, seed=2, tint=weather(2, LIME, 0.2),
              found=6.0, top=False)
    R = np.random.default_rng(4)
    edge = {f: np.interp(np.linspace(-1, 1, 200), np.linspace(-1, 1, 15), R.uniform(90.5, 99.5, 15)) for f in range(4)}
    ys = [88.5 + 1.9 * i for i in range(8)] + [105, 109, 113.5, 118.5, 124, 130, 136.0]
    E.casing("concrete", cx, cz, y0, full, ys, 26, lambda f, u, y: y > edge[f][int((u + 1) * 99.5)], E.CASING, 1.9, 6, bump=0.3, tone=0.13)
    E.stepped("sillares", cx, cz, y0 + 94.0, lambda y: inner(y + 94), [0, 3, 6, 9], LIME_D, seg=9, rough=0.3, corner=0.4, seed=12, found=0, top=False)
    bx("sillares", cx - 1.0, cx + 1.0, y0 + 134.5, y0 + 136.4, cz - 1.0, cz + 1.0, E.CASING)
    E.rocks("sillares", 130, lambda R: (lambda s, e, f: ((cx + s, y0, cz + f * e) if R.random() < 0.5 else (cx + f * e, y0, cz + s)))(R.uniform(-112, 112), R.uniform(109, 116), R.choice([-1, 1])), 1.7, LIME, 9)
    # the two entrances of the north face
    with at(0, cx - 12.4, cz + H - 9):
        bx("stone", -0.9, 0.9, y0 + 10.5, y0 + 12.2, -2, 1.0, DARK, "Z")
        bx("sillares", -2.2, 2.2, y0 + 12.2, y0 + 13.4, -4, 1.3, LIME)
    for l in PLAN["walls"]:
        L = sum(math.dist(a, b) for a, b in zip(l, l[1:]))
        xs, zs = [p[0] for p in l], [p[1] for p in l]
        if L > 60 and min(xs) > 290:                                # the rubble walls of the enclosures of Khafre and Menkaure, the long galleries
            E.ruin("mamposteria", thin(l, 9.0), 2.2, Y, 0.5, 1.5, LIME_D, int(L), seg=14.0, gap=0.12, found=1.5)


def menkaure():
    cx, cz = MENKAURE["c"]
    hx, hz = MENKAURE["half"]
    half = E.slopes(hx, hz, MENKAURE["tan"])
    R = np.random.default_rng(7)
    keep = R.uniform(0, 1, (4, 40))

    def push(f, u, y):
        x = u * half(y)[0]
        if f == 0 and 2 < y < 33 and abs(x - 1.5) < 12 - 0.24 * y:   # the gash of al-Aziz (1196)
            return 5.5 * min(1, (y - 1) / 4) * min(1, (34 - y) / 8) * min(1, (12 - 0.24 * y - abs(x - 1.5)) / 2.5)
        return 0.0
    base = weather(3, LIME, 0.2)

    def tint(f, u, y):
        if y < 11.5 and not (f == 0 and abs(u) < 0.25) and keep[f][int((u + 1) * 19.9)] > 0.12 + y * (0.045 if f in (0, 3) else 0.1):
            return GRANITE
        return base(f, u, y)
    E.stepped("sillares", cx, cz, MENKAURE["y0"], half, E.courses(61.0, 1.3, 1.05, 0.15, 3), LIME, seg=6.4, rough=0.5, corner=1.2, seed=3, push=push,
              tint=tint, found=7.0)
    E.rocks("sillares", 10, lambda R: (cx + R.normal(0, 1.2), MENKAURE["y0"] + 60.9, cz + R.normal(0, 1.2)), 1.0, LIME, 31)
    E.rocks("sillares", 70, lambda R: (cx + R.normal(1.5, 9), MENKAURE["y0"] - 0.1, cz + hz + R.uniform(1, 9)), 2.0, LIME, 32)
    E.rocks("sillares", 60, lambda R: (cx - hx - R.uniform(1, 6), MENKAURE["y0"] - 0.2, cz + R.uniform(-45, 45)), 1.7, GRANITE, 33)


def queens():
    for c, h, top, seed in (((-193.0, -33.4), 49.5 / 2, 11.0, 31), ((-193.2, -91.6), 49.0 / 2, 20.0, 32), ((-192.2, -143.1), 46.25 / 2, 25.0, 33)):
        E.stepped("sillares", *c, -1.0, E.slopes(h, h, 1.27), E.courses(top, 1.3, 1.0, 0.25, seed), LIME, seg=4.6, rough=0.9, corner=1.8, seed=seed,
                  tint=weather(seed, LIME, 0.25), found=5.0)
        r = h - top / 1.27
        E.rocks("sillares", int(18 + r * 3), lambda R: (c[0] + R.uniform(-0.8, 0.8) * r, -1 + top, c[1] + R.uniform(-0.8, 0.8) * r), 1.9, LIME, seed)
        E.rocks("sillares", 45, lambda R: (c[0] + R.choice([-1, 1]) * (h + R.uniform(0, 3)), -1.2, c[1] + R.uniform(-h, h)), 1.5, LIME, seed + 50)
    for c, h, tan, top, sh, seed in (((570.3, -836.5), 22.0, 1.29, 25.4, 1.1, 41), ((618.0, -835.6), 15.5, 1.42, 13.6, 3.4, 42), ((663.3, -837.2), 14.5, 1.42, 10.2, 3.4, 43)):
        y = Y(*c)
        ys = E.courses(top, sh, sh * 0.8, 0.12, seed) if sh < 2 else [sh * i for i in range(int(top / sh) + 1)]
        E.stepped("sillares", *c, y, E.slopes(h, h, tan), ys, LIME, seg=4.4, rough=0.7, corner=1.4, seed=seed, tint=weather(seed, LIME, 0.25), found=5.0)
        r = h - top / tan
        E.rocks("sillares", 16, lambda R: (c[0] + R.uniform(-0.7, 0.7) * r, y + top, c[1] + R.uniform(-0.7, 0.7) * r), 1.3, LIME, seed)
    # the tomb of Khentkaus: a cube of living rock cased in stone, with a smaller storey of masonry on top
    k = [(-142.0, -661.0), (-142.5, -618.0), (-98.5, -615.0), (-97.5, -658.5)]
    y = min(Y(*p) for p in k)
    E.mastaba("roca", k, y, 10.0, LIME_D, 61, batter=0.22, found=4.0, rim=3.0, sunk=0.0)
    E.stepped("sillares", -121.5, -637.0, y + 10.0, E.slopes(14.5, 11.0, 3.0), [0, 1.3, 2.6, 3.9, 5.2, 6.5], LIME, seg=4, rough=0.5, corner=1.0, seed=62, found=0.3)


# ── The cemeteries ────────────────────────────────────────────────────────────
def mastabas():
    R = np.random.default_rng(90)
    for i, P in enumerate(PLAN["mastabas"]):
        a = K.area(P)
        cx, cz = sum(p[0] for p in P) / len(P), sum(p[1] for p in P) / len(P)
        h = R.uniform(0.8, 1.6) if a < 40 else R.uniform(1.6, 3.2) if a < 130 else R.uniform(2.8, 4.8)
        c = (LIME, LIME_L, GOLD_L, LIME_D)[int(R.integers(4))]
        y = (lambda x, z: Y(x, z))
        if a > 3000:                                                # G 2000 and G 7510 (Ankhhaf), the greatest of their fields
            h = 7.0
        g = [Y(*p) for p in P]
        if max(g) - min(g) > 6:
            y = Y(cx, cz)
        E.mastaba("sillares" if i % 3 else "mamposteria", P, y, h, c, 1000 + i, batter=0.13, found=2.0 if max(g) - min(g) < 6 else 5.0, rim=1.5)


# ── Temples, causeway ─────────────────────────────────────────────────────────
VALLEY = [(-415.9, -469.0), (-415.6, -478.9), (-415.0, -506.2), (-414.8, -514.6), (-371.9, -513.6), (-372.7, -478.2), (-373.0, -467.9)]
SPHINX_T = [(-414.6, -412.2), (-414.6, -433.2), (-414.7, -464.3), (-370.3, -461.5), (-371.2, -416.8), (-375.9, -416.4), (-380.1, -412.6)]
MORTUARY = [(215.8, -330.3), (107.3, -329.6), (107.0, -374.6), (215.5, -375.3)]
MORT_M = [(510.1, -712.4), (456.4, -712.2), (456.3, -732.2), (424.6, -732.1), (424.6, -744.3), (455.5, -744.4), (455.7, -759.1), (457.9, -762.0),
          (510.0, -762.3), (510.1, -744.5), (523.0, -744.6), (523.0, -721.4), (510.1, -721.4)]


def megalith(P, th, y, lo, hi, c, seed, seg=3.2, doors=()):
    """A wall of huge blocks just inside a plan: two or three courses, the upper ones broken. doors: (x, z, r) left open."""
    R = np.random.default_rng(seed)
    for a, b, L in A.sides(P):
        with A.side(a, b):
            n = max(1, int(L / seg))
            H = [R.uniform(lo, hi)]
            for i in range(n):
                u0, u1 = -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n
                m = A.put([((u0 + u1) / 2, 0, -th / 2)])[0]
                H.append(np.clip(H[-1] + R.uniform(-1.3, 1.3), lo, hi))
                if any(math.hypot(m[0] - x, m[2] - z) < r for x, z, r in doors):
                    continue
                yy, k = y - 1.5, 0
                while yy < y + H[-1] - 0.4:
                    t = min(y + H[-1], yy + R.uniform(2.1, 2.9))
                    e = R.uniform(0, 0.35)
                    bx("sillares", u0 - 0.02, u1 + 0.02, yy, t, -th + R.uniform(0, 0.3), -e, np.array(c) * R.uniform(0.86, 1.06) * (1 - 0.06 * (k % 2)))
                    yy, k = t, k + 1


def temples():
    # valley temple of Khafre: granite pillars and architraves of the T-shaped hall, alabaster floor
    megalith(VALLEY, 8.0, FLOOR, 9.5, 12.6, (0.74, 0.60, 0.40), 51, doors=((-415, -481, 3), (-415, -502, 3)))
    A.deck("losas", E.inset(K.ccw(VALLEY), 1.0), FLOOR + 0.12, ALABASTER)
    x0, zc = -402.0, -491.0
    pil = [(x0, zc + 12.5 * s, 0) for s in (-1, -0.6, -0.2, 0.2, 0.6, 1)] + [(x0 + 5.0 + 3.6 * i, zc + 3.0 * s, 1) for i in range(5) for s in (-1, 1)]
    for x, z, _ in pil:
        bx("stone", x - 0.55, x + 0.55, FLOOR, FLOOR + 4.3, z - 0.55, z + 0.55, GRANITE)
    bx("stone", x0 - 0.6, x0 + 0.6, FLOOR + 4.3, FLOOR + 5.3, zc - 14.5, zc + 14.5, GRANITE, "xXzZYy")
    for s in (-1, 1):
        bx("stone", x0 + 0.6, x0 + 20.5, FLOOR + 4.3, FLOOR + 5.3, zc + 3 * s - 0.6, zc + 3 * s + 0.6, np.array(GRANITE) * 0.94, "xXzZYy")
    for a, b, c, d in ((x0 - 5.2, x0 - 4.0, zc - 15.5, zc + 15.5), (x0 - 4.0, x0 + 3.0, zc + 15.5, zc + 16.7), (x0 - 4.0, x0 + 3.0, zc - 16.7, zc - 15.5),
                       (x0 + 3.0, x0 + 22, zc + 5.6, zc + 6.8), (x0 + 3.0, x0 + 22, zc - 6.8, zc - 5.6)):
        bx("sillares", a, b, FLOOR, FLOOR + 7.0, c, d, np.array(GRANITE) * 1.04)
    # Sphinx temple: the core walls and the stumps of the court's piers
    megalith(SPHINX_T, 5.5, FLOOR, 4.5, 8.0, (0.76, 0.62, 0.42), 52, doors=((-414.6, -420, 2.6), (-414.6, -455, 2.6)))
    A.deck("losas", E.inset(K.ccw(SPHINX_T), 1.0), FLOOR + 0.12, PAVE)
    R = np.random.default_rng(53)
    for i in range(7):
        for z in (-451.0, -426.5):
            bx("sillares", -404.5 + i * 4.0, -402.5 + i * 4.0, FLOOR, FLOOR + R.uniform(1.0, 5.0), z - 1.2, z + 1.2, LIME)
    for i in range(5):
        for x in (-408.0, -377.0):
            bx("sillares", x - 1, x + 1, FLOOR, FLOOR + R.uniform(1.0, 5.0), -448 + i * 4.2, -446 + i * 4.2, LIME)
    # mortuary temple of Khafre
    y = KHAFRE["y0"]
    lvl = max(Y(*p) for p in MORTUARY)
    bx("sillares", 107.0, 215.4, -4.0, lvl + 0.25, -375.0, -329.9, LIME_D)
    megalith(MORTUARY, 5.0, lvl, 2.0, 7.0, LIME, 61, seg=4.0, doors=((107, -352, 4),))
    for x in (132.0, 152.0, 176.0, 190.0):
        E.ruin("sillares", [(x, -370), (x, -355)], 3.0, lvl, 1.0, 4.5, LIME, int(x), seg=4)
        E.ruin("sillares", [(x, -349), (x, -335)], 3.0, lvl, 1.0, 4.0, LIME_L, int(x) + 1, seg=4)
    for i in range(6):
        for z in (-365.0, -339.5):
            bx("stone", 156.0 + i * 3.2, 157.4 + i * 3.2, lvl, lvl + R.uniform(0.6, 2.6), z - 0.7, z + 0.7, GRANITE)
    # mortuary temple of Menkaure
    ym = [Y(*p) for p in MORT_M]
    top = sum(ym) / len(ym) + 0.5
    for a, b, c, d in ((456, 510, -762, -712.3), (424.6, 456, -744.3, -732.1), (510, 523, -744.5, -721.4)):
        bx("sillares", a, b, min(ym) - 2, top, c, d, (0.74, 0.62, 0.44))
    megalith(MORT_M, 3.4, top, 1.2, 4.4, (0.72, 0.58, 0.40), 63, seg=4.0, doors=((424.6, -738, 3),))
    for x in (470.0, 496.0):
        E.ruin("sillares", [(x, -758), (x, -742)], 2.2, top, 0.8, 2.6, LIME_D, int(x), seg=4)
        E.ruin("sillares", [(x, -732), (x, -717)], 2.2, top, 0.8, 2.6, LIME_D, int(x) + 1, seg=4)
    causeway()


def causeway():
    """Khafre's causeway on the rock: a paved way between broken side walls, down to the valley temple."""
    pts = [(107.0, -351.0), (60.0, -363.5), (-50.0, -392.5), (-150.0, -419.0), (-250.0, -445.5), (-330.0, -464.5), (-372.0, -471.0)]
    S = []
    for a, b in zip(pts, pts[1:]):
        n = int(math.dist(a, b) / 9)
        S += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n)]
    S.append(pts[-1])
    y = np.array([Y(*p) if p[0] > -275 else Y(-277, -460) + (FLOOR + 4 - Y(-277, -460)) * (-275 - p[0]) / 97 for p in S])
    for _ in range(3):
        y[1:-1] = (y[:-2] + y[1:-1] * 2 + y[2:]) / 4
    y += 0.7
    R = np.random.default_rng(71)
    for i in range(len(S) - 1):
        a, b = S[i], S[i + 1]
        L = math.dist(a, b)
        q = (-(b[1] - a[1]) / L, (b[0] - a[0]) / L)
        P = lambda p, s, h, w: (p[0] + q[0] * s * w, h, p[1] + q[1] * s * w)
        k = R.uniform(0.94, 1.05)
        A.add("losas", [P(a, -1, y[i], 2.7), P(b, -1, y[i + 1], 2.7), P(b, 1, y[i + 1], 2.7), P(a, 1, y[i], 2.7)], np.array(PAVE) * k, (0, 1, 0))
        for s in (-1, 1):
            A.add("sillares", [P(a, s, y[i], 2.7), P(b, s, y[i + 1], 2.7), P(b, s, y[i + 1] - 7, 4.4), P(a, s, y[i] - 7, 4.4)], np.array(LIME_D) * k, (q[0] * s, 0.2, q[1] * s))
            if R.random() < 0.7:
                h = R.uniform(0.5, 1.7)
                e, f = P(a, s, 0, 2.2), P(b, s, 0, 2.2)
                E.ruin("sillares", [(e[0], e[2]), (f[0], f[2])], 1.0, (y[i] + y[i + 1]) / 2, h * 0.6, h, LIME, i * 2 + (s > 0), seg=5, found=0.9)


# ── The Great Sphinx ──────────────────────────────────────────────────────────
SX, SZ = -326.4, -430.9            # the middle of its outline; f runs forwards (east, −x), v to its left (north, +z)


_R = np.random.default_rng(21)
_BED = np.cumsum(_R.uniform(0.35, 0.95, 60)) - 1.5                       # the beds of the rock, and how soft each one is
_SOFT = np.where(np.arange(60) % 2 == 0, _R.uniform(0.0, 0.35, 60), _R.uniform(0.45, 1.0, 60))


def strata(y, x, z):
    """Hard and soft beds of the rock: how deep each level has been eaten away (0–1)."""
    t = y + 0.22 * np.sin(x * 0.19) + 0.15 * np.sin(z * 0.45 + 1)
    yy = np.stack([_BED - 0.1, _BED + 0.1], 1).ravel()
    return np.interp(t, yy, np.stack([np.r_[0, _SOFT[:-1]], _SOFT], 1).ravel())


def sphinx_body(x, y, z):
    f, v = -x, z
    d = E.rbox(f, y, v, (-9.0, 4.5, 0.0), (25.0, 7.0, 5.6), 3.0)
    d = E.smin(d, E.ellip(f, y, v, (8.5, 6.2, 0.0), (8.0, 6.9, 6.1)), 2.0)
    for s in (-1, 1):
        d = E.smin(d, E.ellip(f, y, v, (-22.0, 4.0, s * 5.6), (10.0, 6.6, 4.0)), 1.6)          # haunches
        d = E.smin(d, E.ellip(f, y, v, (5.0, 4.5, s * 5.2), (6.2, 6.0, 2.8)), 1.5)            # shoulders
        d = E.smin(d, E.rbox(f, y, v, (-15.0, 0.9, s * 8.6), (8.5, 1.9, 1.7), 1.2), 0.5)       # hind paws
    t = E.capsule(f, y, v, (-32.0, 1.6, -4.0), (-27.0, 2.0, -9.2), 1.0)
    t = np.minimum(t, E.capsule(f, y, v, (-27.0, 2.0, -9.2), (-15.0, 3.2, -9.4), 0.9))
    d = E.smin(d, t, 0.5)
    e = np.clip((y - 2.6) / 1.5, 0, 1)
    d = d + 0.75 * strata(y, x, z) * e + 0.35 * (fbm(np.stack([x.ravel(), y.ravel(), z.ravel()], 1), 0.22, 5, 3).reshape(x.shape) - 0.5)
    return d


def sphinx_paws(x, y, z):
    f, v = -x, z
    d = None
    for s in (-1, 1):
        p = E.rbox(f, y, v, (21.5, 1.2, s * 5.6), (14.4, 2.3, 2.45), 1.3)
        p = E.smin(p, E.rbox(f, y, v, (33.9, 0.7, s * 5.6), (3.0, 1.7, 2.75), 1.0), 0.7)
        for g in (-1.35, 0.0, 1.35):                                                         # the toes
            p = np.maximum(p, 0.34 - np.hypot(v - s * 5.6 - g, np.maximum(0, 33.2 - f) * 0.5 + np.maximum(0, y - 2.5) * 0.25))
        d = p if d is None else np.minimum(d, p)
    return d


def sphinx_head(x, y, z):
    """The head with the nemes: a dome whose sides fall straight to the jaw, flat in front, and the face standing out of it."""
    f, v = -x, z
    av = np.abs(v)
    face = E.ellip(f, y, v, (13.4, 16.6, 0.0), (3.55, 3.7, 2.75))
    face = E.smin(face, E.rbox(f, y, v, (14.2, 15.5, 0.0), (2.5, 2.3, 2.05), 1.1), 0.6)
    face = np.maximum(face, 0.95 - np.hypot((f - 17.35) * 0.9, np.hypot((av - 1.15) * 0.75, (y - 17.3) * 1.35)))          # the eye sockets
    face = np.maximum(face, 0.5 - np.hypot((f - 16.9) * 0.9, np.hypot((av - 1.3) * 0.6, (y - 15.9) * 0.9)))               # beside the nose
    brow = E.capsule(f, y, av, (16.75, 18.15, 0.45), (15.7, 18.0, 2.15), 0.34)
    eye = E.ellip(f, y, av, (16.1, 17.25, 1.15), (0.5, 0.34, 0.72))
    nose = E.rbox(f, y, v, (16.5, 16.35, 0.0), (0.6, 0.95, 0.62), 0.3)                            # broken off: a stump
    lip = np.minimum(E.ellip(f, y, v, (16.45, 15.05, 0.0), (0.55, 0.24, 1.2)), E.ellip(f, y, v, (16.4, 14.5, 0.0), (0.5, 0.25, 1.0)))
    chin = E.ellip(f, y, v, (15.9, 13.6, 0.0), (0.95, 0.65, 1.3))
    for p, k in ((brow, 0.15), (eye, 0.05), (nose, 0.2), (lip, 0.05), (chin, 0.4)):
        face = E.smin(face, p, k)
    w = np.interp(y, [12.4, 13.6, 15.0, 16.5, 18.0, 19.2, 19.9, 20.3, 20.5], [4.5, 5.05, 4.75, 4.3, 3.75, 3.05, 2.2, 1.3, 0.4])
    fr = np.interp(y, [12.4, 14.0, 16.5, 17.8, 18.6, 19.4, 20.0, 20.5], [13.1, 13.4, 13.7, 14.3, 15.7, 15.6, 14.6, 12.4])
    bk = np.interp(y, [12.4, 13.8, 16.0, 18.0, 19.3, 20.1, 20.5], [6.2, 5.9, 6.7, 7.9, 9.2, 10.6, 12.2])
    t = np.clip((fr - f) / np.maximum(fr - bk, 0.1), 0, 1)
    ww = w * np.sqrt(np.clip(1 - np.clip((t - 0.25) / 0.78, 0, 1) ** 2.4, 0.02, 1))
    cloth = np.maximum(np.maximum(f - fr, bk - f), (av - ww) * 0.85)
    cloth = np.maximum(cloth, 13.0 - 0.10 * (f - 6) - y)
    cloth = cloth + 0.07 * (0.5 + 0.5 * np.sin(y * 7.5)) * (y > 13.5)                               # its pleats
    ear = E.ellip(f, y, av, (13.9, 16.9, 2.85), (0.6, 1.05, 0.5))
    band = np.maximum(E.ellip(f, y, v, (13.1, 18.2, 0.0), (3.95, 1.9, 3.15)), 18.35 - y)
    d = np.minimum(E.smin(cloth, band, 0.25), np.minimum(face, ear))
    k = np.clip(y, 9, 14)
    neck = np.hypot((f - 10.9) / (4.7 - 0.16 * (k - 9)), v / (4.3 - 0.2 * (k - 9))) * 3.8 - 3.8
    neck = np.maximum(np.maximum(neck, y - 15.0), 8.0 - y) + 0.5 * strata(y, x, z)
    d = E.smin(d, neck, 0.35)
    return d + 0.16 * (fbm(np.stack([x.ravel(), y.ravel(), z.ravel()], 1), 0.45, 9, 2).reshape(x.shape) - 0.5)


def sphinx():
    for fn, b, h, mat in ((sphinx_body, ((-20, 39), (-1.2, 13.2), (-11.5, 11.5)), 0.78, "plaster"), (sphinx_paws, ((-38.5, -6), (-1.2, 5), (-9.5, 9.5)), 0.62, "stone"),
                          (sphinx_head, ((-18.5, -5.5), (8.6, 21), (-5.9, 5.9)), 0.3, "concrete")):
        V, F = E.sculpt(fn, b, h)
        y = V[:, 1]
        k = strata(y, V[:, 0], V[:, 2])
        ff, av = -V[:, 0], np.abs(V[:, 2])
        if fn is sphinx_body:
            c = np.outer(1.03 - 0.25 * k, (0.81, 0.69, 0.50))
            lo = y < 3.4 + 1.2 * np.sin(V[:, 0] * 0.5)                # the blocks of the restorations
            c[lo] = (0.83, 0.74, 0.58)
        elif fn is sphinx_paws:
            c = np.outer(1.0 - 0.1 * (np.sin(y * 5) > 0.5), (0.84, 0.74, 0.57))
        else:
            c = np.outer(1.0 - 0.1 * k * (y < 13.6) - 0.05 * (np.sin(y * 4.5) > 0.3), (0.77, 0.62, 0.43))
            c[(y > 13.4) & (y < 18.2) & (ff > 13.0) & (ff < 14.9) & (av > 2.1) & (av < 3.2)] *= 0.74      # the shade beside the face
            c[(ff > 15.4) & (av > 0.55) & (av < 1.85) & (np.abs(y - 17.25) < 0.42)] *= 0.62                 # eyes, nostrils, mouth
            c[(ff > 15.6) & (av < 1.1) & (np.abs(y - 14.78) < 0.17)] *= 0.6
            c[(ff > 16.2) & (av < 0.6) & (np.abs(y - 15.5) < 0.2)] *= 0.7
        with at(0, SX, SZ, FLOOR):
            A.mesh(mat, Mesh(V, F, np.clip(c, 0, 1)))
    with at(0, SX, SZ, FLOOR):
        bx("stone", -17.2, -16.5, 0, 3.6, -1.1, 1.1, (0.56, 0.40, 0.34))      # the Dream Stele between the paws
        bx("stone", -20.5, -16, -0.3, 0.3, -2.9, 2.9, PAVE)
        bx("sillares", -8.5, -3.0, 0, 3.4, 9.0, 11.6, (0.84, 0.74, 0.57))     # the masonry boxes against its flanks
        bx("sillares", 7.0, 10.5, 0, 2.6, 9.6, 11.6, (0.82, 0.72, 0.55))
        bx("sillares", -6.0, -1.0, 0, 3.0, -11.4, -9.0, (0.84, 0.74, 0.57))


# ── Visitors ──────────────────────────────────────────────────────────────────
def life():
    R = np.random.default_rng(14)
    spots = [(-15, 122, 16, 20, 5), (-60, 128, 26, 30, 5), (210, -215, 14, 20, 9), (-330, -400, 0, 1, 1), (575, -672, 10, 18, 7), (-420, -440, 12, 2.5, 28), (40, -560, 10, 30, 12)]
    for x, z, n, rx, rz in spots:
        for _ in range(n):
            a, b = x + R.normal(0, rx * 0.5), z + R.normal(0, rz * 0.5)
            y = 0.25 if abs(a) < 127 and 115.6 < abs(b) < 126 else Y(a, b)
            O.visitor(a, y, b, R)
    for x, z, n in ((-90, 142, 4), (235, -208, 5), (20, -570, 6), (300, -600, 4), (555, -660, 3)):
        for i in range(n):
            a, b = x + i * 3.4 + R.uniform(-1, 1), z + R.uniform(-4, 4)
            E.camel(a, b, Y(a, b), R.uniform(0, 360), np.array((0.70, 0.52, 0.33)) * R.uniform(0.85, 1.15), ((0.62, 0.16, 0.14), (0.16, 0.30, 0.55), (0.75, 0.55, 0.15))[i % 3])
    for i, (x, z, a) in enumerate(((158, -236, 20), (150, -232, 20), (142, -229, 20), (134, -227, 20), (-20, 222, 62), (-27, 218, 62))):   # coaches
        with at(a, x, z, Y(x, z)):
            c = ((0.90, 0.90, 0.88), (0.85, 0.30, 0.18), (0.25, 0.42, 0.66))[i % 3]
            bx("hierro", -1.25, 1.25, 0.35, 3.3, -6, 6, c)
            bx("glass", -1.29, 1.29, 1.5, 2.6, -5.6, 5.6, (0.10, 0.12, 0.15), "xX")
            for s in (-4, 3.6):
                bx("hierro", -1.27, 1.27, -0.1, 0.9, s - 0.5, s + 0.5, (0.08, 0.08, 0.08), "xXzZ")


def main():
    ground()
    khufu()
    khafre()
    menkaure()
    queens()
    mastabas()
    temples()
    sphinx()
    life()
    A.save(QID, PLAN["site"], vary=0.12, freq=0.02, join={"mamposteria": "sillares"})


if __name__ == "__main__":
    main()
