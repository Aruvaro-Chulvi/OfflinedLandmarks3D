"""What the dams of model_sources/ share: weathered faces, holm oaks, reliefs without the dam, and saving meshkit parts through archkit
(so that every part keeps the name of its material, which the game paints).

    import damkit as K
    K.put("mamposter", mesh)            a meshkit Mesh, or a list of them
    K.weathered(base, seed, ...)        a paint for the faces: lifts, runs of damp from the top, lime
    K.oak(x, z, y, r, seed)             a holm oak
    K.arcade(...)                       a row of real arches under a crest
    K.sections("Q…", [[foot, crest], …])  writes meta.json "terrain_dam" (then tools/terrain.py Q…)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import archkit as A
from meshkit import fbm, noise3

ROOT = Path(__file__).resolve().parent.parent


def put(mat, m):
    for q in m if isinstance(m, (list, tuple)) else [m]:
        A.mesh(mat, q)


def weathered(base, seed, top=None, course=0.0, dark=0.45, lime=0.35, reach=18.0, wet=None, blotch=0.18):
    """top: the crest (m), from which the dark runs hang; wet: under this height the face is darker."""
    base = np.asarray(base, float)
    stain, chalk = np.array((0.30, 0.285, 0.255)), np.minimum(base * 1.22, 0.93)

    def fn(v):
        q = np.stack([v[:, 0], v[:, 1] * 0.035, v[:, 2]], 1)
        k = 1 + blotch * (fbm(v, 0.05, seed, 3) - 0.5) + 0.10 * (noise3(v, 0.5, seed + 5) - 0.5)
        if course:
            r = np.floor(v[:, 1] / course)
            k = k * (1 + 0.05 * (np.modf(np.abs(np.sin(r * 12.9898 + seed) * 43758.5))[0] - 0.5) * 2)
        c = np.outer(k, base)
        s = np.clip((fbm(q, 0.45, seed + 11, 3) - 0.47) * 4.5, 0, 1)
        if top is not None:
            s = s * np.clip(1.15 - (top - v[:, 1]) / (reach * (0.4 + 1.2 * noise3(q, 0.35, seed + 13))), 0, 1)
        s = (s * dark)[:, None]
        c = c * (1 - s) + stain * s
        w = (np.clip((fbm(q + 31, 0.6, seed + 17, 2) - 0.58) * 5, 0, 1) * lime)[:, None]
        c = c * (1 - w) + chalk * w
        if wet is not None:
            c = c * (1 - 0.35 * np.clip((wet - v[:, 1]) / 2.5, 0, 1))[:, None]
        return np.clip(c, 0, 1)
    return fn


def oak(x, z, y, r, seed, c=(0.25, 0.33, 0.18), n=9):
    A.leafy(x, z, y, r * 1.9, r, np.asarray(c, float), seed, n, 0.25, bark=(0.33, 0.28, 0.23))


def sections(q, S, **k):
    p = ROOT / "models" / q / "meta.json"
    m = json.loads(p.read_text("utf-8"))
    m["terrain_dam"] = [[[round(float(a), 1), round(float(b), 1)] for a, b in s] for s in S]
    m.update(k)
    p.write_bytes((json.dumps(m, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(q, len(S), "sections")


def arcade(s0, s1, n, y0, ys, w, y1, zf, zb, c, seg=8, sill=None, back=None, out=1):
    """A row of n round arches on piers, open at the bottom, in local (s, y, d): the front at d = zf, the wall behind at zb.
    ys: the springing; w: half the opening; sill: height of a wall across the foot of the openings (or None).
    Returns (stone, backs): two lists of meshkit meshes (so that they can be bent onto the axis of the dam)."""
    from meshkit import Mesh
    p = (s1 - s0) / n
    V, F = [], []

    def q(a, b, cc, d):
        o = len(V)
        V.extend([a, b, cc, d])
        F.extend([(o, o + 1, o + 2), (o, o + 2, o + 3)] if out > 0 else [(o, o + 2, o + 1), (o, o + 3, o + 2)])
    yb = y0 if sill is None else sill
    B = []
    for i in range(n):
        a, b = s0 + i * p, s0 + (i + 1) * p
        m = (a + b) / 2
        arc = [(m - w * np.cos(t), ys + w * np.sin(t)) for t in np.linspace(0, np.pi, seg)]
        q((a, y0, zf), (m - w, y0, zf), (m - w, ys, zf), (a, ys, zf))
        q((m + w, y0, zf), (b, y0, zf), (b, ys, zf), (m + w, ys, zf))
        q((a, ys, zf), (m - w, ys, zf), (m - w, y1, zf), (a, y1, zf))
        q((m + w, ys, zf), (b, ys, zf), (b, y1, zf), (m + w, y1, zf))
        for (u, y), (u2, y2) in zip(arc, arc[1:]):
            q((u, y, zf), (u2, y2, zf), (u2, y1, zf), (u, y1, zf))
            q((u, y, zb), (u2, y2, zb), (u2, y2, zf), (u, y, zf))
        q((m - w, yb, zb), (m - w, ys, zb), (m - w, ys, zf), (m - w, yb, zf))
        q((m + w, yb, zf), (m + w, ys, zf), (m + w, ys, zb), (m + w, yb, zb))
        if sill is not None:
            q((m - w, y0, zf), (m + w, y0, zf), (m + w, sill, zf), (m - w, sill, zf))
            q((m - w, sill, zf), (m + w, sill, zf), (m + w, sill, zb), (m - w, sill, zb))
        B += [[(m - w, yb, zb + 0.02 * out), (m + w, yb, zb + 0.02 * out), (m + w, ys + w, zb + 0.02 * out), (m - w, ys + w, zb + 0.02 * out)]]
    st = Mesh(V, F, tuple(np.asarray(c, float)))
    bc = np.asarray(c, float) * 0.62 if back is None else np.asarray(back, float)
    bk = Mesh([v for r in B for v in r], [t for k in range(len(B)) for t in
              (((4 * k, 4 * k + 1, 4 * k + 2), (4 * k, 4 * k + 2, 4 * k + 3)) if out > 0 else ((4 * k, 4 * k + 2, 4 * k + 1), (4 * k, 4 * k + 3, 4 * k + 2)))], tuple(bc))
    return [st], [bk]


def lower(q, xz, level):
    """The IGN relief keeps the towers and the crest of a dam as ground: in terrain.json, the cells whose model point (x, z) makes
    xz(x, z) true come down to level (m above the sea). Safe to repeat. Returns the number of cells changed."""
    import base64
    d = ROOT / "models" / q
    m, t = (json.loads((d / f).read_text("utf-8")) for f in ("meta.json", "terrain.json"))
    n, h = t["n"], np.radians(m["heading"])
    a = np.frombuffer(base64.b64decode(t["h"]), "<i2").reshape(n, n).copy()
    E, N = np.meshgrid(t["x0"] + np.arange(n) * t["c"], t["y0"] - np.arange(n) * t["c"])
    on = xz(-E * np.cos(h) + N * np.sin(h), E * np.sin(h) + N * np.cos(h)) & (a != -32768)
    v = int(round((level - t["off"]) * 10))
    k = on & (a > v)
    if k.any():
        a[k] = v
        t["h"] = base64.b64encode(a.astype("<i2").tobytes()).decode()
        (d / "terrain.json").write_text(json.dumps(t, separators=(",", ":")), "utf-8")
    return int(k.sum())
