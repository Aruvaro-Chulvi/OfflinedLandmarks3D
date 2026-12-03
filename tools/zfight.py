"""
zfight — find and fix z-fighting in a model (MIT).

Two surfaces of different colour that lie on the same plane (or less than 2 cm apart) and overlap make the
GPU draw one or the other depending on the angle: a flicker that is very visible in flight. The usual causes
are a cornice or a slab whose top lies exactly at the height of the roof it should frame, a lawn drawn on the
paving, a window quad pasted on its wall, two parts that share a face.

The fix keeps the larger surface where it is and moves the smaller one 3 cm out, to the side it faces (a roof
up, a soffit down, a window out of its wall). Several layers stack: paving < lawn < path. It moves the vertices
of the surface, so the walls that share them stretch with it and no gap opens.

    python tools/zfight.py models/Q188977/model.glb          # report
    python tools/zfight.py --fix models/Q*/model.glb          # fix in place
    python tools/zfight.py --check models/Q*/model.glb        # exit 1 if any model still fights

meshkit.write_glb runs the fix on every model it writes, so the generators need not care.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glbtool  # noqa: E402

DTOL = 0.02      # m: closer planes fight
NEAR = 0.10      # m: layers this close are placed together (so that a moved one does not land on another)
EPS = 0.03       # m: how far the smaller surface moves
CELL = 0.25      # m: sampling grid on the plane
CTOL = 0.03      # colour difference (linear 0..1, any channel) that shows
MIN_CELLS = 2    # overlaps smaller than this are noise
MAX_SHIFT = 0.15 # m: the most a vertex moves, all passes together
SELF_OK = 2.0    # m²: a fold inside one surface smaller than this passes --check


def _load(path):
    b = Path(path).read_bytes()
    g, binc = glbtool._chunks(b)
    prims = []

    def walk(ni, parent):
        n = g["nodes"][ni]
        M = parent @ glbtool._node_matrix(n)
        if "mesh" in n:
            for p in g["meshes"][n["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                at = p["attributes"]
                if "KHR_mesh_quantization" in g.get("extensionsUsed", []) or g["accessors"][at["POSITION"]]["componentType"] != 5126:
                    raise ValueError("positions are not float: run zfight on the source model, not on a release file")
                loc = glbtool._accessor(g, binc, at["POSITION"])
                pos = (np.hstack([loc, np.ones((len(loc), 1))]) @ M.T)[:, :3]
                idx = glbtool._accessor(g, binc, p["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in p \
                    else np.arange(len(pos)).reshape(-1, 3)
                col = glbtool._accessor(g, binc, at["COLOR_0"])[:, :3] if "COLOR_0" in at else None
                mat = g.get("materials", [])[p["material"]] if p.get("material") is not None else {}
                base = np.array(mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1]))[:3]
                prims.append({"acc": at["POSITION"], "M": M, "pos": pos, "idx": idx, "col": col, "base": base})
        for c in n.get("children", []):
            walk(c, M)

    for ni in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(ni, np.eye(4))
    return g, bytearray(binc), prims


def _triangles(prims):
    T, C, V = [], [], []
    off = 0
    for p in prims:
        T.append(p["pos"][p["idx"]])
        if p["col"] is not None:
            C.append(p["col"][p["idx"]].mean(1) * p["base"])
        else:
            C.append(np.tile(p["base"], (len(p["idx"]), 1)))
        V.append(p["idx"] + off)
        off += len(p["pos"])
    return np.concatenate(T), np.concatenate(C), np.concatenate(V), off


def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def analyze(prims):
    """-> (shift per global vertex (n,3), list of conflicts {area, at, normal, fixed})"""
    T, C, V, nv = _triangles(prims)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    A2 = np.linalg.norm(n, axis=1)
    keep = np.flatnonzero(A2 > 1e-8)
    T, C, V, n, area = T[keep], C[keep], V[keep], n[keep] / A2[keep, None], A2[keep] / 2
    # canonical normal (the plane does not depend on which side a face looks at) and the facing sign
    first = np.where(np.abs(n[:, 0]) > 1e-6, n[:, 0], np.where(np.abs(n[:, 1]) > 1e-6, n[:, 1], n[:, 2]))
    sgn = np.where(first < 0, -1, 1)
    nc = n * sgn[:, None]
    d = (nc * T[:, 0]).sum(1)
    nk = np.round(nc / 0.01).astype(np.int64)
    shift = np.zeros((nv, 3))
    conflicts = []
    order = np.lexsort((d, nk[:, 2], nk[:, 1], nk[:, 0]))
    N = len(order)
    brk = np.flatnonzero((nk[order[1:]] != nk[order[:-1]]).any(1) | (d[order[1:]] - d[order[:-1]] >= NEAR)) + 1
    for grp in np.split(order, brk):
        if len(grp) < 2:
            continue
        if np.abs(C[grp] - C[grp[0]]).max() <= CTOL:
            continue                                            # one colour: nothing to see
        # 2D grid on the plane
        nn = nc[grp].mean(0); nn /= np.linalg.norm(nn)
        u = np.cross(nn, [0.0, 1.0, 0.0] if abs(nn[1]) < 0.9 else [1.0, 0.0, 0.0]); u /= np.linalg.norm(u)
        v = np.cross(nn, u)
        P2 = np.stack([T[grp] @ u, T[grp] @ v], -1)
        lo, hi = P2.min(1), P2.max(1)
        cell = CELL
        ext = hi.max(0) - lo.min(0)
        if ext[0] * ext[1] / cell ** 2 > 2e7:
            cell = float(np.sqrt(ext[0] * ext[1] / 2e7))
        keys, owner = [], []
        for k in range(len(grp)):
            x0, y0 = np.floor(lo[k] / cell).astype(np.int64)
            x1, y1 = np.ceil(hi[k] / cell).astype(np.int64)
            if (x1 - x0) * (y1 - y0) > 4e6:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            gx, gy = gx.ravel(), gy.ravel()
            px, py = (gx + 0.5) * cell, (gy + 0.5) * cell
            a, b, c = P2[k]
            s = np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            ins = np.ones(len(px), bool)
            for p, q in ((a, b), (b, c), (c, a)):
                L = np.hypot(q[0] - p[0], q[1] - p[1])
                ins &= ((q[0] - p[0]) * (py - p[1]) - (q[1] - p[1]) * (px - p[0])) * s > 0.02 * L
            if ins.any():
                keys.append((gx[ins] << 32) ^ (gy[ins] & 0xFFFFFFFF))
                owner.append(np.full(int(ins.sum()), k))
        if not keys:
            continue
        keys = np.concatenate(keys); owner = np.concatenate(owner)
        o = np.argsort(keys, kind="stable"); keys, owner = keys[o], owner[o]
        same = keys[1:] == keys[:-1]
        if not same.any():
            continue
        # pairs: each triangle of a cell with the cell's first one and with the previous one
        runstart = np.r_[0, np.flatnonzero(~same) + 1]
        rid = np.repeat(np.arange(len(runstart)), np.diff(np.r_[runstart, len(keys)]))
        i2 = np.flatnonzero(np.r_[False, same])
        pa = np.r_[owner[runstart[rid[i2]]], owner[i2 - 1]]
        pb = np.r_[owner[i2], owner[i2]]
        pk = np.r_[keys[i2], keys[i2]]
        ok = (pa != pb) & (np.abs(C[grp[pa]] - C[grp[pb]]).max(1) > CTOL) & (np.abs(d[grp[pa]] - d[grp[pb]]) < NEAR)
        if not ok.any():
            continue
        pa, pb, pk = pa[ok], pb[ok], pk[ok]
        # connected surfaces: triangles that share vertices
        gv = V[grp]
        uv_, inv = np.unique(gv.ravel(), return_inverse=True)
        inv = inv.reshape(-1, 3)
        parent = list(range(len(uv_)))
        for t in inv:
            r0 = _find(parent, t[0])
            for x in t[1:]:
                r = _find(parent, x)
                if r != r0:
                    parent[r] = r0
        root = np.array([_find(parent, t[0]) for t in inv])
        _, comp = np.unique(root, return_inverse=True)
        ca, cb = comp[pa], comp[pb]
        diff = ca != cb
        selfc = int(len(np.unique(pk[~diff & (np.abs(d[grp[pa]] - d[grp[pb]]) < DTOL)])))
        ca, cb, pk = ca[diff], cb[diff], pk[diff]
        dd = d[grp[pb[diff]]] - d[grp[pa[diff]]]                # how far b's plane lies out from a's, per overlap
        if not len(ca):
            if selfc >= MIN_CELLS:
                conflicts.append({"area": selfc * cell * cell, "at": T[grp].reshape(-1, 3).mean(0).round(1).tolist(),
                                  "normal": nn.round(2).tolist(), "fixed": False})
            continue
        a_, b_ = np.minimum(ca, cb), np.maximum(ca, cb)
        fights = np.abs(dd) < DTOL
        pair_cells, fight_cells = {}, {}
        for x, y, k, fz in zip(a_.tolist(), b_.tolist(), pk.tolist(), fights.tolist()):
            pair_cells.setdefault((x, y), set()).add(k)
            if fz:
                fight_cells.setdefault((x, y), set()).add(k)
        edges = {p: len(s) for p, s in fight_cells.items() if len(s) >= MIN_CELLS}       # they fight
        near = {p for p, s in pair_cells.items() if len(s) >= MIN_CELLS and p not in edges}  # close, apart
        if not edges:
            continue
        ncomp = comp.max() + 1
        c_area = np.bincount(comp, area[grp], ncomp)
        c_face = np.sign(np.bincount(comp, sgn[grp] * area[grp], ncomp)); c_face[c_face == 0] = 1
        c_lo = np.full(ncomp, np.inf); c_hi = np.full(ncomp, -np.inf)
        np.minimum.at(c_lo, comp, d[grp]); np.maximum.at(c_hi, comp, d[grp])
        c_first = np.full(ncomp, len(grp)); np.minimum.at(c_first, comp, np.arange(len(grp)))
        nb, nr = {}, {}
        for (x, y) in edges:
            nb.setdefault(x, []).append(y); nb.setdefault(y, []).append(x)
        for (x, y) in near:
            nr.setdefault(x, []).append(y); nr.setdefault(y, []).append(x)
        rel = {}                                                 # (c, L) -> (min, max) of d_L - d_c where they overlap
        for x, y, v in zip(ca.tolist(), cb.tolist(), dd.tolist()):
            for key, w in (((x, y), v), ((y, x), -v)):
                r = rel.get(key)
                rel[key] = (w, w) if r is None else (min(r[0], w), max(r[1], w))
        # biggest first; equal ones: the one written later goes on top
        rank = sorted(set(nb) | set(nr), key=lambda c: (-round(c_area[c], 2), -c_first[c]))
        # layers, not a staircase: each surface takes the lowest layer that none of the (bigger) surfaces it
        # overlaps already has, so paving 0 < lawn 1 < path 2, while a chain of overlapping deck slabs goes
        # 0, 1, 0, 1… instead of climbing 3 cm per slab. A surface moves only as far as it must to lie EPS out
        # from the lower layers it overlaps (and EPS in from the higher ones), measured where they overlap.
        level, sh = {}, {}
        for c in rank:
            used = {level[L] for L in nb.get(c, ()) if L in level}
            k = 0
            while k in used:
                k += 1
            level[c] = k
            f = c_face[c]
            need, room = 0.0, np.inf                            # along the side c faces
            for L in nb.get(c, []) + nr.get(c, []):
                if L not in level:
                    continue
                lo, hi = rel[(c, L)]
                lo, hi = (lo + sh[L], hi + sh[L]) if f > 0 else (-(hi + sh[L]), -(lo + sh[L]))
                fight = L in nb.get(c, ())
                if (level[L] < k) if fight else (lo + hi < 0):        # a layer apart keeps its side
                    need = max(need, hi + EPS)
                else:
                    room = min(room, lo - EPS)
            s_ = need if need > 0 else min(0.0, room)
            sh[c] = f * s_
        tot = sum(edges.values()) * cell * cell
        for c, s in sh.items():
            if abs(s) > 1e-4:
                vs = np.unique(gv[comp == c])
                shift[vs] += s * nn
        conflicts.append({"area": round(tot, 2), "at": T[grp].reshape(-1, 3).mean(0).round(1).tolist(),
                          "normal": nn.round(2).tolist(), "fixed": True})
    conflicts.sort(key=lambda c: -c["area"])
    return shift, conflicts


def _write(path, g, binc, prims, shift):
    off = 0
    done = set()
    for p in prims:
        n = len(p["pos"])
        s = shift[off:off + n]
        off += n
        if not np.any(s) or p["acc"] in done:
            continue
        done.add(p["acc"])
        a = g["accessors"][p["acc"]]
        bv = g["bufferViews"][a["bufferView"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or 12
        Minv = np.linalg.inv(p["M"][:3, :3])
        loc = glbtool._accessor(g, bytes(binc), p["acc"]) + s @ Minv.T
        loc32 = loc.astype(np.float32)
        for i in range(n):
            binc[start + i * stride:start + i * stride + 12] = loc32[i].tobytes()
        a["min"] = loc32.min(0).tolist(); a["max"] = loc32.max(0).tolist()
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    while len(binc) % 4:
        binc.append(0)
    total = 12 + 8 + len(js) + 8 + len(binc)
    with open(path, "wb") as fh:
        fh.write(b"glTF" + struct.pack("<II", 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(binc), 0x004E4942) + bytes(binc))


def report(path):
    g, binc, prims = _load(path)
    return analyze(prims)[1]


def fix(path, passes=5):
    """Fix in place. -> (m² fighting before, m² left after)"""
    before = after = None
    total = None
    for k in range(passes):
        g, binc, prims = _load(path)
        shift, conf = analyze(prims)
        area = sum(c["area"] for c in conf)
        if before is None:
            before = area
            total = np.zeros_like(shift)
        after = area
        # never more than MAX_SHIFT from where the author put it (deep piles of coplanar boxes, mostly hidden)
        new = total + shift
        n = np.linalg.norm(new, axis=1)
        over = n > MAX_SHIFT
        new[over] *= (MAX_SHIFT / n[over])[:, None]
        shift = new - total
        total = new
        if not np.any(np.abs(shift) > 1e-6):
            break
        _write(path, g, binc, prims, shift)
    else:
        after = sum(c["area"] for c in report(path))
    return before, after


def main(argv):
    mode = "report"
    if argv and argv[0] in ("--fix", "--check"):
        mode = argv.pop(0)[2:]
    bad = 0
    for p in argv:
        if mode == "fix":
            b, a = fix(p)
            print(f"{p}: {b:.1f} m² -> {a:.1f} m²" if b else f"{p}: ok")
            bad += a > 0
        else:
            conf = report(p)
            tot = sum(c["area"] for c in conf)
            print(f"{p}: {'ok' if not conf else f'{len(conf)} surfaces, {tot:.1f} m² fighting'}")
            for c in conf[:6 if mode == "report" else 3]:
                print(f"    {c['area']:8.1f} m²  at {c['at']}  normal {c['normal']}" + ("" if c["fixed"] else "  (inside one surface: fix by hand)"))
            # fixable ones always count; a fold inside one surface only when it is large enough to see
            bad += any(c["fixed"] or c["area"] > SELF_OK for c in conf)
        sys.stdout.flush()
    return 1 if (mode == "check" and bad) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
