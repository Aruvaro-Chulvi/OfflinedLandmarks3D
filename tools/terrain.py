"""
Detailed terrain around a model -> models/<Q>/terrain.json (Offlined uses it instead of its own 90 m relief).

    python tools/terrain.py Q171517 Q676203        # these models
    python tools/terrain.py --keep                  # every model with "ground": "keep"
    python tools/terrain.py --all                   # every model
    python tools/terrain.py --keep --missing        # only those that have no terrain.json yet

Why: Offlined's relief is Copernicus GLO-90 (90 m) where the person has downloaded it and GEBCO (about 450 m)
everywhere else. A crest, a cliff or the slope of a palace's gardens come out blunt or metres off, and a model that
sits on them floats or sinks. With the real ground of the area the game only has to move the terrain a little to fit
the model (MODEL_SPEC §3).

Sources (all allow commercial use and redistribution with attribution; Copernicus GLO-30 does not, so it is not used):
  · Spain: IGN MDT05, bare earth, 5 m (CC BY 4.0, scne.es), its UTM grid, WCS https://servicios.idee.es/wcs-inspire/mdt
  · United States: USGS 3DEP, bare earth, 1–10 m (public domain), ImageServer exportImage
  · Everywhere else: GEDTM30 v1.2 (OpenGeoHub, 30 m, CC BY 4.0), a terrain model with most of the trees and buildings
    taken out. Against the IGN's MDT05 around ten Spanish monuments its error is about half that of the AWS Terrain
    Tiles used before (Alhambra 4.9 m rms against 9.4, Coca 2.3 against 6.1), and at Angkor it takes off some 11 m of
    forest. Needs rasterio. "--tiles" uses the AWS Terrain Tiles (Tilezen; SRTM 30 m and others) instead,
    and so does "terrain_source": "tiles" in meta.json: the United Kingdom (its tiles are finer), dense old towns where
    GEDTM30 takes the houses for ground, and models made on that relief.
    What is big stays in it in part (the Colosseum, the Taj Mahal, a pyramid…). For a
    model on flat ground ("flatten") its footprint plus 20 m is cut out and filled from the ground around it, so the
    game does not put a hump of the building's own shape under the model. For a "keep" model only what stands above
    that fill inside the footprint is cut (the Taj Mahal off its platform, a pyramid off the plateau). A model that
    follows a hill with no building to remove (Machu Picchu) sets "terrain_cut": false in its meta.json.

The grid is square around the model's position, in metres east (x) and north (y) at the scale of Web Mercator at
that latitude (the same metres the game uses), row 0 the northernmost. Heights: decimetres above "off" (int16,
little-endian, base64); -32768 = no data. meta.json "terrain_radius" (m, default 1200) sets its half-width.

Standard library + numpy + Pillow, and rasterio outside Spain and the USA (tools/requirements.txt). Needs a connection.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glbtool  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TILES = False                  # --tiles
UA = {"User-Agent": "OfflinedLandmarks3D-tools (https://github.com/Aruvaro-Chulvi/OfflinedLandmarks3D)"}
R_EARTH = 6378137.0
RADIUS = 1200.0

ATTR = {
    "ign": "MDT05 © Instituto Geográfico Nacional de España (CC BY 4.0, scne.es)",
    "usgs": "3DEP data courtesy of the U.S. Geological Survey",
    "gedtm": "GEDTM30 v1.2 © OpenGeoHub (Ho, Hengl et al.), CC BY 4.0, doi.org/10.5281/zenodo.18887460",
    "tiles": ("Terrain Tiles (registry.opendata.aws/terrain-tiles): SRTM, GMTED2010 and 3DEP courtesy of the U.S. "
              "Geological Survey; ETOPO1 U.S. National Oceanic and Atmospheric Administration"),
    "tiles_eu": "; EU-DEM produced using Copernicus data and information funded by the European Union",
}
SPAIN = [(-9.6, 35.8, 4.6, 44.0), (-18.4, 27.4, -13.2, 29.6)]
USA = [(-125.0, 24.0, -66.5, 49.5), (-170.0, 51.0, -129.0, 71.5), (-160.5, 18.8, -154.5, 22.4)]
EUROPE = (-25.0, 34.0, 45.0, 72.0)


def inside(lat, lon, boxes):
    return any(w <= lon <= e and s <= lat <= n for w, s, e, n in boxes)


def get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception as ex:                                     # noqa: BLE001
            if k == tries - 1:
                raise
            print("   retry", ex)
            time.sleep(3 * (k + 1))
    raise RuntimeError("unreachable")


def merc_y(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def local_to_ll(lat0, lon0, x, y):
    """Metres east/north (Web Mercator scale at lat0) -> lat, lon (numpy arrays)."""
    k = R_EARTH * math.cos(math.radians(lat0))
    lon = lon0 + np.degrees(x / k)
    my = merc_y(lat0) + y / k
    lat = np.degrees(2 * np.arctan(np.exp(my)) - math.pi / 2)
    return lat, lon


def bilinear(a, fi, fj):
    """a[rows, cols] at fractional (row fj, col fi); NaN outside or where a corner is NaN."""
    ny, nx = a.shape
    i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
    tx, tz = fi - i0, fj - j0
    ok = (i0 >= 0) & (j0 >= 0) & (i0 < nx - 1) & (j0 < ny - 1)
    i0c, j0c = np.clip(i0, 0, nx - 2), np.clip(j0, 0, ny - 2)
    v = (a[j0c, i0c] * (1 - tx) * (1 - tz) + a[j0c, i0c + 1] * tx * (1 - tz)
         + a[j0c + 1, i0c] * (1 - tx) * tz + a[j0c + 1, i0c + 1] * tx * tz)
    return np.where(ok, v, np.nan)


# ── Fuentes: cada una devuelve una función (lat, lon) -> altura (NaN sin dato) ──
def utm(lat, lon, zone):
    """lat, lon (ETRS89, degrees) -> UTM easting, northing (Krüger series, under 1 mm)."""
    f = 1 / 298.257222101
    n = f / (2 - f)
    A = R_EARTH / (1 + n) * (1 + n * n / 4 + n ** 4 / 64)
    al = (n / 2 - 2 * n * n / 3 + 5 * n ** 3 / 16, 13 * n * n / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240)
    p, l = np.radians(lat), np.radians(np.asarray(lon) - (6 * zone - 183))
    ec = 2 * math.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(p)) - ec * np.arctanh(ec * np.sin(p)))
    xi, et = np.arctan2(t, np.cos(l)), np.arctanh(np.sin(l) / np.sqrt(1 + t * t))
    x = et + sum(a * np.cos(2 * k * xi) * np.sinh(2 * k * et) for k, a in enumerate(al, 1))
    y = xi + sum(a * np.sin(2 * k * xi) * np.cosh(2 * k * et) for k, a in enumerate(al, 1))
    return 500000 + 0.9996 * A * x, 0.9996 * A * y


def src_ign(s, w, n, e):
    """The service cuts at its own cells but writes the box you asked for in the header, so a free box comes out up to
    a cell (5 m) off. Its UTM coverage has its cells centred on multiples of 5 m: asked from cell centre to cell
    centre, the cell of the south-west corner is known and the header is not needed."""
    zone, cov = (28, "Elevacion4083_5") if w < -13 else (30, "Elevacion25830_5")
    C = 5.0
    E, N = utm(np.array([s, s, n, n, s, n]), np.array([w, e, w, e, (w + e) / 2, (w + e) / 2]), zone)
    x0, x1 = math.floor(E.min() / C) * C, math.ceil(E.max() / C) * C
    y0, y1 = math.floor(N.min() / C) * C, math.ceil(N.max() / C) * C
    url = ("https://servicios.idee.es/wcs-inspire/mdt?service=WCS&version=2.0.1&request=GetCoverage"
           f"&coverageId={cov}&subset=x({x0:.1f},{x1:.1f})&subset=y({y0:.1f},{y1:.1f})&format=ArcGrid")
    txt = get(url).decode("latin-1")
    if "ncols" not in txt:
        raise ValueError("IGN WCS: " + txt[:300])
    lines = txt[txt.index("ncols"):].splitlines()
    hd, k = {}, 0
    while k < len(lines) and lines[k].split() and lines[k].split()[0].lower() in (
            "ncols", "nrows", "xllcorner", "yllcorner", "dx", "dy", "cellsize", "nodata_value", "xllcenter", "yllcenter"):
        a, b = lines[k].split()[:2]; hd[a.lower()] = float(b); k += 1
    nc, nr = int(hd["ncols"]), int(hd["nrows"])
    if (nc, nr) != (round((x1 - x0) / C), round((y1 - y0) / C)) or hd.get("cellsize", hd.get("dx")) != C:
        raise ValueError(f"IGN WCS: {nc}x{nr} cells for {x1 - x0:g}x{y1 - y0:g} m")
    vals = np.array(" ".join(l for l in lines[k:] if l and not l.startswith("--")).split()[:nc * nr], dtype=np.float32)
    a = vals.reshape(nr, nc)
    if "nodata_value" in hd:
        a[a == hd["nodata_value"]] = np.nan

    def f(lat, lon):                                               # row 0: the cell centred on y1 (north -> south)
        E, N = utm(lat, lon, zone)
        return bilinear(a, (E - x0) / C, (y1 - N) / C)
    return f, "ign", 5.0


def src_usgs(s, w, n, e, cell):
    W = max(2, min(8000, int(round((e - w) * 111320 * math.cos(math.radians((s + n) / 2)) / cell))))
    H = max(2, min(8000, int(round((n - s) * 110574 / cell))))
    url = ("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
           f"?bbox={w:.6f},{s:.6f},{e:.6f},{n:.6f}&bboxSR=4326&imageSR=4326&size={W},{H}&format=bsq&pixelType=F32"
           "&interpolation=RSP_BilinearInterpolation&f=image")
    b = get(url)
    if len(b) < W * H * 4:
        raise ValueError(f"3DEP: {len(b)} bytes for {W}x{H}")
    a = np.frombuffer(b[:W * H * 4], dtype="<f4").reshape(H, W).astype(np.float32).copy()
    a[(a < -1000) | (a > 9000)] = np.nan
    dx, dy = (e - w) / W, (n - s) / H
    return lambda lat, lon: bilinear(a, (lon - w) / dx - 0.5, (n - lat) / dy - 0.5), "usgs", 1.0


GEDTM = "https://s3.opengeohub.org/global/dtm/v1.2/gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif"


def src_gedtm(s, w, n, e):
    """Window of the world file (a cloud optimised GeoTIFF: only the blocks needed are read)."""
    import os
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("GDAL_HTTP_TIMEOUT", "60")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open("/vsicurl/" + GEDTM) as d:
        W = from_bounds(w, s, e, n, d.transform).round_offsets().round_lengths()
        a = d.read(1, window=W, boundless=True, fill_value=d.nodata).astype(np.float32)
        t = d.window_transform(W)
        # metres as they are: the "scale" of 0.1 the file declares is left over from an integer version
        a[(a == np.float32(d.nodata)) | (a < -1000) | (a > 9000)] = np.nan
    return lambda lat, lon: bilinear(a, (lon - t.c) / t.a - 0.5, (lat - t.f) / t.e - 0.5), "gedtm", 30.0


def src_tiles(s, w, n, e, z=14):
    def tx(lon): return (lon + 180) / 360 * 2 ** z
    def ty(lat): return (1 - merc_y(lat) / math.pi) / 2 * 2 ** z
    x0, x1, y0, y1 = int(tx(w)), int(tx(e)), int(ty(n)), int(ty(s))
    a = np.full(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.nan, np.float32)
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            im = np.asarray(Image.open(io.BytesIO(get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png")))
                            .convert("RGB"), dtype=np.float32)
            a[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
    def f(lat, lon):
        lon = np.asarray(lon); lat = np.asarray(lat)
        px = ((lon + 180) / 360 * 2 ** z - x0) * 256 - 0.5
        py = ((1 - np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) / np.pi) / 2 * 2 ** z - y0) * 256 - 0.5
        return bilinear(a, px, py)
    return f, "tiles", 2 * math.pi * R_EARTH * math.cos(math.radians((s + n) / 2)) / 2 ** z / 256


def in_poly(x, y, P):
    """Point-in-polygon (ray casting) for arrays x, y; P: [[x, y], ...]."""
    ins = np.zeros(x.shape, bool)
    n = len(P)
    for i in range(n):
        x1, y1 = P[i]; x2, y2 = P[i - 1]
        c = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1)
        ins ^= c
    return ins


def cut_building(h, X, Y, meta, d: Path, grow=20.0, only_down=False):
    """Surface model: the footprint (+ grow m) is filled from the ground around it (harmonic fill, Jacobi); with
    only_down, a cell keeps its height where that is below the fill."""
    fp = meta.get("footprint")
    if not fp:
        fp = glbtool.footprint(glbtool.read_glb(d / "model.glb"))
    th = math.pi - math.radians(meta.get("heading", 0)); cs, sn = math.cos(th), math.sin(th)
    # del modelo (x, z) al terreno (este, norte), como Offlined; y crecida desde su centro
    P = np.array([[x * cs + z * sn, -(-x * sn + z * cs)] for x, z in fp])
    c = P.mean(0)
    r = np.linalg.norm(P - c, axis=1, keepdims=True)
    P = c + (P - c) * (r + grow) / np.maximum(r, 1e-6)
    mask = in_poly(X, Y, P.tolist())
    if not mask.any():
        return h, 0
    g = np.where(mask, np.nan, h)
    ring = np.nanmean(g)
    g = np.where(np.isnan(g), ring, g)
    for _ in range(600):
        avg = (np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1)) / 4
        g = np.where(mask, avg, g)
    if only_down:
        g = np.where(np.isfinite(h), np.minimum(g, h), g)
    return np.where(np.isfinite(h) | mask, g, h), int(mask.sum())


def summit(h, X, Y, s):
    """meta.json "terrain_summit": {"height": m a.s.l., "flat": m, "slope": [N, E, S, W] (fall per metre), "source"}.
    A needle of rock that every free elevation model misses (Corcovado: 510 m under the Cristo Redentor, with a top of
    620 m drawn 200 m west of it; it is 710 m): the published height at the model, falling away with its slopes to
    wherever it meets the relief."""
    d = np.maximum(0.0, np.hypot(X, Y) - float(s.get("flat", 30)))
    a = np.degrees(np.arctan2(X, Y)) % 360 / 90.0
    k = np.array(list(s["slope"]) + [s["slope"][0]], float)
    i = np.floor(a).astype(int) % 4
    f = a - np.floor(a)
    slope = k[i] * (1 - f) + k[i + 1] * f
    top = float(s["height"]) - slope * d
    w = 12.0                                                         # smooth where the two meet
    return np.where(np.isfinite(h), np.logaddexp(h / w, top / w) * w, h)


def dam_foot(h, X, Y, meta, f_h):
    """meta.json "terrain_dam": [[[x, z] foot, [x, z] crest, [x, z] shore], ...] (model metres), sections along a dam.
    The bare-earth models take the dam out badly: a ramp from its foot to well inside the reservoir (or the dam itself,
    spread over their cells). Between the foot and the crest the ground is that of the foot, never higher than it was;
    between the crest and the shore (optional), that of the shore, never lower: the water reaches the wall.
    "terrain_lake": the level (m) of that reservoir. The surveys join flights made with the water at different levels,
    with a step between them; from the shore on, the water within 4 m under that level goes up to it."""
    th = math.pi - math.radians(meta.get("heading", 0)); cs, sn = math.cos(th), math.sin(th)
    S = np.asarray(meta["terrain_dam"], float)                       # n × 2 or 3 × (x, z)
    E = np.stack([S[..., 0] * cs + S[..., 1] * sn, S[..., 0] * sn - S[..., 1] * cs], -1)
    zf = f_h(E[:, 0, 0], E[:, 0, 1])
    lake = meta.get("terrain_lake")
    n = 0
    old = h.copy(); wall = np.zeros(h.shape, bool); wet = np.zeros(h.shape, bool)

    def fill(A, B, za, zb, up):
        nonlocal n
        for a, b, c, d, z0, z1 in zip(A[:-1], A[1:], B[1:], B[:-1], za[:-1], za[1:]):
            m = in_poly(X, Y, [a, b, c, d])
            if not m.any() or not (np.isfinite(z0) and np.isfinite(z1)):
                continue
            t = b - a
            u = np.clip(((X[m] - a[0]) * t[0] + (Y[m] - a[1]) * t[1]) / max(float(t @ t), 1e-9), 0, 1)
            g = z0 * (1 - u) + z1 * u
            h[m] = np.fmax(old[m], g) if up else np.fmin(old[m], g)
            (wet if up else wall)[m] = True
            n += int(m.sum())
    if S.shape[1] > 2:
        zs = f_h(E[:, 2, 0], E[:, 2, 1])
        if lake is not None:
            zs = np.where((zs > lake - 4) & (zs < lake), lake, zs)
        fill(E[:, 2], E[:, 1], zs, zs, True)
    fill(E[:, 0], E[:, 1], zf, zf, False)
    if lake is not None:
        free = (h > lake - 4) & (h < lake) & ~wall
        sea = wet & ~wall & (h >= lake - 4) & (h <= lake + 0.05)
        while True:
            g = sea.copy()
            g[1:] |= sea[:-1]; g[:-1] |= sea[1:]; g[:, 1:] |= sea[:, :-1]; g[:, :-1] |= sea[:, 1:]
            g &= free | sea
            if g.sum() == sea.sum():
                break
            sea = g
        n += int((sea & ~wet).sum())
        h[sea] = lake
    return h, n


def build(qid: str) -> dict:
    meta = json.loads((ROOT / "models" / qid / "meta.json").read_text("utf-8"))
    lat0, lon0 = float(meta["position"]["lat"]), float(meta["position"]["lon"])
    R = float(meta.get("terrain_radius") or RADIUS)
    # caja en grados con margen (para la interpolación del borde)
    dlat = (R + 60) / 110574.0; dlon = (R + 60) / (111320.0 * math.cos(math.radians(lat0)))
    s, n, w, e = lat0 - dlat, lat0 + dlat, lon0 - dlon, lon0 + dlon
    if inside(lat0, lon0, SPAIN):
        f, kind, res = src_ign(s, w, n, e); cell = 8.0
    elif inside(lat0, lon0, USA):
        f, kind, res = src_usgs(s, w, n, e, 4.0); cell = 8.0
    else:
        f, kind, res = (src_tiles if TILES or meta.get("terrain_source") == "tiles" else src_gedtm)(s, w, n, e); cell = 15.0
    cell = float(meta.get("terrain_cell") or cell)                  # a finer grid where 8 m is too coarse (a thin dam)
    nx = int(math.ceil(2 * R / cell)) + 1
    xs = -R + np.arange(nx) * cell                                  # oeste -> este
    ys = R - np.arange(nx) * cell                                   # norte -> sur
    X, Y = np.meshgrid(xs, ys)
    lat, lon = local_to_ll(lat0, lon0, X, Y)
    h = f(lat, lon).astype(np.float64)
    cut = 0
    if kind in ("tiles", "gedtm") and meta.get("terrain_cut", True):
        keep = meta.get("ground", "flatten") == "keep"
        h, cut = cut_building(h, X, Y, meta, ROOT / "models" / qid, grow=0.0 if keep else 20.0, only_down=keep)
    if meta.get("terrain_dam"):
        h, cut = dam_foot(h, X, Y, meta, lambda x, y: f(*local_to_ll(lat0, lon0, np.asarray(x), np.asarray(y))))
    if meta.get("terrain_summit"):
        h = summit(h, X, Y, meta["terrain_summit"])
    good = np.isfinite(h)
    if good.mean() < 0.5:
        raise ValueError(f"{qid}: only {good.mean():.0%} of the area has data from {kind}")
    off = float(np.round(np.nanmean(h)))
    q = np.where(good, np.clip(np.round((h - off) * 10), -32767, 32767), -32768).astype("<i2")
    attr = ATTR[kind] + (ATTR["tiles_eu"] if kind == "tiles" and inside(lat0, lon0, [EUROPE]) else "")
    return {"v": 1, "lat": lat0, "lon": lon0, "c": cell, "n": nx, "x0": float(xs[0]), "y0": float(ys[0]), "off": off,
            "h": base64.b64encode(q.tobytes()).decode("ascii"), "source": kind, "source_res": round(res, 1),
            "attribution": attr, "min": round(float(np.nanmin(h)), 1), "max": round(float(np.nanmax(h)), 1),
            "building_cut": cut}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--keep", action="store_true", help='every model with "ground": "keep"')
    ap.add_argument("--all", action="store_true", help="every model")
    ap.add_argument("--missing", action="store_true", help="skip models that already have terrain.json")
    ap.add_argument("--source", help="only models whose existing terrain.json comes from this source (ign, usgs, gedtm, tiles)")
    ap.add_argument("--tiles", action="store_true", help="AWS Terrain Tiles instead of GEDTM30")
    a = ap.parse_args()
    global TILES
    TILES = a.tiles
    ids = list(a.ids)
    if a.keep or a.all:
        for d in sorted((ROOT / "models").glob("Q*")):
            if (d / "meta.json").exists():
                m = json.loads((d / "meta.json").read_text("utf-8"))
                if a.all or m.get("ground") == "keep":
                    ids.append(d.name)
    if not ids:
        sys.exit(__doc__)
    bad = 0
    for q in dict.fromkeys(ids):
        out = ROOT / "models" / q / "terrain.json"
        if a.missing and out.exists():
            continue
        if a.source and not (out.exists() and json.loads(out.read_text("utf-8")).get("source") == a.source):
            continue
        try:
            t = build(q)
        except Exception as ex:                                     # noqa: BLE001
            print(f"{q}: ERROR {ex}"); bad += 1; continue
        out.write_text(json.dumps(t, separators=(",", ":")) + "\n", "utf-8", newline="\n")
        print(f"{q}: {t['source']} ({t['source_res']} m) -> {t['n']}x{t['n']} cells of {t['c']:g} m, "
              f"{t['min']}–{t['max']} m, {out.stat().st_size / 1024:.0f} KB"
              + (f", building cut out ({t['building_cut']} cells)" if t.get("building_cut") else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
