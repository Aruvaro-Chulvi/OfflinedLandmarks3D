"""
Casa del Labrador (Q5755509), Jardín del Príncipe, Aranjuez — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The building: Juan de Villanueva (1791–1794, died 1811) for the future Charles IV, enlarged with the two wings
and the court of honour by Isidro González Velázquez (1798–1803, died 1840). Public domain.

What is modelled:
- The house: the main block and the two wings round the court of honour, three storeys — the ground floor in
  white stone (granite ashlar, partly replaced by false-stone cladding in 1964–1968), the two upper storeys in
  brick with stone frames, the balconies and niches with statues of the main floor, the frieze of reliefs under
  the cornice, the slate hipped roofs with dormers and chimneys, the royal arms with the two angels over the
  cornice of the court front, the plaque «Reinando Carlos IV. Año de MDCCCIII».
- The court: the two one-storey arcades along the inner sides of the wings, with their terraces, iron railings
  and the busts of Greco-Roman figures on pedestals; the stone paving; the iron railing with stone pillars topped
  by busts and the wrought-iron gate that closes the court.
- The surroundings: the sanded plaza round the house, the two rows of planted beds along its flanks with their
  box edging and trees, the hedges that frame them.
- Not modelled: the lawns and avenues of the Jardín del Príncipe further out, the interiors.

Measurements (see meta.json for the sources):
- Plan: OpenStreetMap way 389892208 (the house), ways 389892211 and 389892212 (the arcades), way 1448321444 (the
  railing), way 1448324505 (the plaza), ways 803123388–803123400 (the beds), in the axes of heading 149.9° (the
  court of honour opens to the south-south-east). Main block 48.5 × 11 m, wings 10 m wide, 30.6 m deep in all.
- Heights from photographs on Wikimedia Commons scaled on the plan, checked with the IGN lidar surface (ground
  491 m, ridge 503 m): ground floor 4.0 m, cornice 9.6 m, ridge 12.3 m, the arms to 12.6 m; arcades 4.0 m to
  the terrace.
- The house has been under a temporary cover for its restoration since 2023 (PNOA orthophoto); it is modelled
  finished, as in the photographs.
Ground: flat (the Jardín del Príncipe, ≈ 490 m); y = 0 is the court.

Axes (docs/MODEL_SPEC.md): +Y up, the court of honour (main front) faces +Z (heading 149.9°), +X points to
59.9° (east-north-east). Origin at the centroid of the OSM outline (in the main block).

    python model_sources/Q5755509_casa_del_labrador.py   -> models/Q5755509/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
from archkit import add, at, ball, band, bx, deck, disc, flat, grow, leafy, limb, mould, op, person, prism, recess, rect, ring, ring_area, save, side, sides, up, wall  # noqa: E402
from villakit import GS, louvres, rail, seams, slope  # noqa: E402

rng = np.random.default_rng(1803)
BR, ST, PN = np.array((0.79, 0.605, 0.475)), np.array((0.885, 0.865, 0.82)), np.array((0.90, 0.88, 0.835))
SL, SH, IR, GN = np.array((0.42, 0.435, 0.47)), np.array((0.42, 0.25, 0.19)), np.array((0.16, 0.17, 0.17)), np.array((0.76, 0.745, 0.71))
MB, SD, PV = np.array((0.91, 0.90, 0.87)), np.array((0.80, 0.735, 0.63)), np.array((0.76, 0.735, 0.69))
F, G1, E, RG = -2.0, 4.0, 9.6, 2.7

# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL), metres in the model axes ───────────────────
DATA = json.loads(r"""{"outline":[[-25.05,-11.76],[23.49,-11.67],[23.52,18.8],[13.57,18.8],[13.51,-0.76],[8.14,-0.75],[-9.77,-0.72],[-18.77,-0.7],[-18.75,10.46],[-14.85,10.4],[-14.97,18.79],[-24.89,18.8]],"arcades":[[[8.14,-0.75],[13.51,-0.76],[13.57,18.8],[7.98,18.79]],[[-18.77,-0.7],[-9.77,-0.72],[-9.51,18.8],[-14.97,18.79],[-14.85,10.4],[-18.75,10.46]]],"fence":[[-9.51,18.8],[0.03,18.79],[7.98,18.79]],"plaza":[[-48.78,-49.85],[-48.12,13.98],[-49.02,16.15],[-49.95,18.43],[-49.6,20.72],[-50.61,20.82],[-51.67,21.37],[-52.4,22.33],[-52.74,23.64],[-52.7,24.44],[-52.29,25.31],[-51.12,26.33],[-50.01,26.72],[-50.07,27.74],[-43.86,27.69],[-40.77,28.35],[-37.22,29.1],[-36.62,28.48],[-35.89,28.13],[-33.83,27.94],[-26.45,28.08],[-25.43,28.54],[-24.91,29.51],[-24.08,30.91],[-22.93,32.58],[-21.49,34.31],[-20.02,35.79],[-18.2,37.37],[-15.07,39.51],[-12.71,40.83],[-12.07,41.46],[-0.56,41.73],[10.14,41.99],[11.05,41.01],[14.53,39.15],[16.61,37.62],[18.33,36.21],[21.38,32.85],[23.89,29.22],[24.44,28.57],[25.5,28.21],[33.43,28.4],[34.85,28.75],[35.54,29.3],[39.31,28.81],[42.4,28.4],[49.04,28.5],[49.01,27.12],[50.36,26.64],[51.27,25.7],[51.71,24.38],[51.54,23.09],[50.89,22.03],[50.15,21.54],[49.19,21.19],[48.9,18.89],[48.71,17.3],[49.21,-49.67],[46.06,-51.15],[42.63,-52.75],[35.26,-40.07],[33.21,-36.53],[24.08,-49.74],[1.81,-50.44],[-3.96,-50.48],[-27.44,-50.58],[-35.77,-35.35],[-37.67,-38.79],[-44.7,-51.08],[-46.75,-50.46]],"beds":[[[41.93,-34.86],[41.92,-26.44],[41.64,-26.34],[41.36,-26.13],[41.13,-25.91],[40.96,-25.69],[40.79,-25.33],[37.61,-25.33],[36.98,-26.07]],[[40.75,-23.33],[40.92,-22.97],[41.1,-22.73],[41.35,-22.5],[41.61,-22.33],[41.95,-22.14],[41.94,-18.86],[41.69,-18.74],[41.46,-18.59],[41.22,-18.42],[41.01,-18.21],[40.8,-17.87],[37.45,-17.74],[37.29,-18.01],[37.12,-18.24],[36.94,-18.42],[36.71,-18.6],[36.53,-18.7],[36.3,-18.77],[36.31,-22.12],[36.57,-22.22],[36.83,-22.44],[37.05,-22.61],[37.26,-22.85],[37.46,-23.24]],[[40.84,-16.51],[41.07,-16.16],[41.26,-15.93],[41.54,-15.72],[41.9,-15.51],[41.89,-12.37],[41.62,-12.26],[41.37,-12.11],[41.13,-11.93],[40.91,-11.68],[40.75,-11.48],[40.63,-11.25],[37.54,-11.08],[37.39,-11.43],[37.23,-11.64],[36.99,-11.82],[36.63,-12.02],[36.29,-12.2],[36.33,-15.48],[36.76,-15.69],[37.02,-15.91],[37.24,-16.16],[37.44,-16.47]],[[40.6,-9.92],[40.8,-9.6],[40.97,-9.39],[41.22,-9.17],[41.48,-9.0],[41.84,-8.86],[41.81,-5.67],[41.55,-5.48],[41.22,-5.17],[41.03,-4.87],[40.92,-4.67],[40.86,-4.42],[37.59,-4.22],[37.45,-4.5],[37.26,-4.71],[36.98,-4.97],[36.67,-5.15],[36.3,-5.28],[36.33,-8.91],[36.53,-9.0],[36.76,-9.17],[36.97,-9.35],[37.14,-9.55],[37.3,-9.81]],[[40.68,-2.3],[40.84,-2.05],[41.05,-1.8],[41.25,-1.6],[41.47,-1.45],[41.82,-1.27],[41.91,2.04],[41.66,2.15],[41.44,2.3],[41.22,2.47],[40.98,2.76],[40.8,3.05],[37.42,3.07],[37.21,2.74],[37.05,2.53],[36.84,2.36],[36.59,2.2],[36.37,2.09],[36.32,-1.1],[36.58,-1.21],[36.81,-1.38],[37.02,-1.56],[37.25,-1.89],[37.42,-2.19]],[[40.69,4.3],[40.84,4.56],[40.98,4.8],[41.23,5.04],[41.47,5.21],[41.81,5.39],[41.86,8.34],[41.57,8.46],[41.32,8.62],[41.11,8.76],[40.85,9.04],[40.64,9.35],[37.27,9.63],[37.16,9.37],[37.0,9.13],[36.81,8.9],[36.58,8.73],[36.33,8.57],[36.35,5.41],[36.64,5.29],[36.87,5.11],[37.1,4.9],[37.31,4.63],[37.43,4.41]],[[40.74,10.9],[40.9,11.12],[41.04,11.3],[41.27,11.5],[41.5,11.64],[41.78,11.76],[41.86,14.87],[41.58,15.03],[41.39,15.16],[41.2,15.32],[41.03,15.51],[40.87,15.74],[40.71,16.09],[37.62,16.27],[37.43,15.97],[37.24,15.76],[37.03,15.59],[36.79,15.43],[36.57,15.32],[36.35,15.26],[36.36,12.05],[36.59,11.92],[36.88,11.74],[37.11,11.53],[37.29,11.29],[37.44,11.01]],[[-46.92,-39.32],[-40.27,-26.88],[-40.96,-25.59],[-45.01,-25.51],[-45.08,-25.78],[-45.16,-26.01],[-45.28,-26.31],[-45.51,-26.61],[-45.79,-26.88],[-46.15,-27.08],[-46.46,-27.2],[-46.79,-27.28]],[[-45.14,-23.48],[-40.5,-23.59],[-40.38,-23.2],[-40.2,-22.84],[-39.93,-22.5],[-39.46,-22.15],[-39.15,-22.01],[-38.81,-21.93],[-38.72,-16.73],[-39.03,-16.68],[-39.34,-16.55],[-39.66,-16.37],[-39.89,-16.19],[-40.08,-15.98],[-40.27,-15.73],[-40.39,-15.47],[-40.46,-15.19],[-45.0,-14.92],[-45.08,-15.28],[-45.27,-15.65],[-45.58,-16.09],[-45.95,-16.33],[-46.31,-16.5],[-46.67,-16.58],[-46.73,-21.73],[-46.4,-21.83],[-46.17,-21.94],[-45.88,-22.14],[-45.6,-22.39],[-45.39,-22.7],[-45.25,-22.98],[-45.16,-23.25]],[[-45.16,-13.01],[-40.34,-13.1],[-40.2,-12.78],[-39.98,-12.42],[-39.67,-12.11],[-39.35,-11.9],[-39.02,-11.77],[-38.7,-11.7],[-38.57,-5.96],[-38.85,-5.93],[-39.09,-5.84],[-39.39,-5.69],[-39.64,-5.55],[-39.87,-5.35],[-40.13,-4.98],[-40.37,-4.51],[-44.88,-4.38],[-45.12,-5.07],[-45.48,-5.51],[-45.84,-5.78],[-46.23,-5.97],[-46.55,-6.03],[-46.61,-11.47],[-46.36,-11.54],[-46.12,-11.64],[-45.88,-11.83],[-45.66,-12.03],[-45.43,-12.31],[-45.3,-12.58],[-45.2,-12.79]],[[-44.95,-2.47],[-40.41,-2.53],[-40.26,-2.1],[-40.05,-1.73],[-39.75,-1.43],[-39.42,-1.21],[-39.02,-1.06],[-38.6,-0.95],[-38.5,4.34],[-38.8,4.38],[-39.08,4.47],[-39.38,4.61],[-39.63,4.79],[-39.99,5.18],[-40.18,5.52],[-40.32,6.01],[-44.86,6.09],[-44.97,5.73],[-45.14,5.4],[-45.41,5.08],[-45.77,4.82],[-46.07,4.66],[-46.39,4.57],[-46.42,-0.83],[-46.2,-0.87],[-45.95,-0.98],[-45.65,-1.23],[-45.37,-1.49],[-45.17,-1.81],[-45.01,-2.14]],[[-44.95,7.85],[-40.22,7.82],[-40.11,8.22],[-39.96,8.55],[-39.69,8.87],[-39.39,9.15],[-38.91,9.37],[-38.46,9.48],[-38.44,14.53],[-38.75,14.58],[-39.06,14.67],[-39.34,14.81],[-39.57,14.99],[-39.84,15.26],[-40.0,15.47],[-40.15,15.71],[-40.27,16.12],[-44.46,16.17],[-44.57,15.82],[-44.79,15.43],[-45.13,15.05],[-45.52,14.77],[-45.91,14.61],[-46.23,14.58],[-46.35,9.71],[-46.05,9.58],[-45.77,9.43],[-45.52,9.19],[-45.34,9.01],[-45.2,8.77],[-45.07,8.47],[-45.0,8.2]]],"hedges":[[[34.64,-26.1],[37.98,-31.81],[45.0,-44.08],[44.84,16.41]],[[-46.44,-45.46],[-37.65,-30.75],[-34.67,-25.62],[-34.29,18.47],[-46.29,18.47]],[[-48.12,13.98],[-48.78,-49.85]],[[44.82,18.45],[32.97,18.66],[33.05,-23.19]],[[-35.77,-35.35],[-27.44,-50.58],[-3.96,-50.48]],[[1.81,-50.44],[24.08,-49.74],[33.21,-36.53]]],"trees":[[-42.45,-19.53],[-42.6,-8.55],[-42.63,2.24],[-42.11,12.3],[39.2,-20.03],[38.95,-14.11],[39.02,-7.28],[38.99,0.54],[39.06,7.04],[39.05,13.68]]}""")


# ── The bays ───────────────────────────────────────────────────────────────────────────────────────────────────────
def main_bay(u, y0=G1):
    """A bay of the brick storeys: the balcony door on its white panel, hood, iron balcony and the attic window."""
    w = 1.3
    bx("arenisca", u - 1.15, u + 1.15, y0 + 0.02, 8.05, 0, 0.04, ST, "xXZ")
    for a, b in ((-w / 2 - 0.22, -w / 2), (w / 2, w / 2 + 0.22)):
        bx("arenisca", u + a, u + b, y0 + 0.2, y0 + 2.95, 0.04, 0.13, ST * 1.03, "xXZ")
    bx("arenisca", u - w / 2, u + w / 2, y0 + 2.75, y0 + 2.95, 0.04, 0.13, ST * 1.03, "Zy")
    bx("arenisca", u - w / 2 - 0.2, u + w / 2 + 0.2, y0 + 2.95, y0 + 3.2, 0.04, 0.12, ST, "xXZ")
    bx("arenisca", u - w / 2 - 0.42, u + w / 2 + 0.42, y0 + 3.2, y0 + 3.4, 0.04, 0.42, ST * 1.04, "xXZYy")
    shutter(u, w, y0 + 0.2, 2.55, 0.05)
    bx("arenisca", u - w / 2 - 0.35, u + w / 2 + 0.35, y0 - 0.02, y0 + 0.16, 0, 0.62, ST * 1.02, "xXZYy")
    rail(u - w / 2 - 0.3, u + w / 2 + 0.3, y0 + 0.16, 0.58, 0.98, IR, 0.15)
    for s in (-1, 1):
        with at(90 * s, u + s * (w / 2 + 0.3), 0.3):
            rail(-0.28, 0.28, y0 + 0.16, 0, 0.98, IR, 0.16)
    attic(u)


def shutter(u, w, y, h, d):
    if rng.random() < 0.8:
        louvres(u, w, y, h, d, SH * rng.uniform(0.95, 1.1))
    else:
        rect("glass", u - w / 2, u + w / 2, y, y + h, GS, d)
        for x in (u - w / 2 + 0.05, u, u + w / 2 - 0.05):
            bx("madera", x - 0.04, x + 0.04, y, y + h, d, d + 0.05, SH, "xXZ")
        rect("madera", u - w / 2, u + w / 2, y + h * 0.6, y + h * 0.6 + 0.08, SH, d + 0.045)


def attic(u, w=1.3):
    bx("arenisca", u - w / 2 - 0.17, u + w / 2 + 0.17, 8.05, 9.2, 0, 0.07, ST * 1.03, "xXZYy")
    shutter(u, w, 8.22, 0.82, 0.075)


def ground_bay(u, hood=True):
    w, y, h = 0.85, 1.45, 1.35
    bx("arenisca", u - w / 2 - 0.2, u + w / 2 + 0.2, y - 0.18, y + h + 0.2, 0, 0.07, ST * 1.03, "xXZYy")
    rect("glass", u - w / 2, u + w / 2, y, y + h, GS * 0.8, 0.075)
    for k in range(4):
        x = u - w / 2 + w * (k + 0.5) / 4
        bx("hierro", x - 0.02, x + 0.02, y, y + h, 0.1, 0.13, IR, "Z")
    if hood:
        bx("arenisca", u - w / 2 - 0.38, u + w / 2 + 0.38, y + h + 0.34, y + h + 0.5, 0, 0.26, ST * 1.05, "xXZYy")


def gate(u, w=2.5, h=3.15):
    o = op(u, w, 0.0, h, 0.55)
    band("arenisca", o, 0.28, ST * 1.05, 0.05, n=4)
    flat("madera", A.shape(o, 0, 4), SH * 1.05, 0.03)
    for s in (-1, 1):
        rect("glass", *sorted((u + s * 0.25, u + s * (w / 2 - 0.3))), 1.5, 2.45, GS, 0.045)
        rect("madera", *sorted((u + s * 0.25, u + s * (w / 2 - 0.3))), 0.3, 1.2, SH * 0.8, 0.045)
    rect("madera", u - 0.03, u + 0.03, 0, h, SH * 0.6, 0.05)


def garland(u, w, y0=8.12, y1=9.12):
    """A stucco panel with a swag of leaves and fruit between two rosettes."""
    bx("plaster", u - w / 2, u + w / 2, y0, y1, 0, 0.05, PN, "xXZYy")
    n = max(1, int(round(w / 1.1)))
    g = w / n * 0.94
    ym = y1 - 0.24
    for i in range(n):
        c = u + (i - (n - 1) / 2) * g
        t = np.linspace(0, math.pi, 8)
        a = [(c - g / 2 * math.cos(q), ym - 0.40 * math.sin(q)) for q in t]
        b = [(c - g / 2 * 0.92 * math.cos(q), ym - (0.40 + 0.13 + 0.07 * (k % 2)) * math.sin(q) - 0.05) for k, q in enumerate(t)]
        A.strip("plaster", a, b, PN * 0.80, 0.1)
        ring("plaster", c, ym - 0.02, 0.05, 0.13, PN * 0.84, 0.105, 8)
    for i in range(n + 1):
        disc("plaster", u + (i - n / 2) * g, ym, 0.1, PN * 0.86, 0.11, 6)


def niche(u, y0=G1 + 0.55, w=0.95, h=2.2, group=False):
    """A round-headed niche with its marble figure, a blank tablet over it."""
    o = op(u, w, y0, y0 + h, w / 2)
    band("arenisca", o, 0.13, ST * 1.04, 0.05, True, n=4)
    flat("plaster", A.shape(o, 0, 4), PN * 0.62, 0.02)
    bx("marmol", u - w * 0.36, u + w * 0.36, y0, y0 + 0.18, 0, 0.3, MB, "xXZY")
    if group:
        person("marmol", u - 0.27, y0 + 0.18, 0.22, 1.75, MB, 12, arm=1)
        person("marmol", u + 0.3, y0 + 0.18, 0.2, 1.6, MB * 0.97, -20, arm=-1)
    else:
        person("marmol", u, y0 + 0.18, 0.2, h * 0.74, MB, rng.uniform(-20, 20), arm=int(rng.integers(-1, 2)))
        rect("plaster", u - 0.42, u + 0.42, y0 + h + 0.35, y0 + h + 0.72, PN * 1.03, 0.035)


def blank(u):
    bx("arenisca", u - 0.36, u + 0.36, G1 + 0.75, G1 + 3.05, 0, 0.03, ST * 1.03, "xXZYy")


def front(a, b, us, doors=(), infill="blank", low=True, base=0.0, corners=(True, True), infl=None):
    """A front between two plan points: stone ground floor, two brick storeys with their bays, frieze and cornice."""
    L = math.dist(a, b)
    with side(a, b):
        if low:
            rect("arenisca", -L / 2, L / 2, F, G1, ST, 0)
            bx("arenisca", -L / 2, L / 2, F, 0.55, 0, 0.12, ST * 0.93, "xXZY")
            for y in np.arange(0.95, G1 - 0.35, 0.46):          # the channelled courses
                e = [-L / 2]
                for u in sorted(us):
                    k = 1.55 if u in doors else 0.66
                    if u in doors or 1.2 < y < 3.45:
                        e += [u - k, u + k]
                e.append(L / 2)
                for p, q in zip(e[::2], e[1::2]):
                    if q - p > 0.05:
                        rect("arenisca", p, q, y, y + 0.045, ST * 0.72, 0.012)
            for u in us:
                gate(u) if u in doors else ground_bay(u)
        rect("ladrillo", -L / 2, L / 2, G1, E - 0.3, BR, 0)
        bx("arenisca", -L / 2, L / 2, G1 - 0.22, G1 + 0.02, 0, 0.14, ST * 1.05, "xXZYy")
        for u in us:
            main_bay(u)
        u2 = sorted(us)
        mids = [(p + q) / 2 for p, q in zip(u2, u2[1:])]
        for k, (m, p, q) in enumerate(zip(mids, u2, u2[1:])):
            w = q - p - 1.3 - 0.75
            if w > 0.5:
                garland(m, w)
            if q - p > 3.4:
                (niche if infill == "niche" or (infill == "mix" and k % 2 == 1) else blank)(m)
        for s, on in zip((-1, 1), corners):
            e = s * L / 2
            q = u2[0] if s < 0 else u2[-1]
            w = abs(e - q) - 1.3 / 2 - 0.9
            if on and w > 0.5:
                garland((q + s * (0.65 + 0.4) + e - s * 0.35) / 2, w)


def bust(x, y, z, ang=0):
    with at(ang, x, z, y):
        prism("marmol", 0.17, 0.12, 0, 0.14, MB * 0.95, 8)
        A.lat("marmol", [(0.09, 0.14), (0.12, 0.2), (0.33, 0.42), (0.31, 0.55), (0.12, 0.66), (0.1, 0.74)], MB, 8)
        ball("marmol", 0, 0.93, 0.02, 0.17, MB * 1.02, 8, (0.88, 1.2, 1.0))


# ── The house ──────────────────────────────────────────────────────────────────────────────────────────────────────
X0, X1, Z0, Z1 = -25.0, 23.5, -11.7, 18.8                      # the outer sides
XW, XN, XE, ZC, ZN = -14.9, -18.77, 13.5, -0.7, 10.4            # inner sides: west pavilion, its recessed link, east wing; court front


def house():
    n = lambda L, k, m: [-L / 2 + m + (L - 2 * m) * i / (k - 1) for i in range(k)]  # noqa: E731
    us = n(X1 - X0, 10, 2.6)
    front((X1, Z0), (X0, Z0), us, (us[2], us[7]))
    us = n(Z1 - Z0, 7, 2.4)
    front((X0, Z0), (X0, Z1), us, (us[3],))
    front((X1, Z1), (X1, Z0), us, (us[3],))
    front((X0, Z1), (XW, Z1), [-2.2, 2.2], infill="niche")
    front((XE, Z1), (X1, Z1), [-2.2, 2.2], infill="niche")
    # the court front: the statue group on the axis, niches and balconies on both sides
    m = 0.0
    a, b = (XN, ZC), (XE, ZC)
    c = (XN + XE) / 2
    v = [x - c for x in (-16.6, -13.6, -10.4, -6.2, -2.75, 2.75, 6.2, 10.4)]
    L = XE - XN
    with side(a, b):
        rect("arenisca", -L / 2, L / 2, F, G1, ST, 0)
        bx("arenisca", -L / 2, L / 2, F, 0.55, 0, 0.12, ST * 0.93, "xXZY")
        rect("ladrillo", -L / 2, L / 2, G1, E - 0.3, BR, 0)
        bx("arenisca", -L / 2, L / 2, G1 - 0.22, G1 + 0.02, 0, 0.14, ST * 1.05, "xXZYy")
        for u in v:
            main_bay(u)
            if abs(u + c) < 8:
                ground_bay(u)
        for y in np.arange(0.95, G1 - 0.35, 0.46):
            for p, q in ((-9.4, -6.9), (-5.5, -3.45), (-2.05, 2.05), (3.45, 5.5), (6.9, 7.9)):
                rect("arenisca", p - c, q - c, y, y + 0.045, ST * 0.72, 0.012)
        for x in (-8.3, -4.47, 4.47, 8.3):
            niche(x - c)
            garland(x - c, 2.3 if abs(x) > 5 else 1.4)
        niche(-c, G1 + 0.35, 1.7, 3.2, True)
        rect("plaster", -1.15 - c, 1.15 - c, 8.15, 9.05, PN, 0.05)                  # the plaque and its two genii
        for k, y in enumerate((8.72, 8.4)):
            A.letters(("REINANDO CARLOS IV", "ANO DE MDCCCIII")[k], y - 0.1, 0.07, 0.02, IR * 2, "hierro", -c)
        for s in (-1, 1):
            person("marmol", s * 1.45 - c, 8.15, 0.14, 0.95, MB, -s * 20, arm=-s, wings=True)
        # a wall fountain under the group
        bx("arenisca", -0.6 - c, 0.6 - c, 0.55, 2.4, 0.12, 0.3, ST * 1.04, "xXZY")
        A.lat("arenisca", [(0.2, 0), (0.25, 0.7), (0.75, 0.95), (0.8, 1.05), (0.0, 1.02)], ST, 12, -c, 0.75)
    # the inner sides of the wings, over the terraces
    front((XE, Z1), (XE, ZC), [], low=False) if False else None
    for a, b, us in (((XE, ZC), (XE, Z1), (-7.9, -4.2, 0.3, 4.2, 7.9)), ((XW, Z1), (XW, ZN), (-2.1, 2.1)), ((XN, ZN), (XN, ZC), (-3.8, -0.2, 3.4))):
        L = math.dist(a, b)
        with side(a, b):
            rect("plaster", -L / 2, L / 2, F, G1, PN * 0.95, 0)
            rect("ladrillo", -L / 2, L / 2, G1, E - 0.3, BR, 0)
            for u in us:
                w = 1.3
                bx("arenisca", u - 1.15, u + 1.15, G1, 8.05, 0, 0.04, ST, "xXZ")
                shutter(u, w, G1 + 0.05, 2.7, 0.05)
                for s in (-1, 1):
                    bx("arenisca", *sorted((u + s * w / 2, u + s * (w / 2 + 0.22))), G1, G1 + 2.95, 0.04, 0.13, ST * 1.03, "xXZY")
                bx("arenisca", u - w / 2 - 0.42, u + w / 2 + 0.42, G1 + 3.2, G1 + 3.4, 0.04, 0.42, ST * 1.04, "xXZYy")
                attic(u)
            for p, q in zip(us, us[1:]):
                if q - p > 3.4:
                    niche((p + q) / 2, G1 + 0.35)
                    garland((p + q) / 2, q - p - 2.1)
    with side((XW, ZN), (XN, ZN)):
        L = XW - XN
        rect("ladrillo", -L / 2, L / 2, G1, E - 0.3, BR, 0)
        attic(0.0)
    P = [(X0, Z1), (XW, Z1), (XW, ZN), (XN, ZN), (XN, ZC), (XE, ZC), (XE, Z1), (X1, Z1), (X1, Z0), (X0, Z0)]
    mould("arenisca", P, [(0.0, E - 0.38), (0.08, E - 0.36), (0.12, E - 0.24), (0.42, E - 0.1), (0.46, E)], ST * 1.02)
    roofs()


def roofs():
    e, y1, h = 0.46, E + RG, (ZC - Z0) / 2 + 0.46
    zr = (Z0 + ZC) / 2
    xl, xr = (X0 + XW) / 2, (XE + X1) / 2
    xk = (X0 + XN) / 2                                          # ridge of the narrow link
    yk = E + RG * (XN - X0) / (XW - X0)
    q = lambda x, z, y=E: (x, y, z)                             # noqa: E731
    g = SL
    S = lambda P, Q, n, nn, rows=4: slope(P, Q, g, n, nn, "slate", rows, False, 0.05)  # noqa: E731
    S((q(X1 + e, Z0 - e), q(X0 - e, Z0 - e)), (q(xr, zr, y1), q(X0 + h - e, zr, y1)), 9, (0, 1, -1))              # north
    S((q(X0 - e, Z0 - e), q(X0 - e, zr)), (q(X0 + h - e, zr, y1), q(X0 + h - e, zr, y1)), 1, (-1, 1, 0))
    S((q(X1 + e, Z1 + e), q(X1 + e, Z0 - e)), (q(xr, Z1 - 4.5, y1), q(xr, zr, y1)), 7, (1, 1, 0))                 # east wing
    S((q(XE - e, Z1 + e), q(X1 + e, Z1 + e)), (q(xr, Z1 - 4.5, y1), q(xr, Z1 - 4.5, y1)), 2, (0, 1, 1))
    S((q(XE - e, ZC + e), q(XE - e, Z1 + e)), (q(xr, zr, y1), q(xr, Z1 - 4.5, y1)), 6, (-1, 1, 0))
    S((q(XN, ZC + e), q(XE - e, ZC + e)), (q(X0 + h - e, zr, y1), q(xr, zr, y1)), 7, (0, 1, 1))                    # court side of the main block
    S((q(X0 - e, zr), q(X0 - e, ZN)), (q(X0 + h - e, zr, y1), q(xk, ZC, yk)), 1, (-1, 1, 0))
    S((q(X0 - e, ZC - 3), q(X0 - e, ZN + 3)), (q(xk, ZC - 3, yk), q(xk, ZN + 3, yk)), 4, (-1, 1, 0))               # the link
    S((q(XN + e, ZN + 3), q(XN + e, ZC - 3)), (q(xk, ZN + 3, yk), q(xk, ZC - 3, yk)), 4, (1, 1, 0))
    A.hip("slate", [(X0 - e, Z1 + e), (X0 - e, ZN - e), (XW + e, ZN - e), (XW + e, Z1 + e)], E, RG, g) if False else None
    k = (Z1 - ZN) / 2 + e                                        # the west pavilion
    zm = (ZN + Z1) / 2
    a, b = q(X0 - e + k, zm, E + RG * 0.9), q(XW + e - k, zm, E + RG * 0.9)
    S((q(X0 - e, Z1 + e), q(XW + e, Z1 + e)), (a, b), 3, (0, 1, 1))
    S((q(XW + e, ZN - e), q(X0 - e, ZN - e)), (b, a), 3, (0, 1, -1))
    S((q(X0 - e, ZN - e), q(X0 - e, Z1 + e)), (a, a), 1, (-1, 1, 0))
    S((q(XW + e, Z1 + e), q(XW + e, ZN - e)), (b, b), 1, (1, 1, 0))
    ld = np.array((0.52, 0.54, 0.57))
    for p, r in ((q(X0 + h - e, zr, y1), q(xr, zr, y1)), (q(xr, zr, y1), q(xr, Z1 - 4.5, y1)), (a, b), (q(xk, ZC - 1, yk), q(xk, ZN + 1, yk)),
                 (q(X1 + e, Z0 - e), q(xr, zr, y1)), (q(X0 - e, Z0 - e), q(X0 + h - e, zr, y1)), (q(XE - e, Z1 + e), q(xr, Z1 - 4.5, y1)), (q(X1 + e, Z1 + e), q(xr, Z1 - 4.5, y1))):
        limb("lead", p, r, 0.09, 0.09, ld, 4)
    pitch = RG / h
    for x, z, ang in [(v, Z0 - e, 180) for v in (-17.5, -6, 5.5, 16.5)] + [(v, ZC + e, 0) for v in (-6.0, 5.4)] + [(X1 + e, 4.0, 90), (X0 - e, -4.0, -90)]:
        with at(ang, x, z):
            dormer(1.5, pitch)
    for x, z in ((-12, zr - 0.8), (0.8, zr - 0.8), (11, zr + 0.7), (xr - 0.8, 8.0), (xk, 5.0)):      # chimneys
        w, d = 1.3, 0.6
        yb = E + 1.0
        bx("slate", x - w / 2, x + w / 2, yb, y1 + 0.75, z - d / 2, z + d / 2, SL * 0.95, "xXzZ")
        bx("lead", x - w / 2 - 0.1, x + w / 2 + 0.1, y1 + 0.75, y1 + 0.87, z - d / 2 - 0.1, z + d / 2 + 0.1, ld, "xXzZYy")
    # the royal arms over the cornice of the court
    with at(0, 0, ZC + 0.05):
        bx("marmol", -1.6, 1.6, E, E + 0.55, -0.5, 0.3, MB, "xXZYz")
        flat("marmol", [(-0.55, E + 0.7), (0.55, E + 0.7), (0.72, E + 1.3), (0.6, E + 2.0), (-0.6, E + 2.0), (-0.72, E + 1.3)], MB * 1.02, 0.22)
        flat("marmol", [(0.55, E + 0.7), (-0.55, E + 0.7), (-0.72, E + 1.3), (-0.6, E + 2.0), (0.6, E + 2.0), (0.72, E + 1.3)][::-1], MB * 0.9, -0.1)
        ring("marmol", 0, E + 1.38, 0.38, 0.5, MB * 0.82, 0.25, 14)
        disc("marmol", 0, E + 1.38, 0.2, MB * 0.86, 0.26, 10)
        for t in np.linspace(0, 2 * math.pi, 17)[:-1]:                    # the collar and trophies round the shield
            ball("marmol", 0.85 * math.cos(t), E + 1.35 + 0.72 * math.sin(t), 0.12, 0.17, MB * rng.uniform(0.88, 1.03), 6)
        A.lat("marmol", [(0.42, E + 2.05), (0.5, E + 2.2), (0.42, E + 2.3), (0.55, E + 2.55), (0.3, E + 2.8), (0.0, E + 2.85)], MB, 10, 0, 0.05)
        ball("marmol", 0, E + 2.93, 0.05, 0.1, MB, 6)
        for s in (-1, 1):
            person("marmol", s * 1.15, E + 0.55, 0.15, 1.35, MB, -s * 40, "sit", arm=-s, wings=True, robe=False)


def dormer(d, pitch, w=1.2):
    """A lead dormer with a curved roof, its slatted window, d metres in from the eaves."""
    y, h = E + d * pitch - 0.1, 1.0
    n = 6
    t = np.linspace(0, math.pi, n + 1)
    dp = min((h + 0.35) / pitch, 3.1)
    c = np.array((0.40, 0.42, 0.45))
    for s in (-1, 1):
        add("slate", [(s * w / 2, y, -d), (s * w / 2, y + h, -d), (s * w / 2, y + h, -d - dp), (s * w / 2, y, -d - 0.3)], SL * 0.95, (s, 0, 0))
    A.strip("lead", [((w / 2 + 0.12) * math.cos(q), y + h - 0.02 + 0.32 * math.sin(q)) for q in t], [((w / 2) * math.cos(q) * 0.85, y + h + 0.2 * math.sin(q) * 0.8) for q in t], c * 1.1, -d + 0.12)
    for p, q in zip(t, t[1:]):
        a, b = ((w / 2 + 0.12) * math.cos(p), y + h - 0.02 + 0.32 * math.sin(p)), ((w / 2 + 0.12) * math.cos(q), y + h - 0.02 + 0.32 * math.sin(q))
        m = (p + q) / 2
        add("lead", [(a[0], a[1], -d + 0.12), (b[0], b[1], -d + 0.12), (b[0], b[1], -d - dp), (a[0], a[1], -d - dp)], c, (math.cos(m), math.sin(m), 0))
    flat("madera", [(-w / 2, y), (w / 2, y), (w / 2, y + h)] + [(w / 2 * math.cos(q), y + h + 0.2 * math.sin(q)) for q in t[1:-1]] + [(-w / 2, y + h)], SH * 0.8, -d)
    louvres(0, w - 0.3, y + 0.15, h - 0.15, -d + 0.03, SH)


# ── The court ──────────────────────────────────────────────────────────────────────────────────────────────────────
def arcade(P, xf, ang, zfront):
    """A one-storey granite arcade, its terrace with an iron railing between pedestals with busts."""
    z0, z1 = ZC, Z1
    L = z1 - z0
    n = 5
    g = (L - 0.5) / n
    inner = np.array((0.80, 0.77, 0.71))
    with at(ang, xf, (z0 + z1) / 2):
        al = [op(-L / 2 + 0.25 + (i + 0.5) * g, g - 0.85, 0, 3.35, 1.3) for i in range(n)]
        wall("stone", -L / 2, L / 2, F, G1 - 0.25, GN, 0, [(o[0], o[1], F, o[3], o[4]) for o in al], n=6)
        for i, o in enumerate(al):
            recess("stone", o, 0.65, GN * 0.98, inner, 0, pane=False, n=6)
            band("stone", o, 0.16, GN * 1.06, 0.035, n=6)
            recess("plaster", (o[0], o[1] + 0.6, 0, o[3] + 0.1, o[4]), 3.4, inner * 0.92, inner * 0.8, -0.65, n=6, sill=PV * 0.85)
            if i in (1, 3):
                rect("glass", o[0] - 0.5, o[0] + 0.5, 1.3, 2.5, GS * 0.7, -4.0)
            if i == 0 or i == 4:
                rect("madera", o[0] - 0.55, o[0] + 0.55, 0.02, 2.4, SH, -4.0)
        for i in range(n + 1):
            u = -L / 2 + 0.25 + i * g
            bx("stone", u - 0.36, u + 0.36, F, 0.45, 0, 0.07, GN * 0.96, "xXZY")
            bx("stone", u - 0.34, u + 0.34, 1.95, 2.12, 0, 0.06, GN * 1.05, "xXZYy")
            limb("hierro", (u, 3.1, 0.02), (u, 3.1, 0.3), 0.07, 0.1, IR, 6)
        bx("stone", -L / 2, L / 2, G1 - 0.25, G1, -0.3, 0.22, GN * 1.05, "xXZYyz")
        for i in range(n + 1):
            u = -L / 2 + 0.25 + i * g
            bx("stone", u - 0.27, u + 0.27, G1, G1 + 1.12, -0.42, 0.1, GN * 1.04, "xXzZ")
            bx("stone", u - 0.33, u + 0.33, G1 + 1.12, G1 + 1.24, -0.48, 0.16, GN * 1.08, "xXzZYy")
            bust(u, G1 + 1.24, -0.16)
            if i < n:
                rail(u + 0.28, u + g - 0.28, G1 + 0.05, -0.16, 0.98, IR, 0.16)
    x0, x1 = min(p[0] for p in P), max(p[0] for p in P)
    x0, x1 = (xf, XE) if ang < 0 else (XW, xf)
    w = x1 - x0
    with at(0, (x0 + x1) / 2, z1):                                  # its end on the plaza, with a segmental arch and iron gates
        o = op(0, w - 1.7, 0, 3.05, 0.7)
        wall("stone", -w / 2, w / 2, F, G1 - 0.25, GN, 0.02, [(o[0], o[1], F, o[3], o[4])], n=6)
        recess("stone", o, 0.7, GN * 0.96, inner, 0.02, pane=False, n=6)
        recess("plaster", (o[0], o[1] + 0.5, 0, o[3] + 0.1, o[4]), 4.0, inner * 0.9, inner * 0.72, -0.68, n=6, sill=PV * 0.85)
        bx("stone", -w / 2, w / 2, G1 - 0.25, G1, -0.3, 0.22, GN * 1.05, "xXZYyz")
        for s in (-1, 1):
            bx("stone", s * (w / 2 - 0.3) - 0.27, s * (w / 2 - 0.3) + 0.27, G1, G1 + 1.12, -0.42, 0.1, GN * 1.04, "xXzZ")
            bx("stone", s * (w / 2 - 0.3) - 0.33, s * (w / 2 - 0.3) + 0.33, G1 + 1.12, G1 + 1.24, -0.48, 0.16, GN * 1.08, "xXzZYy")
            bust(s * (w / 2 - 0.3), G1 + 1.24, -0.16)
        rail(-w / 2 + 0.58, w / 2 - 0.58, G1 + 0.05, -0.16, 0.98, IR, 0.16)
        for u0, u1 in ((-o[1] / 2, -o[1] / 6), (o[1] / 6, o[1] / 2)):
            rail(u0, u1, 0.1, -0.3, 2.3, IR, 0.17)
    deck("losas", P, G1 - 0.02, PV)


def court():
    a = [(XE, ZC), (8.0, ZC), (8.0, Z1), (XE, Z1)]
    b = [(XW, Z1), (-9.6, Z1), (-9.6, ZC), (XN, ZC), (XN, ZN), (XW, ZN)]
    arcade(a, 8.0, -90, Z1)
    arcade(b, -9.6, 90, Z1)
    deck("losas", [(-9.6, ZC), (8.0, ZC), (8.0, Z1 + 0.5), (-9.6, Z1 + 0.5)], 0.06, PV)
    zr = Z1
    xs = (-9.25, -5.6, -1.9, 1.95, 5.0, 7.65)
    for k, x in enumerate(xs):
        h = 2.35 if k in (2, 3) else 2.1
        bx("stone", x - 0.36, x + 0.36, -0.5, 0.4, zr - 0.36, zr + 0.36, GN * 0.98, "xXzZY")
        bx("stone", x - 0.3, x + 0.3, 0.4, h, zr - 0.3, zr + 0.3, GN * 1.03, "xXzZ")
        bx("stone", x - 0.39, x + 0.39, h, h + 0.17, zr - 0.39, zr + 0.39, GN * 1.08, "xXzZYy")
        bust(x, h + 0.17, zr)
    for k, (p, q) in enumerate(zip(xs, xs[1:])):
        p, q = p + 0.32, q - 0.32
        if k != 2:
            bx("stone", p, q, -0.5, 0.32, zr - 0.2, zr + 0.2, GN, "zZY")
        with at(0, 0, zr):
            rail(p, q, 0.32 if k != 2 else 0.08, 0, 1.75 if k != 2 else 2.1, IR, 0.17, t=0.022)
            rail(p, q, 1.72, 0.0, 0.2, IR, 0.17) if k == 2 else None
            if k == 2:
                m = (p + q) / 2
                A.strip("hierro", [(m + 1.4 * math.cos(t), 2.2 + 0.55 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], [(m + 1.3 * math.cos(t), 2.2 + 0.45 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], IR, 0.02)
                ring("hierro", m, 2.42, 0.1, 0.2, IR * 1.5, 0.02, 10)
            n = int((q - p) / 0.55)
            for i in range(n):
                ring("hierro", p + (i + 0.5) * (q - p) / n, 1.55, 0.09, 0.14, IR, 0.02, 8)


# ── Surroundings ───────────────────────────────────────────────────────────────────────────────────────────────────
def surroundings():
    deck("suelo", DATA["plaza"], 0.02, SD)
    P = [(X0, Z0), (X1, Z0), (X1, Z1), (X0, Z1)]
    for x0, x1, z0, z1 in ((X0 - 1.5, X1 + 1.5, Z0 - 1.5, Z0), (X0 - 1.5, X1 + 1.5, Z1, Z1 + 1.5), (X0 - 1.5, X0, Z0, Z1), (X1, X1 + 1.5, Z0, Z1)):
        bx("losas", x0, x1, -0.4, 0.09, z0, z1, PV * 0.98, "xXzZY")     # the granite kerb round the house
    G = np.array((0.34, 0.45, 0.24))
    BX_ = np.array((0.24, 0.36, 0.18))
    for P in DATA["beds"]:
        c = BX_ * rng.uniform(0.93, 1.07)
        I = grow(P, -0.5)
        mould("jardin", P, [(0, -0.4), (0.03, 0.5), (0, 0.55)], c)
        deck("jardin", P if ring_area(P) > 0 else P[::-1], 0.55, c * 1.1, holes=[I])
        for a, b, L in sides(I):
            with side(b, a):
                rect("jardin", -L / 2, L / 2, 0.0, 0.55, c * 0.8, 0)
        deck("jardin", I, 0.12, G * rng.uniform(0.93, 1.07))
        x, z = np.mean(np.array(P), 0)
        for k in range(7):
            A.clump(x + rng.uniform(-1.6, 1.6), 0.35, z + rng.uniform(-2.0, 2.0), rng.uniform(0.25, 0.4), ((0.72, 0.42, 0.42), (0.78, 0.66, 0.40), (0.36, 0.47, 0.25))[int(rng.integers(3))], k, 4, 0.8)
    for k, (x, z) in enumerate(DATA["trees"]):
        leafy(x, z, 0.1, rng.uniform(13.0, 17.0), rng.uniform(3.8, 4.8), np.array((0.27, 0.38, 0.18)) * rng.uniform(0.88, 1.12), 50 + k, 18)
    for H in DATA["hedges"]:
        for a, b in zip(H[:-1], H[1:]):
            L = math.dist(a, b)
            if L < 0.3:
                continue
            n = max(1, int(L / 6))
            with side(a, b):
                for i in range(n):
                    bx("jardin", -L / 2 + L * i / n, -L / 2 + L * (i + 1) / n, -0.4, 1.25 + rng.uniform(-0.05, 0.05), -0.5, 0.5, BX_ * rng.uniform(0.9, 1.08), "xXzZY")
    for x, z in ((-28.5, 24), (27, 24), (-28.5, -15.5), (27, -15.5)):    # the old lamp posts of the garden
        prism("hierro", 0.2, 0.1, 0, 0.9, IR, 8, x, z)
        limb("hierro", (x, 0.8, z), (x, 3.6, z), 0.07, 0.05, IR, 6)
        bx("hierro", x - 0.55, x + 0.55, 3.15, 3.22, z - 0.03, z + 0.03, IR, "zZYy")
        prism("glass", 0.12, 0.2, 3.65, 4.1, (0.75, 0.74, 0.68), 6, x, z, caps="")
        prism("hierro", 0.24, 0.03, 4.1, 4.35, IR, 6, x, z)


def main():
    house()
    court()
    surroundings()
    save("Q5755509", footprint=grow(DATA["plaza"], 1.0), vary=0.08, freq=0.1)


if __name__ == "__main__":
    main()
