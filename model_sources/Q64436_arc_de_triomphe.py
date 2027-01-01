"""
Arc de Triomphe de l'Étoile (Q64436), Paris — the arch, its sculpture, the Tomb of the Unknown Soldier and the paved
island of the Place Charles-de-Gaulle, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: Jean-François Chalgrin (design 1806, died 1811), finished by Guillaume Abel Blouet (died 1853) in 1836;
sculpture by François Rude (died 1855), Jean-Pierre Cortot (died 1843), Antoine Étex (died 1888), James Pradier (died
1852) and others; the Tomb of the Unknown Soldier 1921, the flame 1923 (Edgar Brandt, died 1960). Public domain.

Measurements (see meta.json for the sources):
- Centre des monuments nationaux: 49.54 × 44.82 × 22.21 m, great arch 29.19 × 14.62 m, transverse arches 18.68 × 8.44 m.
- OpenStreetMap way 226413508 (cadastre outline 47.3 × 24.4 m = the cornice, 1.2 m out) and its building:parts (pillars
  to 32 m, terrace 47 m, raised central part 47–49 m), the pedestals of the groups 226413517–21, the bollards and chains.
- From photographs (±5 %): plinths to 2.2 m, pedestals 6 m, groups to ~17.6 m, imposts of the small arches 13.4–14.5 m,
  the band of keys and cornice 20.2–22.0 m, reliefs 22.9–28.3 m, frieze 31.9–34.1 m, cornice to 36.9 m, attic with its
  30 shields between fluted piers 37.9–44.0 m, top cornice 45.6 m and its line of carved palmettes and heads.
- The figures are stylised: their number and place follow the photographs, not each gesture.

Not modelled: the roundabout, the interiors, the flag that hangs under the arch on some days.
Axes (docs/MODEL_SPEC.md): +Y up, the Champs-Élysées façade faces +Z (heading 115.04°), origin on the ground at the
centre of the arch.

    python model_sources/Q64436_arc_de_triomphe.py   -> models/Q64436/model.glb
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from archkit import *  # noqa: E402,F403

# OpenStreetMap (© OpenStreetMap contributors, ODbL), in model metres: the bollards of the island and the chains
# between them (ways 339874145-48, 699674342-51, 1356427943, 339016604-05, 339016618).
BOLLARDS = "-1.2,-40.9;-1.3,-39.4;-1.8,-53.2;-3.5,-54.8;-3.2,-41.7;-3.2,-40.8;-5.1,-56.2;-5.5,-41.7;-7.6,-56.1;-5.5,-39.3;-9.6,-55.7;-7.6,-38.9;-11.8,-55.2;-9.7,-38.4;-13.9,-54.7;-16.1,-54.1;-11.8,-37.7;-18.2,-53.4;-13.9,-37.0;-20.1,-52.7;-22.2,-51.9;-16.0,-36.1;-24.1,-50.9;-17.9,-35.2;-26.2,-49.9;-27.9,-48.9;-19.8,-34.2;-29.8,-47.8;-21.6,-33.0;-31.6,-46.5;-23.3,-31.9;-33.4,-45.3;-35.2,-43.9;-25.0,-30.5;-36.8,-42.5;-26.6,-29.0;-38.4,-41.1;-39.9,-39.5;-28.2,-27.4;-41.4,-37.9;-29.6,-25.8;-42.9,-36.2;-44.2,-34.6;-31.1,-24.2;-45.5,-32.8;-32.3,-22.5;-46.8,-31.0;-33.5,-20.7;-48.0,-29.2;-49.1,-27.3;-34.5,-18.9;-50.1,-25.5;-35.5,-17.0;-51.0,-23.5;-52.0,-21.5;-36.4,-15.0;-52.8,-19.5;-37.3,-13.0;-53.5,-17.3;-37.8,-10.8;-54.1,-15.2;-54.7,-13.2;-38.4,-8.8;-55.2,-11.0;-38.8,-6.7;-55.5,-9.0;-55.9,-6.8;-39.2,-4.5;-41.5,-4.6;-54.8,-5.1;-53.5,-3.2;-41.6,-2.0;-40.8,-1.9;-41.6,0.9;-40.8,0.9;-53.6,2.3;-54.8,3.9;-41.6,3.7;-39.3,3.7;-56.3,5.8;-55.9,8.2;-38.9,5.8;-55.5,10.3;-38.5,7.9;-55.0,12.4;-38.1,10.1;-54.6,14.6;-54.0,16.6;-37.4,12.3;-53.2,18.7;-36.8,14.2;-52.4,20.8;-51.6,22.8;-36.0,16.2;-50.6,24.9;-35.0,18.2;-49.6,26.8;-34.0,20.0;-48.5,28.7;-47.4,30.5;-32.8,22.0;-46.1,32.4;-31.6,23.7;-44.8,34.0;-43.5,35.8;-30.3,25.4;-42.1,37.5;-28.9,27.0;-40.6,39.1;-39.0,40.6;-27.3,28.6;-37.4,42.1;-25.9,30.0;-35.8,43.4;-24.1,31.4;-34.1,44.8;-32.3,46.1;-22.3,32.7;-30.5,47.4;-20.5,33.9;-28.7,48.5;-26.7,49.6;-18.7,35.0;-24.8,50.6;-16.7,36.0;-22.9,51.5;-20.9,52.3;-14.7,36.9;-18.8,53.1;-12.7,37.6;-16.7,53.8;-10.7,38.3;-14.7,54.5;-12.6,55.1;-8.6,38.9;-10.5,55.5;-6.4,39.4;-6.5,41.8;-8.3,55.8;-6.2,56.2;-4.1,41.0;-4.1,41.8;-4.4,54.6;-3.0,53.3;-2.1,41.0;-2.1,41.9;1.9,42.0;1.9,41.2;2.6,53.3;4.3,54.8;3.9,41.9;3.8,41.1;6.0,56.3;6.1,41.9;8.2,55.9;6.2,39.4;10.3,55.5;8.4,39.0;12.4,55.0;14.4,54.5;10.4,38.6;16.5,53.8;12.4,38.0;18.7,53.1;14.4,37.2;20.7,52.4;22.7,51.5;16.3,36.3;24.6,50.6;18.2,35.4;26.6,49.6;28.5,48.6;20.2,34.4;30.3,47.4;22.0,33.3;32.1,46.2;23.9,32.1;33.9,44.9;35.6,43.6;25.5,30.7;37.2,42.1;27.0,29.3;38.9,40.6;28.6,27.8;40.3,39.1;41.9,37.5;30.1,26.2;43.4,35.9;31.5,24.6;45.9,32.4;32.8,22.9;47.2,30.6;34.0,21.0;48.3,28.9;49.4,26.9;35.2,19.0;50.3,24.9;36.0,17.2;51.3,23.0;36.8,15.2;52.1,21.0;52.9,19.0;37.7,13.2;53.6,16.9;38.4,11.2;54.2,14.9;54.8,12.9;38.9,9.0;55.2,10.9;39.3,7.0;55.7,9.0;56.1,7.3;39.5,4.8;42.1,4.8;56.2,5.6;56.3,3.8;42.1,2.6;41.2,2.2;54.8,2.8;53.3,1.5;41.2,-0.7;42.1,-0.8;53.4,-2.0;54.9,-2.9;56.4,-3.8;42.0,-3.5;39.7,-3.4;56.3,-5.7;56.1,-7.6;39.5,-5.6;55.7,-9.6;39.1,-7.7;55.3,-11.7;54.7,-13.9;38.6,-9.9;54.1,-16.0;38.0,-11.9;53.5,-18.0;37.3,-13.9;52.7,-20.0;51.9,-22.1;36.5,-16.1;51.0,-24.2;35.6,-18.0;50.0,-26.0;49.1,-28.0;34.5,-19.9;48.0,-29.8;33.3,-21.8;46.8,-31.8;32.2,-23.5;45.6,-33.6;44.3,-35.4;30.8,-25.4;42.9,-37.0;29.5,-27.0;41.4,-38.7;29.0,-27.6;39.9,-40.3;28.0,-28.6;38.4,-41.7;36.9,-43.2;25.9,-30.4;35.1,-44.5;24.7,-31.3;33.2,-45.8;23.0,-32.5;31.4,-47.0;21.1,-33.7;29.6,-48.1;27.7,-49.2;19.3,-34.7;25.7,-50.2;17.3,-35.7;23.8,-51.1;21.8,-52.0;15.2,-36.6;19.7,-52.9;13.2,-37.4;17.7,-53.6;11.2,-38.1;15.6,-54.3;13.6,-54.8;9.2,-38.7;7.0,-39.1;7.2,-41.6;7.0,-56.0;4.8,-40.7;4.8,-41.6;5.3,-54.6;3.6,-53.0;2.7,-40.8;2.6,-39.4;0.3,-39.3"
CHAINS = [
    "5.9,3.5;-5.9,3.8",  # way/339016604
    "5.9,11.6;-5.9,11.7",  # way/339016605
    "1.5,4.9;1.6,10.3;-1.0,10.3;-1.0,4.9;1.5,4.9",  # way/339016618
    "-4.1,41.8;-6.5,41.8;-6.4,39.4;-8.6,38.9;-10.7,38.3;-12.7,37.6;-14.7,36.9;-16.7,36.0;-18.7,35.0;-20.5,33.9;-22.3,32.7;-24.1,31.4;-25.9,30.0;-27.3,28.6;-28.9,27.0;-30.3,25.4;-31.6,23.7;-32.8,22.0;-34.0,20.0;-35.0,18.2;-36.0,16.2;-36.8,14.2;-37.4,12.3;-38.1,10.1;-38.5,7.9;-38.9,5.8;-39.3,3.7;-41.6,3.7;-41.6,0.9",  # way/339874145
    "-41.6,-2.0;-41.5,-4.6;-39.2,-4.5;-38.8,-6.7;-38.4,-8.8;-37.8,-10.8;-37.3,-13.0;-36.4,-15.0;-35.5,-17.0;-34.5,-18.9;-33.5,-20.7;-32.3,-22.5;-31.1,-24.2;-29.6,-25.8;-28.2,-27.4;-26.6,-29.0;-25.0,-30.5;-23.3,-31.9;-21.6,-33.0;-19.8,-34.2;-17.9,-35.2;-16.0,-36.1;-13.9,-37.0;-11.8,-37.7;-9.7,-38.4;-7.6,-38.9;-5.5,-39.3;-5.5,-41.7;-3.2,-41.7",  # way/339874146
    "4.8,-41.6;7.2,-41.6;7.0,-39.1;9.2,-38.7;11.2,-38.1;13.2,-37.4;15.2,-36.6;17.3,-35.7;19.3,-34.7;21.1,-33.7;23.0,-32.5;24.7,-31.3;25.9,-30.4;28.0,-28.6;29.0,-27.6;29.5,-27.0;30.8,-25.4;32.2,-23.5;33.3,-21.8;34.5,-19.9;35.6,-18.0;36.5,-16.1;37.3,-13.9;38.0,-11.9;38.6,-9.9;39.1,-7.7;39.5,-5.6;39.7,-3.4;42.0,-3.5;42.1,-0.8",  # way/339874147
    "39.5,4.8;39.3,7.0;38.9,9.0;38.4,11.2;37.7,13.2;36.8,15.2;36.0,17.2;35.2,19.0;34.0,21.0;32.8,22.9;31.5,24.6;30.1,26.2;28.6,27.8;27.0,29.3;25.5,30.7;23.9,32.1;22.0,33.3;20.2,34.4;18.2,35.4;16.3,36.3;14.4,37.2;12.4,38.0;10.4,38.6;8.4,39.0;6.2,39.4",  # way/339874148
    "-1.2,-40.9;-3.2,-40.8",  # way/699674342
    "2.6,-39.4;0.3,-39.3;-1.3,-39.4",  # way/699674343
    "4.8,-40.7;2.7,-40.8",  # way/699674344
    "-40.8,0.9;-40.8,-1.9",  # way/699674345
    "41.2,2.2;41.2,-0.7",  # way/699674346
    "42.1,2.6;42.1,4.8;39.5,4.8",  # way/699674347
    "-2.1,41.9;1.9,42.0",  # way/699674348
    "-4.1,41.0;-2.1,41.0",  # way/699674349
    "3.9,41.9;6.1,41.9;6.2,39.4",  # way/699674350
    "1.9,41.2;3.8,41.1",  # way/699674351
    "-52.4,20.8;-51.6,22.8;-50.6,24.9;-49.6,26.8;-48.5,28.7;-47.4,30.5;-46.1,32.4;-44.8,34.0;-43.5,35.8;-42.1,37.5;-40.6,39.1;-39.0,40.6;-37.4,42.1;-35.8,43.4;-34.1,44.8;-32.3,46.1;-30.5,47.4;-28.7,48.5;-26.7,49.6;-24.8,50.6;-22.9,51.5;-20.9,52.3;-18.8,53.1;-16.7,53.8;-14.7,54.5;-12.6,55.1;-10.5,55.5;-8.3,55.8;-6.2,56.2;-4.4,54.6;-3.0,53.3;2.6,53.3;4.3,54.8;6.0,56.3;8.2,55.9;10.3,55.5;12.4,55.0;14.4,54.5;16.5,53.8;18.7,53.1;20.7,52.4;22.7,51.5;24.6,50.6;26.6,49.6;28.5,48.6;30.3,47.4;32.1,46.2;33.9,44.9;35.6,43.6;37.2,42.1;38.9,40.6;40.3,39.1;41.9,37.5;43.4,35.9;44.7,34.1;45.9,32.4;47.2,30.6;48.3,28.9;49.4,26.9;50.3,24.9;51.3,23.0;52.1,21.0;52.9,19.0;53.6,16.9;54.2,14.9;54.8,12.9;55.2,10.9;55.7,9.0;56.1,7.3;56.2,5.6;56.3,3.8;54.8,2.8;53.3,1.5;53.4,-2.0;54.9,-2.9;56.4,-3.8;56.3,-5.7;56.1,-7.6;55.7,-9.6;55.3,-11.7;54.7,-13.9;54.1,-16.0;53.5,-18.0;52.7,-20.0;51.9,-22.1;51.0,-24.2;50.0,-26.0;49.1,-28.0;48.0,-29.8;46.8,-31.8;45.6,-33.6;44.3,-35.4;42.9,-37.0;41.4,-38.7;39.9,-40.3;38.4,-41.7;36.9,-43.2;35.1,-44.5;33.2,-45.8;31.4,-47.0;29.6,-48.1;27.7,-49.2;25.7,-50.2;23.8,-51.1;21.8,-52.0;19.7,-52.9;17.7,-53.6;15.6,-54.3;13.6,-54.8;11.3,-55.3;9.3,-55.7;7.0,-56.0;5.3,-54.6;3.6,-53.0;-1.8,-53.2;-3.5,-54.8;-5.1,-56.2;-7.6,-56.1;-9.6,-55.7;-11.8,-55.2;-13.9,-54.7;-16.1,-54.1;-18.2,-53.4;-20.1,-52.7;-22.2,-51.9;-24.1,-50.9;-26.2,-49.9;-27.9,-48.9;-29.8,-47.8;-31.6,-46.5;-33.4,-45.3;-35.2,-43.9;-36.8,-42.5;-38.4,-41.1;-39.9,-39.5;-41.4,-37.9;-42.9,-36.2;-44.2,-34.6;-45.5,-32.8;-46.8,-31.0;-48.0,-29.2;-49.1,-27.3;-50.1,-25.5;-51.0,-23.5;-52.0,-21.5;-52.8,-19.5;-53.5,-17.3;-54.1,-15.2;-54.7,-13.2;-55.2,-11.0;-55.5,-9.0;-55.9,-6.8;-54.8,-5.1;-53.5,-3.2;-53.6,2.3;-54.8,3.9;-56.3,5.8;-55.9,8.2;-55.5,10.3;-55.0,12.4;-54.6,14.6;-54.0,16.6;-53.2,18.7;-52.4,20.8",  # way/1356427943
]


ST, SC, GR, IR = "stone", "plaster", "losas", "hierro"
STONE, LIGHT, SHADE, DEEP = (0.80, 0.765, 0.69), (0.845, 0.81, 0.735), (0.70, 0.665, 0.59), (0.60, 0.565, 0.49)
FIG, FIELD = (0.80, 0.755, 0.665), (0.60, 0.56, 0.475)          # sculpture and the ground behind it, darkened by the weather
PAVE, PAVE_L, KERB = (0.56, 0.545, 0.52), (0.64, 0.625, 0.59), (0.70, 0.69, 0.66)
BRONZE = (0.27, 0.235, 0.17)
FOUND = -3.0
W2, D2 = 44.82 / 2, 22.21 / 2
GA, GS, GT = 7.31, 21.88, 29.19                                 # great arch: half span, springing, crown
SA, SS, ST_ = 4.22, 14.46, 18.68
PC = (GA + W2) / 2
R = np.random.default_rng(1836)


def pts(s):
    return [tuple(map(float, p.split(","))) for p in s.split(";")]


def rnd(k=0.02):
    return float(R.uniform(1 - k, 1 + k))


# ── Sculpture ────────────────────────────────────────────────────────────────
def group(kind, cx):
    """One of the four high reliefs on its pedestal, on the wall w = 0."""
    y0 = 6.05
    bx(ST, cx - 4.1, cx + 4.1, FOUND, 5.35, 0, 2.4, STONE, "xXZ")
    bx(ST, cx - 4.35, cx + 4.35, FOUND, 1.0, 0, 2.65, SHADE, "xXZY")
    with at(0, cx):
        bx(ST, -4.35, 4.35, 5.35, 5.7, 0, 2.6, LIGHT, "xXZyY"); bx(ST, -4.2, 4.2, 5.7, y0, 0, 2.45, LIGHT, "xXZY")
        rect(ST, -3.0, 3.0, 1.9, 4.6, LIGHT, 2.44)
        for i, wd in enumerate((4.2, 3.0, 4.6)):
            rect(IR, -wd / 2, wd / 2, 3.75 - 0.75 * i, 3.98 - 0.75 * i, (0.47, 0.44, 0.38), 2.47)
        f = lambda u, y, w, h, **k: figure(SC, u, y, w, h, np.array(FIG) * rnd(0.05), **k)               # noqa: E731
        for i in range(9):                                                # the rock they stand on, the mass of drapery behind
            boulder(SC, -3.4 + 0.85 * i, y0 - 0.15, 0.7 + 0.5 * (i % 2), 0.75, np.array(FIG) * 0.9, i, 6, (1, 0.6, 1))
        for i in range(20):
            a = -2.8 + 0.295 * i
            ball(SC, a, 7.0 + 4.2 * R.random() * (1 - abs(a) / 5), 0.15, 0.8, np.array(FIG) * R.uniform(0.78, 0.92), 6, (0.8, 1.5, 0.45))
        up_ = ((0.24, 0.86, 0.04), (0.25, 1.08, 0.08)); upm = ((-0.24, 0.86, 0.04), (-0.25, 1.08, 0.08))
        out = ((0.27, 0.74, 0.08), (0.45, 0.82, 0.14)); outm = ((-0.27, 0.74, 0.08), (-0.45, 0.82, 0.14))
        st = ((0.17, 0.30, 0.10), (0.27, 0.03, 0.02)); stm = ((-0.17, 0.30, 0.06), (-0.30, 0.03, -0.04))
        if kind == "depart":
            f(0.0, 11.1, 1.0, 5.2, lean=-24, la=up_, ra=outm, ll=st, rl=((-0.2, 0.36, 0.0), (-0.42, 0.2, -0.05)), robe=True, wings=1.05)
            f(0.1, y0, 1.7, 5.7, la=out, ra=upm, ll=st, rl=stm, helmet=True); f(-1.55, y0, 1.6, 5.0, la=out, ll=st, rl=stm)
            f(1.75, y0, 1.4, 5.4, la=((0.18, 0.6, 0.12), (0.05, 0.66, 0.18)), rl=stm, helmet=True, shield=True)
            f(-2.9, y0, 1.1, 4.9, ra=outm, ll=st, helmet=True, robe=True); f(3.0, y0, 0.9, 5.2, robe=True, held="spear"); f(-0.75, y0 + 1.6, 0.7, 5.3, la=up_, helmet=True)
            f(1.0, y0 + 1.9, 0.6, 5.0, helmet=True, held="spear")
        elif kind == "triomphe":
            f(0.1, y0 + 0.4, 1.6, 6.1, ra=((-0.2, 0.62, 0.1), (-0.05, 0.6, 0.17)), robe=True); f(-1.9, y0 + 1.8, 1.3, 5.2, la=((0.22, 0.86, 0.1), (0.4, 1.02, 0.1)), robe=True, wings=0.8)
            f(0.9, 11.7, 0.8, 4.7, lean=34, la=((0.25, 0.86, 0.06), (0.3, 1.0, 0.1)), robe=True, wings=1.1, held="trumpet")
            f(-2.9, y0, 1.6, 3.7, robe=True, la=out, lean=10); f(2.0, y0, 1.5, 4.9, robe=True, ra=outm); f(3.0, y0, 0.9, 5.3, helmet=True, held="flag")
        elif kind == "resistance":
            f(0.1, y0, 1.8, 6.0, la=out, ra=outm, ll=st, rl=stm, held="sword"); f(-0.2, 11.6, 0.9, 5.1, lean=6, la=up_, ra=upm, robe=True, wings=1.1)
            f(-1.7, y0, 1.5, 4.7, robe=True, la=out); f(-2.8, y0, 1.2, 4.9, robe=True, lean=-8); f(1.7, y0, 1.6, 4.2, lean=-24, la=out, ll=st)
            horse(SC, 1.9, y0 + 1.6, 0.6, 2.9, np.array(FIG) * 0.95, rear=0.5); f(2.2, y0 + 3.9, 0.9, 4.3, lean=28, helmet=True, ra=outm)
        else:
            f(0.2, y0, 1.8, 6.0, helmet=True, la=((0.2, 0.64, 0.12), (0.03, 0.56, 0.2)), rl=stm, held="sword"); f(0.0, 11.5, 0.9, 5.2, robe=True, helmet=True, la=up_, wings=0.75, shield=True, held="spear")
            f(-1.9, y0, 1.5, 4.8, robe=True, la=((0.18, 0.6, 0.1), (0.02, 0.6, 0.18))); f(-2.7, y0, 1.7, 2.6, robe=True)
            horse(SC, 2.0, y0, 0.8, 3.0, np.array(FIG) * 0.95, ang=180); f(1.7, y0, 1.7, 4.8, lean=14, la=out, ll=st)


def relief(u0, u1, y0, y1, seed, n):
    """A battle in its double frame."""
    q = np.random.default_rng(seed)
    for g, w, c in ((0.55, 0.16, LIGHT), (0.25, 0.30, STONE)):
        for a in ((u0 - g, u1 + g, y0 - g, y0), (u0 - g, u1 + g, y1, y1 + g), (u0 - g, u0, y0, y1), (u1, u1 + g, y0, y1)):
            bx(ST, a[0], a[1], a[2], a[3], 0, w, c, "xXyYZ")
    rect(SC, u0, u1, y0, y1, FIELD, 0.05)
    bx(SC, u0, u1, y0, y0 + 0.3, 0, 0.5, np.array(FIG) * 0.9, "ZY")
    H = y1 - y0
    for row, (hh, yy, w, m) in enumerate(((0.62, 0.32, 0.1, n - 1), (0.70, 0.02, 0.3, n))):
        for i in range(m):
            u = u0 + 0.45 + (i + 0.5 + q.uniform(-0.2, 0.2)) * (u1 - u0 - 0.9) / m
            h = min(hh * H * q.uniform(0.9, 1.08), H * (0.97 - yy))
            c = np.array(FIG) * q.uniform(0.86, 1.04) * (0.88 if row == 0 else 1)
            if row and i % 4 == 2:
                horse(SC, u, y0 + 0.3, w, h * 0.5, c, 0 if q.random() < 0.5 else 180, q.uniform(0, 0.6)); continue
            s = q.choice((-1, 1)); a = q.uniform(0.5, 1.02)
            arm = ((0.24, 0.5 + 0.38 * a, 0.05), (0.33, 0.45 + 0.62 * a, 0.08))
            figure(SC, u, y0 + 0.28 + yy * H, w, h, c, 0, q.uniform(-14, 14), la=arm if s > 0 else None, ra=((-arm[0][0], *arm[0][1:]), (-arm[1][0], *arm[1][1:])) if s < 0 else None,
                   ll=((0.13, 0.28, 0.06), (0.2, 0.03, 0)), rl=((-0.12, 0.28, 0.02), (-0.19, 0.03, -0.02)), robe=q.random() < 0.3, helmet=q.random() < 0.5,
                   held=[None, "spear", "sword", None, "sword"][q.integers(5)] if row else None, seg=4, flat_z=0.6)


def fame(s, k, ys, r, h):
    """A Fame with her trumpet lying on the back of the arch."""
    a = math.radians(47)
    u, y = s * (r + 1.0) * math.cos(a) * 1.0, ys + (r + 1.0) * math.sin(a)
    figure(SC, u + s * 0.75 * h * 0.42, y - 0.42 * h * 0.75, 0.22, h, FIG, 0, -s * 42, la=((0.2, 0.9, 0.05), (0.1, 1.04, 0.1)) if s < 0 else None,
           ra=((-0.2, 0.9, 0.05), (-0.1, 1.04, 0.1)) if s > 0 else None, robe=True, wings=k, held="trumpet" if s < 0 else None, flat_z=0.5)


def archivolt(o, big):
    t = (0.55, 1.0, 1.3) if big else (0.35, 0.65, 0.85)
    n = 10 if big else 8
    a, b = 0.0, 0
    for t1, w, c in zip(t, (0.12, 0.24, 0.34), (LIGHT, STONE, LIGHT)):
        A, B = shape(o, a, n)[2:], shape(o, t1, n)[2:]
        strip(ST, A, B, c, w)
        for p, q in zip(B, B[1:]):
            m = ((p[0] + q[0]) / 2 - o[0], (p[1] + q[1]) / 2 - (o[3] - o[4]))
            add(ST, [(*p, 0), (*q, 0), (*q, w), (*p, w)], c, (m[0], m[1], 0))
        a = t1
    k = 0.62 if big else 0.42
    slab(ST, [(-k, o[3] - 0.25), (k, o[3] - 0.25), (k * 1.4, o[3] + 1.9 * k / 0.62), (-k * 1.4, o[3] + 1.9 * k / 0.62)], 0, 0.75 if big else 0.5, LIGHT, back=False)
    limb(SC, (0, o[3] + 0.1, 0.7 if big else 0.5), (0, o[3] + 1.6 * k / 0.62, 0.95 if big else 0.62), 0.22 * k / 0.62, 0.42 * k / 0.62, FIG, 6)


def names(u0, u1, y0, y1, cols, seed):
    """Columns of engraved names."""
    q = np.random.default_rng(seed)
    g = (u1 - u0) / cols
    n = int((y1 - y0) / 0.62)
    for i in range(cols):
        for j in range(n):
            wd = g * q.uniform(0.45, 0.8)
            uu, yy = u0 + (i + 0.5) * g, y1 - (j + 0.5) * 0.62
            rect(IR, uu - wd / 2, uu + wd / 2, yy - 0.09, yy + 0.09, np.array(SHADE) * 1.02, 0.025)


# ── The arch ─────────────────────────────────────────────────────────────────
PIERS = [[(s * GA, t * SA), (s * W2, t * SA), (s * W2, t * D2), (s * GA, t * D2)] for s in (-1, 1) for t in (-1, 1)]


def impost(u0, u1, w=0.0, ends=()):
    """The band of keys and the cornice at the springing of the great arch."""
    rect(ST, u0, u1, 20.15, 20.35, LIGHT, w + 0.12)
    fret(ST, u0, u1, 20.4, 0.72, LIGHT, w + 0.1, DEEP)
    for y, h, d, c in ((21.12, 0.4, 0.35, SHADE), (21.45, 0.43, 0.6, LIGHT)):
        cornice(ST, u0, u1, y, h, d, c, w)


def outside():
    big, sm = op(0, 2 * GA, 2.2, GT, GA), op(0, 2 * SA, 2.2, ST_, SA)
    faces = ((0, D2, W2, big, ("triomphe", "depart"), 11), (180, D2, W2, big, ("paix", "resistance"), 21), (90, W2, D2, sm, None, 31), (270, W2, D2, sm, None, 41))
    for ang, d, hw, o, gr, sd in faces:
        with at(ang):
            with at(0, 0, d):
                wall(ST, -hw, hw, 2.2, 31.2, STONE, 0.0, [o], n=10 if gr else 8)
                archivolt(o, bool(gr))
                if gr:
                    for s, g in zip((-1, 1), gr):
                        impost(s * hw if s < 0 else GA, -GA if s < 0 else hw)
                        group(g, s * PC)
                        relief(s * PC - 4.55, s * PC + 4.55, 23.45, 27.9, sd + s, 9)
                        fame(s, 0.9, GS, GA, 5.4)
                else:
                    impost(-hw, hw)
                    relief(-7.7, 7.7, 23.45, 27.9, sd, 15)
                    for s in (-1, 1):
                        cornice(ST, s * hw if s < 0 else SA, -SA if s < 0 else hw, 13.6, 0.85, 0.35, LIGHT)
                        fame(s, 0.7, SS, SA, 4.0)


def inside():
    # plinths and foundations of the four piers
    for P in PIERS:
        mould(ST, P, [(0.45, FOUND), (0.45, 0.6), (0.25, 0.72), (0.25, 1.7), (0.02, 1.95), (0.0, 2.2)], [SHADE, SHADE, STONE, STONE, LIGHT])
    # the great passage: its two walls, opened by the transverse arches, and the vault
    sm = op(0, 2 * SA, 2.2, ST_, SA)
    for s in (-1, 1):
        with side((s * GA, s * D2), (s * GA, -s * D2)):
            wall(ST, -D2, D2, 2.2, GS, STONE, 0.0, [sm], n=8)
            archivolt(sm, False)
            rect(ST, -D2, D2, 20.35, 21.15, DEEP, 0.03); fret(ST, -D2, D2, 20.4, 0.72, LIGHT, 0.08)
            cornice(ST, -D2, D2, 21.15, 0.73, 0.45, LIGHT)
            for a, b in ((-D2 + 0.7, -SA - 1.0), (SA + 1.0, D2 - 0.7)):
                names(a, b, 3.2, 12.6, 3, int(b * 10) + 60); cornice(ST, a - 0.7, b + 0.7, 13.6, 0.85, 0.3, LIGHT)
                rect(SC, a, b, 15.2, 18.6, FIELD, 0.03)
                for i in range(3):
                    figure(SC, a + (i + 0.5) * (b - a) / 3, 15.2, 0.15, 3.1, FIG, 0, R.uniform(-8, 8), robe=i == 1, wings=0.8 if i == 1 else 0, helmet=i != 1, seg=4, flat_z=0.6)
    vault(ST, GA, GS, -D2, D2, LIGHT, 9, 11, 0.32, 0.3, cp=SHADE)
    # the transverse passages through the piers
    for s in (-1, 1):
        L = W2 - GA
        with at(90, s * (GA + W2) / 2):
            for t in (-1, 1):
                with side((t * -SA, t * L / 2), (t * -SA, -t * L / 2)):
                    rect(ST, -L / 2, L / 2, 2.2, SS, STONE); cornice(ST, -L / 2, L / 2, 13.6, 0.85, 0.3, LIGHT)
                    names(-L / 2 + 0.8, L / 2 - 0.8, 3.0, 13.0, 6, 70 + s + 3 * t)
                    if t > 0:                                             # the doors to the stairs
                        rect("madera", -0.9, 0.9, 0.05, 2.9, (0.27, 0.22, 0.16), 0.03)
            vault(ST, SA, SS, -L / 2, L / 2, LIGHT, 7, 9, 0.2, 0.2, cp=SHADE)


def head(u, y, w, r):
    """A palmette with a head: the crest of the attic."""
    P = [(-r, 0), (r, 0), (r * 1.15, 0.75 * r), (r * 0.6, 1.5 * r), (0, 1.85 * r), (-r * 0.6, 1.5 * r), (-r * 1.15, 0.75 * r)]
    slab(SC, [(u + a, y + b) for a, b in P], w - 0.45, w, FIG)
    ball(SC, u, y + 0.8 * r, w, 0.55 * r, LIGHT, 6, (1, 1.15, 0.7))


def upper():
    Q = [(-W2, -D2), (-W2, D2), (W2, D2), (W2, -D2)]
    mould(ST, Q, [(0, 31.2), (0.1, 31.2), (0.1, 31.5), (0.22, 31.62), (0.22, 31.9), (-0.05, 31.9), (-0.05, 34.1), (0.25, 34.1), (0.25, 34.35), (0.5, 34.6), (0.5, 34.8), (0.35, 34.8),
                  (0.35, 35.45), (1.2, 35.5), (1.2, 36.2), (1.42, 36.45), (1.42, 36.7), (0.55, 36.9), (0.12, 36.9), (0.12, 37.9), (-0.1, 38.0), (-0.1, 44.0), (0.2, 44.15), (0.2, 44.5),
                  (0.75, 44.75), (0.75, 45.3), (0.5, 45.45), (0.5, 45.6), (-1.1, 45.6), (-1.1, 45.2)],
          [LIGHT, LIGHT, LIGHT, LIGHT, SHADE, FIELD, SHADE, LIGHT, LIGHT, LIGHT, SHADE, SHADE, SHADE, LIGHT, LIGHT, LIGHT, SHADE, SHADE, STONE, STONE, STONE, LIGHT, LIGHT, SHADE, LIGHT, LIGHT, LIGHT, SHADE, SHADE])
    for ang, d, hw, n, sd in ((0, D2, W2, 10, 1), (180, D2, W2, 10, 2), (90, W2, D2, 5, 3), (270, W2, D2, 5, 4)):
        q = np.random.default_rng(sd)
        with at(ang):
            with at(0, 0, d):
                u = -hw + 0.4                                              # the great frieze
                while u < hw - 0.3:
                    h = q.uniform(1.75, 2.0)
                    if q.random() < 0.1 and u < hw - 2:
                        horse(SC, u + 0.6, 31.95, 0.05, 1.25, np.array(FIG) * q.uniform(0.9, 1.02), 0, 0, 4); u += 1.5; continue
                    c = np.array(FIG) * q.uniform(0.88, 1.05)
                    limb(SC, (u - 0.12, 31.93, 0), (u, 31.95 + 0.5 * h, 0.05), 0.11 * h, 0.09 * h, c * 0.95, 4); limb(SC, (u, 31.95 + 0.5 * h, 0.05), (u + 0.03, 31.95 + 0.8 * h, 0.05), 0.08 * h, 0.12 * h, c, 4)
                    ball(SC, u + 0.03, 31.95 + 0.92 * h, 0.07, 0.075 * h, c, 4)
                    if q.random() < 0.5:
                        limb(SC, (u + 0.1, 31.95 + 0.72 * h, 0.1), (u + 0.4, 31.95 + q.uniform(0.6, 1.0) * h, 0.14), 0.05, 0.04, c, 3)
                    u += q.uniform(0.62, 0.86)
                m = int(2 * hw / 0.95)                                     # modillions under the cornice
                for i in range(m):
                    x = -hw + (i + 0.5) * 2 * hw / m
                    bx(ST, x - 0.2, x + 0.2, 35.0, 35.49, 0.3, 1.08, LIGHT, "xXZy")
                m = int(2 * hw / 3.0)                                      # lion heads on the gutter
                for i in range(m + 1):
                    ball(SC, -hw + 0.4 + i * (2 * hw - 0.8) / m, 36.75, 1.25, 0.3, FIG, 6)
                g = 2 * hw / n                                             # shields and fluted piers of the attic
                for i in range(n):
                    x = -hw + (i + 0.5) * g
                    for a in ((x - g / 2 + 0.7, x + g / 2 - 0.7, 38.35, 38.6), (x - g / 2 + 0.7, x + g / 2 - 0.7, 43.35, 43.6), (x - g / 2 + 0.7, x - g / 2 + 0.9, 38.6, 43.35), (x + g / 2 - 0.9, x + g / 2 - 0.7, 38.6, 43.35)):
                        rect(ST, *a, LIGHT, 0.0)
                    lat_ = [(1.12, 0.0), (1.12, 0.16), (0.9, 0.3), (0.72, 0.34), (0.0, 0.52)]
                    mm = lathe(lat_, LIGHT, 14).R(math.pi / 2, 0, 0); mm.T(x, 41.2, -0.1); mesh(SC, mm)
                    for k in (-1, 1):
                        rect(IR, x - 0.5, x + 0.5, 41.2 + 0.32 * k - 0.07, 41.2 + 0.32 * k + 0.07, DEEP, 0.36)
                for i in range(n + 1):
                    x = min(max(-hw + i * g, -hw + 0.45), hw - 0.45)
                    bx(ST, x - 0.45, x + 0.45, 38.0, 44.0, -0.1, 0.12, STONE, "xXZ")
                    for a in ((x - 0.28, x - 0.18), (x + 0.18, x + 0.28)):
                        rect(IR, a[0], a[1], 38.6, 43.3, SHADE, 0.13)
                    limb(SC, (x, 38.8, 0.14), (x, 42.4, 0.14), 0.07, 0.11, LIGHT, 4); bx(SC, x - 0.3, x + 0.3, 42.0, 42.2, 0.1, 0.28, LIGHT, "xXZyY")
                    if i == 0 or (ang in (90, 270) and i in (0, n)):
                        continue
                m = int(2 * hw / 1.95)
                for i in range(m + 1):
                    head(-hw + i * 2 * hw / m, 45.6, 0.45, 0.42)
                rect(ST, -hw + 1.1, hw - 1.1, 45.2, 45.6, SHADE, -1.12)
                # the steel pickets of the terrace, behind the crest
                k = int((2 * hw - 2.4) / 0.42)
                for i in range(k):
                    x = -hw + 1.2 + i * (2 * hw - 2.4) / (k - 1)
                    rect(IR, x - 0.035, x + 0.035, 45.2, 47.35, (0.42, 0.43, 0.43), -1.25)
                    with at(180):
                        rect(IR, -x - 0.035, -x + 0.035, 45.2, 47.35, (0.42, 0.43, 0.43), 1.25)
    T = [(-W2 + 1.1, -D2 + 1.1), (-W2 + 1.1, D2 - 1.1), (W2 - 1.1, D2 - 1.1), (W2 - 1.1, -D2 + 1.1)]
    deck(GR, T, 45.2, (0.70, 0.685, 0.645))
    for x in np.arange(-W2 + 3.2, W2 - 2, 3.4):
        bx(GR, x - 0.06, x + 0.06, 45.2, 45.215, -D2 + 1.1, D2 - 1.1, DEEP, "Y")
    H = [(11.24, -6.78), (11.25, -4.46), (8.63, -4.47), (8.63, 4.43), (11.13, 4.44), (11.13, 6.75), (-11.42, 6.69), (-11.42, 4.29), (-8.9, 4.3), (-8.9, -4.7), (-11.28, -4.7), (-11.28, -6.84)]
    mould(ST, H, [(0, 45.2), (0, 47.5), (0.2, 47.6), (0.2, 47.9)], [STONE, LIGHT, LIGHT], top=(0.72, 0.705, 0.665))
    for r0, y0, r1, y1, c in ((6.4, 47.9, 6.4, 48.7, LIGHT), (6.4, 48.7, 0.0, 49.54, (0.68, 0.70, 0.72))):
        lat(ST if r1 else IR, [(r0, y0), (r1, y1)], c, 28)
    for s in (-1, 1):
        for k in range(7):
            z = 6.9 + 0.32 * (7 - k)
            bx(GR, -1.6, 1.6, 45.2, 45.2 + 0.38 * (k + 1), *sorted((s * z, s * (z - 0.32))), STONE, "xXzZY")


# ── Under the arch and the island ────────────────────────────────────────────
def post(x, z, h=0.8, r=0.17):
    lat(IR, [(r, 0.03), (r * 0.85, 0.12), (r * 0.7, 0.55 * h), (r * 0.95, 0.62 * h), (r * 0.6, 0.72 * h), (0, h)], BRONZE, 6, x, z)


def chain(p, q, y=0.6):
    a, b = np.array((p[0], y, p[1])), np.array((q[0], y, q[1]))
    L = float(np.linalg.norm(b - a))
    if L > 0.05:
        m = (a + b) / 2 - (0, min(0.22, 0.12 * L), 0)
        limb(IR, a, m, 0.035, 0.035, BRONZE, 3); limb(IR, m, b, 0.035, 0.035, BRONZE, 3)


def ground():
    r = 57.4
    ringp = lambda q, n=96: [(q * math.cos(2 * math.pi * k / n), q * math.sin(2 * math.pi * k / n)) for k in range(n)]     # noqa: E731
    stairs = [(26.68, 29.23, 6.1, 13.3, 1), (26.83, 29.4, -4.3, -11.5, -1)]
    deck(GR, ringp(44.8), 0.04, PAVE_L, [[(a, min(c, d)), (b, min(c, d)), (b, max(c, d)), (a, max(c, d))] for a, b, c, d, _ in stairs])
    loop(GR, ringp(44.8), 0.04, ringp(r - 0.4), 0.04, PAVE, "up"); loop(GR, ringp(r - 0.4), 0.06, ringp(r), 0.06, KERB, "up"); loop(GR, ringp(r), -4.0, ringp(r), 0.06, KERB, "out")
    for q in (44.8, 50.5):
        loop(GR, ringp(q - 0.25), 0.055, ringp(q + 0.25), 0.055, np.array(PAVE) * 0.8, "up")
    deck(GR, [(-W2 - 3, -D2 - 4.4), (W2 + 3, -D2 - 4.4), (W2 + 3, D2 + 4.4), (-W2 - 3, D2 + 4.4)], 0.06, (0.68, 0.665, 0.625))
    for a, b, zt, zb, s in stairs:
        lo, hi = min(zt, zb), max(zt, zb)
        pit(ST, a, b, lo, hi, -3.8, 0.04, SHADE, GR, (0.2, 0.2, 0.2))
        for k in range(14):
            z = zt + s * k * 0.47
            bx(GR, a, b, -3.8, -0.25 * (k + 1), *sorted((z, z + s * 0.47)), (0.55, 0.54, 0.51), "Y" + ("Z" if s > 0 else "z"))
        for x0, x1, z0, z1 in ((a - 0.32, a, lo, hi), (b, b + 0.32, lo, hi), (a - 0.32, b + 0.32, *((hi, hi + 0.32) if s > 0 else (lo - 0.32, lo)))):
            bx(ST, x0, x1, 0, 1.0, z0, z1, STONE); bx(ST, x0 - 0.05, x1 + 0.05, 1.0, 1.12, z0 - 0.05, z1 + 0.05, LIGHT, "xXzZYy")
    for x, z in pts(BOLLARDS):
        lat(ST, [(0.24, 0.0), (0.22, 0.75), (0.13, 0.9), (0.0, 0.94)], LIGHT, 6, x, z)
    for s in CHAINS[3:]:
        P = pts(s)
        for p, q in zip(P, P[1:]):
            chain(p, q)
    # the tomb, the flame and the bronze posts round them
    bx(GR, -0.5, 1.02, 0.05, 0.14, 6.2, 9.6, (0.30, 0.30, 0.31), "xXzZY")
    for k, wd in enumerate((0.9, 0.7, 1.0, 0.9, 0.5)):
        bx("gilt", 0.26 - wd / 2, 0.26 + wd / 2, 0.14, 0.15, 7.2 + 0.32 * k, 7.32 + 0.32 * k, (0.66, 0.53, 0.26), "Y")
    lat(IR, [(0.62, 0.05), (0.62, 0.12), (0.3, 0.16)], BRONZE, 14, 0.2, 5.55)
    for k in range(10):
        with at(36 * k, 0.2, 5.55):
            add("gilt", [(-0.07, 0.15, 0.1), (0.07, 0.15, 0.1), (0, 0.17, 0.58)], (0.55, 0.43, 0.2), (0, 1, 0))
    lat("gilt", [(0.05, 0.15), (0.16, 0.35), (0.09, 0.65), (0.0, 1.0)], (1.0, 0.62, 0.18), 6, 0.2, 5.55)
    E = [(1.55, 4.88), (1.57, 10.33), (-1.02, 10.33), (-1.03, 4.88)]
    P = [tuple(np.array(a) + (np.array(b) - np.array(a)) * k / n) for a, b in zip(E, E[1:] + E[:1]) for n in [max(1, round(math.dist(a, b) / 1.35))] for k in range(n)]
    for p, q in zip(P, P[1:] + P[:1]):
        post(*p, 0.7, 0.12); chain(p, q, 0.45)
    for z in (3.62, 11.65):
        Q = [(-5.9 + 11.8 * k / 8, z) for k in range(9)]
        for p, q in zip(Q, Q[1:] + [None]):
            post(*p)
            if q:
                chain(p, q)


def main():
    outside(); inside(); upper(); ground()
    save("Q64436", footprint=[(58.4 * math.cos(2 * math.pi * k / 32), 58.4 * math.sin(2 * math.pi * k / 32)) for k in range(32)], vary=0.12, freq=0.07, join={"madera": IR, "gilt": IR})


if __name__ == "__main__":
    main()
