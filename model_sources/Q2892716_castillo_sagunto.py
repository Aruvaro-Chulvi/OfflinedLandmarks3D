"""
Castillo y teatro romano de Sagunto (Q2892716) — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The fortress of Saguntum: almost a kilometre of walls along the hill, Iberian, Roman, Moorish and modern, in seven wards round the Roman forum, with
the Roman theatre on the slope towards the town.

Plan: OpenStreetMap ways. Heights: IGN lidar. Axes: +Z north (the town), +X west.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import spainkit as K  # noqa: E402

Q = "Q2892716"
K.meta(Q, "Castillo y teatro romano de Sagunto", 39.6758333, -0.2775, 0, "https://www.openstreetmap.org/?mlat=39.67583&mlon=-0.27750", [("Giorgio Grassi", None), ("Manuel Portaceli", None)], 1993,
       [("OpenStreetMap walls, ruins and way of the theatre (© OpenStreetMap contributors, ODbL)", "https://www.openstreetmap.org/?mlat=39.67583&mlon=-0.27750"), ("IGN orthophoto and lidar (PNOA, CC BY 4.0 scne.es)", "https://pnoa.ign.es/"),
        ("Castillo de Sagunto — Wikipedia (es)", "https://es.wikipedia.org/wiki/Castillo_de_Sagunto")],
       "Built by code (model_sources, tools/archkit.py, tools/spainkit.py) with AI assistance.", keep=True, ground_at=[0, 0],
       status="protected", note="The castle is ancient; the stage of the theatre was rebuilt in 1993. Permanently placed on a public way (Spain, art. 35.2 LPI).")
if "--meta" in sys.argv:
    sys.exit()
K.site(Q)
ST, LT = np.array((0.74, 0.61, 0.46)), np.array((0.83, 0.72, 0.56))
RED, MA = np.array((0.68, 0.51, 0.38)), np.array((0.85, 0.79, 0.69))
M, MER = "mamposteria", (1.1, 1.2, 0.9)
WN = [(-20.9, 26.2), (5.7, 14.0), (44.0, 24.8), (81.5, 42.0), (89, 60), (114.3, 70), (137.2, 76.5), (146.4, 75.6), (144.6, 64.2), (172.9, 54.9), (210.7, 62.2), (214.2, 74.2), (227.3, 66.3), (242.3, 79.2), (248.8, 68.9), (276.3, 89.8), (294.6, 109.5), (306.8, 115.9), (319.8, 107.3), (330.8, 81.9), (362.4, 84.4),
      (388.6, 91.5), (394.4, 83.8), (446.6, 105.9), (467.4, 124.0), (478.7, 141.1), (495.3, 153.6), (520.4, 148.0), (531.5, 139.8), (533.0, 127.9), (519.8, 112.0), (491.1, 99.3), (470.7, 76.7), (459.4, 83.6), (403.4, 59.5), (384.6, 38.7), (379.6, 16.5), (335.7, 17.3), (324.4, -9.3), (317.4, -41.3), (286.8, -42.2),
      (255.3, -33.0), (234.6, -34.1), (230.2, -40.2), (182.5, -47.4), (105.9, -28.3), (87.6, -33.4), (59.5, -25.9), (33.9, -27.1), (29.8, -39.6), (15.4, -42.8), (-23.9, -24.7)]
K.curtain(WN[::-1], h=5.5, th=1.5, c=ST, mat=M, merl=MER, walk=1.0, step=10, worn=0.15)
EA = [(-23.9, -24.7), (-40, -28), (-44, -49), (-69, -43), (-126, -28), (-131.4, -11.2), (-125.7, 9.7), (-160, 24), (-194.2, 48.6), (-214.2, 86.1), (-205.8, 99.9), (-203.7, 93.9), (-171.1, 102.9), (-173.7, 111.2), (-142, 112), (-124.5, 99.8), (-102.2, 72.4), (-79.6, 65.8), (-82.4, 49.4), (-55.2, 46.8), (-41.8, 36.4), (-20.9, 26.2)]
K.curtain(EA[::-1], h=5.5, th=1.5, c=ST, mat=M, merl=MER, walk=1.0, step=10, worn=0.15)
K.curtain([(-45, 48), (-41, 78), (-41, 105), (-79, 160), (-122, 99)], h=4.5, th=1.3, c=ST, mat=M, merl=None, walk=0, step=10, worn=0.4)
# cross walls between the wards
for P, h in (([(-131.4, -11.2), (-119.4, -0.3), (-104.4, 47.7), (-99.1, 70.7)], 6.0), ([(83.1, 17.1), (81.5, 42.0)], 5), ([(45.0, 20.1), (83.1, 17.1)], 5), ([(83.1, 17.1), (97.7, -14.8), (86.6, -33.2)], 5.5), ([(45.2, 8.6), (42.8, -26.5)], 4.5), ([(326.6, 90.6), (308.5, 64.6), (298.1, 59.5), (289.8, 43.4), (292.0, 28.4), (335, 17.3)], 5.0),
             ([(381.0, 31.9), (357.2, 40.5), (314.3, 36.4)], 3.5), ([(398.5, 65.2), (390.0, 82.2), (372.3, 77.8)], 3.5), ([(-23.9, -24.7), (-33, -2), (-28.5, 10.4), (-20.9, 26.2)], 4.5)):
    K.curtain(P, h=h, th=1.2, c=ST, mat=M, merl=MER if h > 4 else None, walk=0.8 if h > 4 else 0, step=9, worn=0.25)
for x, z, r in ((-214, 88, 3.6), (-173, 107, 3.4), (-126, 99, 3.2), (-131, -11, 3.4), (-41, -48, 3.2), (137, 77, 3.2), (212, 68, 3.2), (307, 116, 3.6), (390, 91, 3.2), (495, 153, 3.6), (532, 133, 3.6), (460, 83, 3.2), (380, 17, 3.4), (318, -41, 3.4), (255, -33, 3.0), (182, -47, 3.2), (106, -28, 3.0), (31, -40, 3.0), (78, 40, 3.2)):
    K.tower(K.turned(x, z, r, r, 12), K.gy(x, z) + 9.0, LT, M, merl=MER)
# the Almenara gate, two towers
for x, z in ((-106.5, 50.5), (-110.5, 34.5)):
    K.tower(K.turned(x, z, 2.8, 2.8, -15), K.gy(x, z) + 9.5, LT, M, merl=MER)
# San Pedro tower, on the top, and the buildings
K.tower(K.turned(20, -32, 4.4, 4.4, 0), K.gy(20, -32) + 11, LT, M, merl=MER, wins=[(s, 0, K.gy(20, -32) + 7, 1.0, 1.8, "round") for s in range(4)])
kw = dict(c=LT, mat=M, tc=LT * 1.06, quoin=False)
for R, h, roof in (([(109.5, -21.6), (149.3, -33.8), (147.4, -38.6), (105.9, -28.3)], 5.0, 1.4), ([(-42.5, -23.6), (-40.8, -15.9), (-54.2, -13.0), (-55.9, -20.7)], 5.5, 1.6), ([(-50.6, -10.8), (-40.8, -15.9), (-37.5, -2.4), (-46.9, -0.3)], 5.5, 1.6), ([(90.4, 68.5), (136.7, 68), (136.5, 58.6), (114.8, 59.5), (88.5, 61)], 5.0, 0),
                   ([(-131.2, 21.9), (-129.9, 25.5), (-143.7, 30.9), (-147.2, 22.3), (-134.5, 18.5)], 4.5, 1.2)):
    g = max(K.gy(*p) for p in R)
    K.block(R, g + h, [K.row(g + 1.6, 1.0, 1.7, 4.5)], roof=roof, **kw)
# the Roman forum: terrace, foundations and column stumps
FO = [(-96.5, 52.0), (-65.0, 47.8), (-69.7, 11.5), (-67.6, -8.2), (-69.2, -15.5), (-99.4, -9.4), (-97.3, 4.4), (-101.9, 5.2), (-101.6, 12.1)]
K.curtain(FO + FO[:1], h=1.0, th=0.9, c=MA, mat="sillares", merl=None, walk=0, worn=0.2, step=6)
for a, b in (((-96, 30), (-68, 26)), ((-96, 22), (-69, 18)), ((-90, 44), (-88, 30)), ((-76, 42), (-78, 27)), ((-97, 10), (-69, 6))):
    K.curtain([a, b], h=1.0, th=0.8, c=MA, mat="sillares", merl=None, walk=0, worn=0.2, step=5)
for i in range(7):
    x, z = -92 + 3.8 * i, 16.5 - 0.55 * i
    A.prism("marmol", 0.42, 0.38, K.gy(x, z) - 0.3, K.gy(x, z) + (3.6, 1.4, 4.2, 0.9, 2.6, 3.8, 1.2)[i], MA, 10, x, z)
# ── The Roman theatre ─────────────────────────────────────────────────────────
CX, CZ = 41.0, 118.0
AX = np.array((-0.34, -0.94))                                  # towards the top of the seats
ang0 = np.degrees(np.arctan2(AX[0], AX[1]))
g0 = K.gy(41, 114) + 0.6
TH = np.radians(ang0 + np.linspace(-90, 90, 25))
pt = lambda r, t: (CX + r * np.sin(t), CZ + r * np.cos(t))
NR, R0, DR = 15, 12.5, 1.95
yt = lambda i: g0 + 1.33 * i
for i in range(NR):
    r0, r1, y = R0 + DR * i, R0 + DR * (i + 1), yt(i)
    wid = i in (5, 10)
    for j, (a, b) in enumerate(zip(TH, TH[1:])):
        c = (MA if i < 11 else LT) * (0.97 if (i + j) % 2 else 1.0) * (0.86 if j % 6 == 0 and not wid else 1)
        p, q, s, t = pt(r0, a), pt(r0, b), pt(r1, b), pt(r1, a)
        A.up("losas", [(p[0], y, p[1]), (q[0], y, q[1]), (s[0], y, s[1]), (t[0], y, t[1])], c)
        A.add("sillares", [(p[0], y - 1.33, p[1]), (q[0], y - 1.33, q[1]), (q[0], y, q[1]), (p[0], y, p[1])], c * 0.9, (CX - p[0], 0, CZ - p[1]))
RO = R0 + DR * NR
ytop = yt(NR - 1)
for a, b in zip(TH, TH[1:]):                                   # the outer wall with its arcade
    p, q = pt(RO, a), pt(RO, b)
    L = np.hypot(q[0] - p[0], q[1] - p[1])
    g = min(K.gy(*p), K.gy(*q)) - 1.5
    with A.side(q, p):
        A.rect(M, -L / 2, L / 2, g, ytop + 1.6, LT)
        A.rect(M, -L / 2, L / 2, ytop - 0.2, ytop + 1.6, LT, 0.0)
    with A.side(p, q):
        A.rect(M, -L / 2, L / 2, ytop, ytop + 1.6, LT, 0.0)
OR = [pt(R0, t) for t in TH]
A.deck("losas", OR, g0 - 1.3, MA)
d = np.array((AX[1], -AX[0]))                                  # along the stage
for s in (-1, 1):                                              # the ends of the seats
    for i in range(NR):
        r0, r1, y = R0 + DR * i, R0 + DR * (i + 1), yt(i)
        a, b = np.array((CX, CZ)) + d * s * r0, np.array((CX, CZ)) + d * s * r1
        g = min(K.gy(*a), K.gy(*b)) - 2
        A.add("sillares", [(a[0], g, a[1]), (b[0], g, b[1]), (b[0], y, b[1]), (a[0], y, a[1])], LT, (-AX[0], 0, -AX[1]))
# the stage house, a plain brick volume
o = np.array((CX, CZ))
SB = [tuple(o - AX * u + d * v) for u, v in ((8, -27), (8, 27), (22, 27), (22, -27))]
gs = min(K.gy(*p) for p in SB)
K.block(SB, gs + 23, [K.row(gs + 2.5, 1.6, 3.2, 6.5), K.row(gs + 11, 1.2, 2.2, 6.5)], c=RED, mat="ladrillo", tc=MA, roof=0, quoin=False, plinth=0)
A.deck("losas", [tuple(o - AX * u + d * v) for u, v in ((1.5, -25), (1.5, 25), (8, 25), (8, -25))], g0 - 0.2, MA * 0.95)
with A.side(SB[1], SB[0]) if True else None:
    for i in range(9):
        u = -20 + 5 * i
        A.column("marmol", u, 1.2, g0 - 0.2, g0 + 6.5, 0.42, MA * 1.05, "corinthian", 8)
    A.bx("sillares", -21, 21, g0 + 6.5, g0 + 7.4, 0.2, 2.0, MA, "xXzZYy")
A.save(Q, footprint=[(-218, 88), (-196, 45), (-134, 8), (-135, -14), (-128, -32), (-42, -53), (10, -47), (40, -32), (90, -38), (186, -52), (230, -45), (290, -47), (322, -46), (338, 12), (384, 12), (408, 56), (462, 78), (474, 72), (538, 125), (530, 146), (494, 158), (440, 108), (396, 90), (336, 88), (308, 121), (274, 94), (214, 79),
                          (136, 82), (86, 64), (84, 120), (62, 160), (2, 130), (0, 96), (30, 70), (78, 60), (78, 46), (4, 20), (-38, 42), (-38, 106), (-79, 165), (-124, 104), (-175, 116), (-206, 104)])
