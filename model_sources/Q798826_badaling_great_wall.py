"""
Badaling Great Wall (Q798826), Yanqing, Beijing — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The monument: the Ming Great Wall at Badaling, built from 1505 (18th year of Hongzhi) to guard the approach to the
Juyong Pass; the pass fortress (guancheng) has an east gate inscribed «居庸外镇» (1539) and a west gate inscribed
«北门锁钥» (1582). Restored and opened to visitors in 1957, the first section of the Great Wall to be opened.
Anonymous Ming military builders, public domain.

What is modelled (about 2.4 km of wall): the south branch from the pass up to the Seventh South Tower and the
north branch from the pass up to the Eighth North Tower (Beibalou, the highest point of the visitor section, ~865 m
in SRTM); their 15 two-storey hollow watchtowers (dilou / ditai) at their OpenStreetMap positions; the pass fortress with its walls, its paved square and its two gate platforms with their
arched passages cut through and their
  tablets; the halls round the square, grey-tiled, the flagpole and the old cannon, trees and visitors.
- The wall: dressed granite at the foot, brick, a string course, merlons with sloping caps and loopholes outside, a plain
  parapet inside, steps and iron handrails where it is steep, stone spouts; arched doors and windows in the towers.
- Not modelled: the shops outside the pass, museum, cable car and funicular stations, the station and the town; the
  characters of the tablets are only suggested; the woods (meta.json "surround": scrub and small trees); the wall
beyond the Eighth North Tower (down the ridge to the Twelfth) and beyond the Seventh South Tower; the two detached
beacon platforms (Yurong and Pinghu dun).

Measurements (see meta.json for the sources):
- Wall line: OpenStreetMap ways 52440889 (south branch), 89351141, 89351170, 1250479561, 84335809 (north branch up
  to the Eighth North Tower) and 185535001 (the walls of the pass fortress). Towers: their OSM outlines (8–10 m square; OSM height 11 m). Gates: OSM ways 89369816 («北门锁钥»,
  the west gate, where the wall from both branches meets) and 1248733427 («居庸外镇», the east gate); the fortress
  way 1248733426 (origin at its centroid).
- Ground: terrain.json (AWS Terrain Tiles / SRTM, tools/terrain.py) sampled along the wall line every 3 m, on the
  line and 4 m to each side. y = 0 is the ground at the origin (656.8 m in this terrain).
- Section (zh.wikipedia): wall on average a little over 7 m high (up to 14 m), 6.5 m wide at the base and a
  little over 5 m at the top; outer crenellated parapet (duoqiang, with crenels), inner low parapet (yuqiang).
  Here: walkway 6.0 m above the smoothed ground of the line (at least 2 m above the ground on either side, at least
  4.5 m above the line), outer parapet 1.1 m solid + 0.8 m merlons (top ≈ 7.9 m), inner parapet 1.0 m, base
  6.5 m, top 5.9 m (batter), walkway 5.0 m between the parapets, stepped (1.2 m treads) where steeper than 12 %;
  granite courses at the foot (about 2 m), grey brick above.
- Towers: plan from OSM; storey of the walkway, upper storey 4.0 m with arrow windows, cornice and crenellated
  parapet: about 11–12 m above the ground (OSM height 11 m). Gate platforms: 8 m high, arch 4.6 m wide and 6 m to
  the crown, crenellated parapet (photos on Wikimedia Commons, people for scale, ±15 %).

Axes (docs/MODEL_SPEC.md): +Y up; +Z faces 210° (south-west, down the south branch: the front view looks
north-east over the pass fortress at the north branch climbing to the Eighth North Tower, the classic view of
Badaling; a wall has no façade, and with this heading the rows of the ground check run across both branches);
origin on the ground at the centroid of the pass fortress (OSM way 1248733426).

    python model_sources/Q798826_badaling_great_wall.py   -> models/Q798826/model.glb (+ triangles, footprint in meta.json)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import archkit as A  # noqa: E402
import chinakit as C  # noqa: E402

import ottokit as O  # noqa: E402
from archkit import at, bx  # noqa: E402
import osm  # noqa: E402
from meshkit import Mesh  # noqa: E402
from review_ground import load_terrain  # noqa: E402

QID = "Q798826"
ROOT = Path(__file__).resolve().parent.parent


LAT0, LON0, HEADING = 40.354262, 116.006939, 210.0
FR = osm.Frame(LAT0, LON0, HEADING)

# ── Section of the wall (m) ──────────────────────────────────────────────────
STEP = 3.0             # stations along the wall
WALK_H = 6.0           # walkway above the smoothed ground of the line
HB, HT = 3.25, 2.95    # half width at the foot / at the top (batter)
PO, PI = 2.45, -2.55   # inner faces of the outer and inner parapets (walkway 5.0 m)
PAR_O, PAR_I = 1.1, 1.0
MER_H, MER_L, MER_D, MER_PITCH = 0.8, 1.5, 0.5, 2.0
GRAN = 2.0             # granite courses
FOUND = 4.0            # foundations below the lowest ground at the station
TREAD = 1.2

# ── OpenStreetMap geometry (lat, lon) — © OpenStreetMap contributors, ODbL ─────────────────
WALL_WAYS = {
    52440889: [(40.3464936, 116.0045034), (40.3465873, 116.0046015), (40.3467724, 116.0045614), (40.3469510, 116.0045082), (40.3470410, 116.0044749), (40.3471730, 116.0044217), (40.3475017, 116.0042637), (40.3476503, 116.0042073), (40.3478516, 116.0042045), (40.3479963, 116.0041988), (40.3480588, 116.0041825), (40.3481141, 116.0041465), (40.3482025, 116.0040640), (40.3482675, 116.0039738), (40.3483563, 116.0039068), (40.3484344, 116.0038518), (40.3485674, 116.0037810), (40.3486610, 116.0037158), (40.3487794, 116.0036290), (40.3488169, 116.0035514), (40.3488366, 116.0034968), (40.3488785, 116.0034167), (40.3489290, 116.0033269), (40.3489893, 116.0032471), (40.3490270, 116.0032198), (40.3490957, 116.0032060), (40.3492594, 116.0031768), (40.3493558, 116.0031862), (40.3494435, 116.0031947), (40.3495331, 116.0032157), (40.3496297, 116.0031902), (40.3498326, 116.0031128), (40.3503438, 116.0029640), (40.3504854, 116.0029745), (40.3505787, 116.0030315), (40.3505989, 116.0031321), (40.3506043, 116.0031495), (40.3506605, 116.0033336), (40.3508131, 116.0035398), (40.3508745, 116.0036150), (40.3509536, 116.0038786), (40.3509630, 116.0039305), (40.3509578, 116.0039933), (40.3508931, 116.0041756), (40.3508004, 116.0043594), (40.3507546, 116.0044741), (40.3506768, 116.0047353), (40.3506691, 116.0048504), (40.3506721, 116.0049441), (40.3506996, 116.0050225), (40.3507599, 116.0050620), (40.3507923, 116.0051012), (40.3508348, 116.0052920), (40.3508491, 116.0053561), (40.3508751, 116.0055337), (40.3509304, 116.0056463), (40.3509767, 116.0056936), (40.3510466, 116.0057149), (40.3510944, 116.0057320), (40.3511329, 116.0057675), (40.3512063, 116.0058823), (40.3512293, 116.0059063), (40.3512686, 116.0059358), (40.3513533, 116.0060010), (40.3514523, 116.0060571), (40.3515941, 116.0061190), (40.3516415, 116.0061322), (40.3516953, 116.0061187), (40.3517900, 116.0060656), (40.3518489, 116.0060270), (40.3519533, 116.0059857), (40.3520587, 116.0059745), (40.3521232, 116.0059912), (40.3522118, 116.0061248), (40.3522483, 116.0062014), (40.3523045, 116.0062588), (40.3523396, 116.0062890), (40.3524064, 116.0063151), (40.3525304, 116.0063129), (40.3526215, 116.0062939), (40.3527129, 116.0062431), (40.3532292, 116.0060199), (40.3534283, 116.0059941), (40.3536330, 116.0060014), (40.3537175, 116.0060242), (40.3538756, 116.0061235), (40.3539459, 116.0061968), (40.3539639, 116.0062120), (40.3540663, 116.0062981), (40.3541235, 116.0063619), (40.3541984, 116.0064242), (40.3542565, 116.0064518), (40.3543490, 116.0064822), (40.3544198, 116.0065054)],
    89351141: [(40.3544198, 116.0065054), (40.3544620, 116.0065300), (40.3545403, 116.0065885), (40.3545975, 116.0066486), (40.3546511, 116.0067109), (40.3547638, 116.0068221), (40.3547801, 116.0068569), (40.3548005, 116.0069002), (40.3548479, 116.0070258), (40.3549625, 116.0073318), (40.3550072, 116.0074452), (40.3550768, 116.0075233), (40.3551672, 116.0076723), (40.3552228, 116.0077762), (40.3552675, 116.0078851), (40.3553233, 116.0079730), (40.3553807, 116.0080555), (40.3553952, 116.0080976), (40.3554044, 116.0081258), (40.3554116, 116.0081478), (40.3554237, 116.0082038), (40.3554367, 116.0083535), (40.3554620, 116.0084910), (40.3554885, 116.0086586), (40.3555168, 116.0087872), (40.3555344, 116.0088732), (40.3555665, 116.0089607), (40.3556021, 116.0090289), (40.3556354, 116.0090963), (40.3556676, 116.0091639), (40.3557278, 116.0092459), (40.3557901, 116.0093424), (40.3558477, 116.0094483), (40.3558601, 116.0094743), (40.3559262, 116.0096122), (40.3559669, 116.0096807), (40.3559969, 116.0097488), (40.3560303, 116.0098437), (40.3560425, 116.0099259), (40.3560510, 116.0100023), (40.3560594, 116.0100913), (40.3560690, 116.0101510), (40.3560782, 116.0102404), (40.3561338, 116.0104351), (40.3561696, 116.0105216), (40.3562110, 116.0106131), (40.3562373, 116.0106786), (40.3562572, 116.0107280), (40.3562939, 116.0108182), (40.3563112, 116.0108745), (40.3563166, 116.0109146), (40.3563179, 116.0110004), (40.3563179, 116.0110690), (40.3563156, 116.0111189), (40.3563118, 116.0111791), (40.3562981, 116.0113074), (40.3562907, 116.0114040), (40.3562890, 116.0114556), (40.3562960, 116.0115032), (40.3563577, 116.0115691), (40.3564343, 116.0115785), (40.3564494, 116.0116599), (40.3564520, 116.0117085), (40.3565013, 116.0117897), (40.3565713, 116.0118407), (40.3565883, 116.0118443), (40.3566142, 116.0118921), (40.3566296, 116.0119183), (40.3566531, 116.0119476), (40.3566791, 116.0119928), (40.3566897, 116.0120344), (40.3566934, 116.0120488), (40.3567672, 116.0121501), (40.3568216, 116.0122404), (40.3569234, 116.0123587), (40.3569864, 116.0124518), (40.3571122, 116.0126060), (40.3571871, 116.0127210), (40.3572419, 116.0127997), (40.3572935, 116.0128812), (40.3573420, 116.0129925), (40.3573869, 116.0130946), (40.3574779, 116.0132266), (40.3575380, 116.0133166), (40.3575742, 116.0133883), (40.3576419, 116.0135096), (40.3577330, 116.0136150), (40.3577678, 116.0136505), (40.3578141, 116.0136974), (40.3578609, 116.0137394), (40.3580112, 116.0138143), (40.3580883, 116.0138148), (40.3581262, 116.0138010), (40.3581671, 116.0137826), (40.3582335, 116.0137763), (40.3583116, 116.0137802), (40.3584109, 116.0137851), (40.3584959, 116.0137944), (40.3585709, 116.0137864), (40.3586642, 116.0137480), (40.3587443, 116.0137086), (40.3588365, 116.0136567), (40.3589669, 116.0135848), (40.3590056, 116.0135685), (40.3590391, 116.0135613), (40.3590684, 116.0135636), (40.3590911, 116.0135719), (40.3591375, 116.0135971), (40.3592075, 116.0136361), (40.3592670, 116.0136564), (40.3593202, 116.0136613), (40.3594473, 116.0136645), (40.3594942, 116.0136657), (40.3596035, 116.0136407)],
    89351170: [(40.3596035, 116.0136407), (40.3596613, 116.0136359), (40.3598780, 116.0134558), (40.3599442, 116.0134140), (40.3599645, 116.0134083), (40.3599896, 116.0134045), (40.3600236, 116.0134059), (40.3600543, 116.0134067), (40.3600829, 116.0134059), (40.3601753, 116.0134740), (40.3602194, 116.0135136), (40.3602413, 116.0135629), (40.3602434, 116.0136342), (40.3602335, 116.0137413)],
    1250479561: [(40.3602539, 116.0138185), (40.3602572, 116.0138669), (40.3602717, 116.0139611)],
    84335809: [(40.3602717, 116.0139611), (40.3602828, 116.0140307), (40.3602869, 116.0140511), (40.3603334, 116.0142806), (40.3604026, 116.0145400), (40.3604369, 116.0146102), (40.3604506, 116.0146551), (40.3604570, 116.0147011), (40.3604756, 116.0149043), (40.3604791, 116.0150490), (40.3604718, 116.0151764), (40.3604876, 116.0153247), (40.3605069, 116.0154157), (40.3605388, 116.0154933), (40.3606223, 116.0155569), (40.3606595, 116.0155904), (40.3607014, 116.0156386), (40.3607465, 116.0157335), (40.3607927, 116.0157928), (40.3608343, 116.0158611), (40.3608982, 116.0159127)],
    185535001: [(40.3547801, 116.0068569), (40.3547596, 116.0068924), (40.3547141, 116.0070818), (40.3545949, 116.0075784), (40.3545493, 116.0075598), (40.3542401, 116.0074338), (40.3538704, 116.0072689), (40.3537875, 116.0072319), (40.3538033, 116.0070905), (40.3538095, 116.0070355), (40.3539283, 116.0062939)],
}
TOWER_WAYS = {
    "S7": (1248982622, [(40.3466098, 116.0045362), (40.3465408, 116.0044969), (40.3465108, 116.0045875), (40.3465799, 116.0046268), (40.3466098, 116.0045362)]),
    "S6": (1248982621, [(40.3478703, 116.0041492), (40.3477827, 116.0041555), (40.3477867, 116.0042490), (40.3478742, 116.0042427), (40.3478703, 116.0041492)]),
    "S5": (1248982620, [(40.3489216, 116.0031988), (40.3488685, 116.0032783), (40.3489152, 116.0033320), (40.3489683, 116.0032524), (40.3489216, 116.0031988)]),
    "S4": (1248982619, [(40.3506076, 116.0029270), (40.3505267, 116.0029410), (40.3505389, 116.0030625), (40.3506198, 116.0030485), (40.3506076, 116.0029270)]),
    "S3": (1248982618, [(40.3521398, 116.0059978), (40.3520824, 116.0059412), (40.3520368, 116.0060207), (40.3520942, 116.0060774), (40.3521398, 116.0059978)]),
    "S2": (1248982617, [(40.3533256, 116.0059416), (40.3532607, 116.0059522), (40.3532698, 116.0060476), (40.3533347, 116.0060370), (40.3533256, 116.0059416)]),
    "S1": (1248982616, [(40.3540620, 116.0062061), (40.3539854, 116.0061450), (40.3539426, 116.0062374), (40.3540192, 116.0062984), (40.3540620, 116.0062061)]),
    "N1": (89351131, [(40.3548430, 116.0068692), (40.3548005, 116.0069002), (40.3547718, 116.0069211), (40.3547596, 116.0068924), (40.3547379, 116.0068411), (40.3547638, 116.0068221), (40.3548091, 116.0067892), (40.3548196, 116.0068139), (40.3548430, 116.0068692)]),
    "N2": (89351184, [(40.3554168, 116.0080151), (40.3553964, 116.0079836), (40.3553616, 116.0079301), (40.3553233, 116.0079730), (40.3552989, 116.0080003), (40.3553242, 116.0080392), (40.3553541, 116.0080853), (40.3553807, 116.0080555), (40.3554168, 116.0080151)]),
    "N3": (89351166, [(40.3558765, 116.0094184), (40.3558477, 116.0094483), (40.3558167, 116.0094804), (40.3557968, 116.0094472), (40.3557554, 116.0093784), (40.3557901, 116.0093424), (40.3558152, 116.0093164), (40.3558541, 116.0093811), (40.3558765, 116.0094184)]),
    "N4": (1250479562, [(40.3565273, 116.0117547), (40.3564862, 116.0118099), (40.3564301, 116.0117379), (40.3564712, 116.0116827), (40.3565273, 116.0117547)]),
    "N5": (1250479563, [(40.3580843, 116.0137612), (40.3580900, 116.0138541), (40.3580126, 116.0138623), (40.3580069, 116.0137694), (40.3580843, 116.0137612)]),
    "N6": (725267259, [(40.3596000, 116.0136022), (40.3596035, 116.0136407), (40.3596086, 116.0136965), (40.3594986, 116.0137138), (40.3594942, 116.0136657), (40.3594900, 116.0136195), (40.3595696, 116.0136070), (40.3596000, 116.0136022)]),
    "N7": (672695442, [(40.3602167, 116.0135523), (40.3602292, 116.0135330), (40.3602443, 116.0135095), (40.3602325, 116.0134964), (40.3602008, 116.0134613), (40.3601890, 116.0134812), (40.3601732, 116.0135081), (40.3602167, 116.0135523)]),
    "N8": (1250479564, [(40.3609608, 116.0159885), (40.3609823, 116.0159145), (40.3609084, 116.0158776), (40.3608982, 116.0159127), (40.3608869, 116.0159516), (40.3609608, 116.0159885)]),
    "GATE_W": (89369816, [(40.3544242, 116.0064566), (40.3544198, 116.0065054), (40.3544101, 116.0066118), (40.3543073, 116.0065956), (40.3542443, 116.0065858), (40.3542565, 116.0064518), (40.3542585, 116.0064305), (40.3542974, 116.0064367), (40.3543280, 116.0064415), (40.3544242, 116.0064566)]),
    "GATE_E": (1248733427, [(40.3543418, 116.0073960), (40.3541904, 116.0073632), (40.3541775, 116.0074659), (40.3542728, 116.0074866), (40.3543289, 116.0074987), (40.3543418, 116.0073960)]),
    "FORT": (1248733426, [(40.3539283, 116.0062939), (40.3538095, 116.0070355), (40.3538033, 116.0070905), (40.3537875, 116.0072319), (40.3545949, 116.0075784), (40.3547596, 116.0068924), (40.3547801, 116.0068569), (40.3547638, 116.0068221), (40.3546511, 116.0067109), (40.3545403, 116.0065885), (40.3544620, 116.0065300), (40.3544198, 116.0065054), (40.3543490, 116.0064822), (40.3542565, 116.0064518), (40.3541984, 116.0064242), (40.3541235, 116.0063619), (40.3540663, 116.0062981), (40.3539639, 116.0062120), (40.3539283, 116.0062939)]),
}

# ── Terrain ──────────────────────────────────────────────────────────────────
_T, _AT = load_terrain(ROOT / "models" / QID)
G0 = float(_AT(0.0, 0.0))


def ground(x, z):
    """Ground (y) at model points x, z."""
    x = np.asarray(x, float); z = np.asarray(z, float)
    c, s = math.cos(FR.h), math.sin(FR.h)
    e, n = -x * c + z * s, x * s + z * c
    return _AT(e, n) - G0


def to_xz(ll):
    return np.array([FR.xz(*FR.en(a, b)) for a, b in ll])



def smooth(a, sig):
    if sig <= 0:
        return a.copy()
    k = int(3 * sig) + 1
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sig) ** 2); w /= w.sum()
    p = np.concatenate([np.full(k, a[0]), a, np.full(k, a[-1])])
    return np.convolve(p, w, mode="valid")


def resample(P, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(2, int(round(d[-1] / step)) + 1)
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])], 1), s


def oriented(m, hint):
    """Flip the triangles whose normal points against hint (per-triangle (k,3) or one vector)."""
    a, b, c = m.v[m.f[:, 0]], m.v[m.f[:, 1]], m.v[m.f[:, 2]]
    n = np.cross(b - a, c - a)
    h = np.broadcast_to(np.asarray(hint, float), n.shape)
    bad = np.einsum("ij,ij->i", n, h) < 0
    m.f[bad] = m.f[bad][:, ::-1]
    return m


def chain(ids):
    pts = []
    for wid in ids:
        rev = wid < 0
        Q = to_xz(WALL_WAYS[abs(wid)])
        if rev:
            Q = Q[::-1]
        if pts and np.linalg.norm(pts[-1] - Q[0]) < 0.5:
            Q = Q[1:]
        pts += list(Q)
    P = np.array(pts)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 0.3]
    return P[keep]


def rect_of(name):
    _, ll = TOWER_WAYS[name]
    EN = [FR.en(a, b) for a, b in ll]
    ce, cn = osm.centroid(EN)
    L, W, bearing = osm.min_rect(EN)
    cx, cz = FR.xz(ce, cn)
    b = math.radians(bearing)
    dx, dz = FR.xz(math.sin(b), math.cos(b))          # long-side direction in model axes (linear part)
    ox, oz = FR.xz(0, 0)
    dx, dz = dx - ox, dz - oz
    return np.array([cx, cz]), L, W, np.array([dx, dz]) / math.hypot(dx, dz)


class Wall:
    """A wall along a polyline of model points, crenellations on the LEFT of the direction of travel in
    east/north terms (the outer side)."""

    def __init__(self, P, name):
        self.name = name
        S, s = resample(P, STEP)
        self.P, self.s = S, s
        T = np.gradient(S, axis=0)
        T = np.stack([smooth(T[:, 0], 1.0), smooth(T[:, 1], 1.0)], 1)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        self.T = T
        # left of travel in east/north = (-tn, te); the model x/z map is a reflection, so in model axes it is (tz, -tx)
        self.N = np.stack([T[:, 1], -T[:, 0]], 1)
        self.N = self._left_check()
        g_c = ground(S[:, 0], S[:, 1])
        g_l = ground(*(S + 4 * self.N).T)
        g_r = ground(*(S - 4 * self.N).T)
        self.gc, self.gl, self.gr = g_c, g_l, g_r
        w = smooth(g_c, 2.0) + WALK_H
        w = np.maximum.reduce([w, np.maximum(g_l, g_r) + 2.0, g_c + 4.5])
        w = smooth(w, 1.0)
        w = np.maximum(w, g_c + 4.5)
        self.w = w
        self.yb = np.minimum.reduce([g_c, g_l, g_r]) - FOUND
        self.gside_o = np.minimum(g_l, g_c)
        self.gside_i = np.minimum(g_r, g_c)

    def _left_check(self):
        # check with a known pair: the model's left of travel must be the left in east/north
        c, s = math.cos(FR.h), math.sin(FR.h)
        def en(x, z):
            return -x * c + z * s, x * s + z * c
        t = self.T[len(self.T) // 2]; nrm = np.stack([self.T[:, 1], -self.T[:, 0]], 1)[len(self.T) // 2]
        te, tn = en(*t); ne, nn = en(*nrm)
        cross = te * nn - tn * ne          # > 0: nrm is to the left of t in east/north
        N = np.stack([self.T[:, 1], -self.T[:, 0]], 1)
        return N if cross > 0 else -N

    # a strip between two lines across the wall: offsets oa/ob (along N) and heights ya/yb at every station
    def strip(self, oa, ya, ob, yb, col, hint_side, rng_=None):
        P, N = self.P, self.N
        n = len(P)
        oa = np.broadcast_to(oa, (n,)); ob = np.broadcast_to(ob, (n,))
        A = np.stack([P[:, 0] + N[:, 0] * oa, ya, P[:, 1] + N[:, 1] * oa], 1)
        B = np.stack([P[:, 0] + N[:, 0] * ob, yb, P[:, 1] + N[:, 1] * ob], 1)
        v = np.vstack([A, B])
        i = np.arange(n - 1)
        f = np.vstack([np.stack([i, i + 1, n + i + 1], 1), np.stack([i, n + i + 1, n + i], 1)])
        m = Mesh(v, f, col)
        if hint_side in ("up", "down"):
            hint = np.array([0, 1 if hint_side == "up" else -1, 0])
        else:
            sgn = 1 if hint_side == "out" else -1
            H = np.stack([N[:, 0], np.zeros(n), N[:, 1]], 1) * sgn
            hint = np.vstack([H[:-1], H[:-1]])
        return oriented(m, hint)

    def sub(self, a, b):
        import copy
        w = copy.copy(self)
        for k in ("P", "T", "N", "w", "yb", "gside_o", "gside_i", "gc", "gl", "gr"):
            setattr(w, k, getattr(self, k)[a:b])
        w.s = self.s[a:b] - self.s[a]
        return w

    def pieces(self, skip, cut, seed):
        """The wall in runs of stations outside the gate platforms (cut), each closed at its ends."""
        keep = np.array([not cut(p) for p in self.P])
        ms, i, n = [], 0, len(keep)
        while i < n:
            if keep[i]:
                j = i
                while j + 1 < n and keep[j + 1]:
                    j += 1
                if j > i:                # one station more at each cut end: the wall runs into the platform
                    a0 = i - 1 if i > 0 else i
                    b0 = j + 2 if j + 1 < n else j + 1
                    ms += self.sub(a0, b0).body(skip, seed + 20 * len(ms))
                i = j + 1
            else:
                i += 1
        return ms

    def at_s(self, s):
        """Position, normal, tangent at arc length s (linear)."""
        f = np.clip(s / STEP, 0, len(self.P) - 1.0001)
        i = int(f); t = f - i
        P = self.P[i] * (1 - t) + self.P[i + 1] * t
        N = self.N[i] * (1 - t) + self.N[i + 1] * t; N /= np.linalg.norm(N)
        T = self.T[i] * (1 - t) + self.T[i + 1] * t; T /= np.linalg.norm(T)
        return P, N, T, i, t

    def walk_at(self, s):
        f = np.clip(s / STEP, 0, len(self.P) - 1.0001)
        i = int(f); t = f - i
        return self.w[i] * (1 - t) + self.w[i + 1] * t

    def walkway(self):
        """Walkway surface: a slope where gentle, 1.2 m treads with risers where steep."""
        prof = []                    # (s, y)
        n = len(self.P)
        for i in range(n - 1):
            s0, s1 = self.s[i], self.s[i + 1]
            y0, y1 = self.w[i], self.w[i + 1]
            if abs(y1 - y0) / (s1 - s0) > 0.12:
                k = max(2, int(round((s1 - s0) / TREAD)))
                for j in range(k):
                    a, b = s0 + (s1 - s0) * j / k, s0 + (s1 - s0) * (j + 1) / k
                    y = y0 + (y1 - y0) * (j + 0.5) / k
                    prof += [(a, y), (b, y)]
            else:
                prof += [(s0, y0), (s1, y1)]
        V, F, H = [], [], []
        for (sa, ya), (sb, yb_) in zip(prof[:-1], prof[1:]):
            if abs(sb - sa) < 1e-6 and abs(yb_ - ya) < 1e-4:
                continue
            Pa, Na, Ta, *_ = self.at_s(sa)
            Pb, Nb, Tb, *_ = self.at_s(sb)
            o = len(V)
            V += [(Pa[0] + Na[0] * PO, ya, Pa[1] + Na[1] * PO), (Pa[0] + Na[0] * PI, ya, Pa[1] + Na[1] * PI),
                  (Pb[0] + Nb[0] * PI, yb_, Pb[1] + Nb[1] * PI), (Pb[0] + Nb[0] * PO, yb_, Pb[1] + Nb[1] * PO)]
            F += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
            if sb - sa > 1e-6:
                h = (0, 1, 0)
            else:                    # riser: faces down the slope
                sg = -1 if yb_ > ya else 1
                h = (Ta[0] * sg, 0, Ta[1] * sg)
            H += [h, h]
        m = Mesh(V, F, PAVE)
        return oriented(m, np.array(H, float))


BR, BR_D, GRAN_C = np.array((0.57, 0.54, 0.49)), np.array((0.50, 0.475, 0.43)), np.array((0.66, 0.63, 0.57))
PAVE, CAPC, TABLET, SQUARE = np.array((0.52, 0.50, 0.465)), np.array((0.63, 0.60, 0.55)), np.array((0.82, 0.80, 0.74)), np.array((0.60, 0.585, 0.55))
BRK, IRON = "ladrillo", np.array((0.30, 0.22, 0.17))


class Line(Wall):
    """The wall as it is built: battered faces of brick on dressed granite, a string course at the walkway, a battlemented parapet
    on the outer side and a plain one inside, treads where it is steep, iron handrails, stone spouts."""

    def body(self, skip, seed=0):
        w, yb, n = self.w, self.yb, len(self.P)
        bo, bi = np.minimum(self.gside_o + GRAN, w - 0.8), np.minimum(self.gside_i + GRAN, w - 0.8)
        def off(y):
            return HB + (HT - HB) * np.clip((y - yb) / np.maximum(w - yb, 1e-3), 0, 1)
        put = lambda mat, *a: A.mesh(mat, self.strip(*a))                                # noqa: E731
        for s, side_, b, par in ((1, "out", bo, PAR_O), (-1, "in", bi, PAR_I)):
            back = "in" if s > 0 else "out"
            put("sillares", s * off(yb), yb, s * off(b), b, GRAN_C, side_)
            put(BRK, s * off(b), b, s * off(w - 0.3), w - 0.3, BR, side_)
            put("sillares", s * off(w - 0.3), w - 0.3, s * (HT + 0.14), w - 0.18, CAPC, "down")            # the string course
            put("sillares", s * (HT + 0.14), w - 0.18, s * (HT + 0.14), w - 0.02, CAPC, side_)
            put("sillares", s * (HT + 0.14), w - 0.02, s * HT, w + 0.06, CAPC * 1.05, "up")
            put(BRK, s * HT, w + 0.06, s * HT, w + par, BR, side_)
            k = PO if s > 0 else -PI
            put("sillares" if s < 0 else BRK, s * HT, w + par, s * k, w + par, CAPC, "up")
            put(BRK, s * k, w + par, s * k, w - 0.6, BR_D, back)
        for k, sg in ((0, -1), (n - 1, 1)):                                                # the closed ends
            p, nn, t = self.P[k], self.N[k], self.T[k]
            A.add(BRK, [(p[0] + nn[0] * o, y, p[1] + nn[1] * o) for o, y in ((HB, yb[k]), (HT, w[k] + PAR_O), (-HT, w[k] + PAR_I), (-HB, yb[k]))], BR, (t[0] * sg, 0, t[1] * sg))
        m = self.walkway(); A.mesh("losas", Mesh(m.v, m.f, PAVE))
        self.crest(skip); self.rails(skip)
        return []

    def frame(self, s):
        P, N, T, i, t = self.at_s(s)
        return at(-math.degrees(math.atan2(T[1], T[0])), P[0], P[1]), 1 if N[1] * T[0] - N[0] * T[1] > 0 else -1, P, i

    def crest(self, skip):
        """Merlons with their sloping caps, a loophole in each; stone spouts on the inner side."""
        s, k = 1.0, 0
        while s < self.s[-1] - 1.0:
            f, sg, P, i = self.frame(s)
            if not skip(P):
                y = self.walk_at(s)
                sl = abs(self.w[min(i + 1, len(self.w) - 1)] - self.w[i]) / STEP
                y0, y1 = y + PAR_O - 0.05 - sl * MER_L * 0.5, y + PAR_O + MER_H
                a, b = sorted((sg * PO, sg * HT))
                with f:
                    bx(BRK, -MER_L / 2, MER_L / 2, y0, y1, a, b, BR * 1.03, "xXzZ")
                    for q, c in ((a, 0.95), (b, 1.08)):
                        A.add("sillares", [(-MER_L / 2, y1, q), (MER_L / 2, y1, q), (MER_L / 2, y1 + 0.16, (a + b) / 2), (-MER_L / 2, y1 + 0.16, (a + b) / 2)], CAPC * c, (0, 1, q - (a + b) / 2))
                    A.rect("hierro", -0.16, 0.16, y + PAR_O - 0.25, y + PAR_O + 0.15, C.DARK, max(a * 1, b) + 0.02) if sg > 0 else None
                    with at(180):
                        A.rect("hierro", -0.16, 0.16, y + PAR_O - 0.25, y + PAR_O + 0.15, C.DARK, max(-a, -b) + 0.02) if sg < 0 else None
                    if k % 8 == 0:
                        a, b = sorted((-sg * (HT - 0.1), -sg * (HT + 0.75)))
                        bx("sillares", -0.14, 0.14, y - 0.55, y - 0.3, a, b, GRAN_C * 1.1, "xXYyzZ")
            s += MER_PITCH; k += 1

    def rails(self, skip):
        """The iron handrail of the steep stretches."""
        sl = np.abs(np.gradient(self.w)) / STEP
        o = PI + 1.0
        last = None
        for i in range(len(self.P)):
            p = self.P[i] + self.N[i] * o
            if sl[i] > 0.15 and not skip(self.P[i]):
                q = (p[0], self.w[i] + 0.95, p[1])
                A.limb("hierro", (p[0], self.w[i] - 0.15, p[1]), q, 0.05, 0.05, IRON, 3)
                if last is not None:
                    A.limb("hierro", last, q, 0.045, 0.045, IRON, 3)
                last = q
            else:
                last = None


def battlement(a, b, y, step=2.0, th=0.45):
    L = math.dist(a, b)
    n = max(2, int(round(L / step)))
    with A.side(a, b):
        bx(BRK, -L / 2, L / 2, y, y + 0.9, -th, 0.0, BR, "zZY")
        for i in range(n):
            u, w = -L / 2 + L * (i + 0.5) / n, L / n * 0.36
            bx(BRK, u - w, u + w, y + 0.9, y + 1.7, -th, 0.0, BR * 1.03, "xXzZ")
            for s, c in ((-1, 0.95), (1, 1.08)):
                A.add("sillares", [(u - w, y + 1.7, -th / 2 * (1 - s)), (u + w, y + 1.7, -th / 2 * (1 - s)), (u + w, y + 1.86, -th / 2), (u - w, y + 1.86, -th / 2)], CAPC * c, (0, 1, s))
            A.rect("hierro", u - 0.15, u + 0.15, y + 0.65, y + 1.05, C.DARK, 0.02)


def frame_of(name):
    Cc, L, W, U = rect_of(name)
    return Cc, L, W, U, np.array([-U[1], U[0]]), at(-math.degrees(math.atan2(U[1], U[0])), Cc[0], Cc[1])


def block(L, W, yb, gs, top, holes, stone=1.6):
    """A brick block on granite: holes[s] = arched openings (u, sill, w, h, through) on each of its four faces (front, side…)."""
    for s, (l, d) in zip((0, 1, 2, 3), ((L, W), (W, L), (L, W), (W, L))):
        with at(90 * s):
            g = min(gs[s] + stone, top - 3.0)
            H = [C.tunnel_hole(u, y, w, h, 6) for u, y, w, h, _ in holes[s]]
            low = min([y for _, y, _, _, t in holes[s]] + [g])
            A.rect("sillares", -l / 2, l / 2, yb, low, GRAN_C, d / 2)
            C.pierced(BRK, -l / 2, l / 2, low, top, BR, d / 2, H)
            for P, (u, y, w, h, t) in zip(H, holes[s]):
                C.tunnel(u, d / 2, y, w, h, t or 0.6, c=BR_D, seg=6, jamb=CAPC)
                if not t:
                    A.flat("hierro", P, C.DARK, d / 2 - 0.58)
            A.cornice(BRK, -l / 2 - 0.22, l / 2 + 0.22, top - 0.5, 0.5, 0.22, BR * 1.08, d / 2)
            bx("sillares", -l / 2 - 0.12, l / 2 + 0.12, top - 0.95, top - 0.8, d / 2, d / 2 + 0.12, CAPC, "ZyY")
    R = C.rect(-L / 2, L / 2, -W / 2, W / 2)
    A.deck("losas", R, top, PAVE)
    for a, b, _ in A.sides(R):
        battlement(a, b, top)


def tower(name, lines):
    """A two-storey hollow watchtower: doors where the wall runs into it, three arched windows on the free faces."""
    Cc, L, W, U, V, f = frame_of(name)
    L, W = float(np.clip(L, 8.0, 12.5)), float(np.clip(W, 8.0, 12.0))
    gc = float(ground(*Cc))
    corner = lambda a, b: float(ground(*(Cc + U * a * L / 2 + V * b * W / 2)))           # noqa: E731
    g4 = [corner(-1, 1), corner(1, 1), corner(1, -1), corner(-1, -1)]
    gs = [(g4[0] + g4[1]) / 2, (g4[1] + g4[2]) / 2, (g4[2] + g4[3]) / 2, (g4[3] + g4[0]) / 2]
    lv, doors = [], {}
    for w in lines:
        d = (w.P - Cc) @ np.stack([U, V], 1)
        for i in range(len(d) - 1):
            a, b = d[i], d[i + 1]
            ia, ib = (abs(p[0]) < L / 2 and abs(p[1]) < W / 2 for p in (a, b))
            if ia:
                lv.append(float(w.w[i]))
            if ia != ib:                                          # the wall crosses a face here
                o = b if ia else a
                n_ = a if ia else b
                s = (0 if o[1] > 0 else 2) if abs(o[1]) / W > abs(o[0]) / L else (1 if o[0] > 0 else 3)
                # at(90 s): the face's +u is (1,0), (0,-1), (-1,0), (0,1)
                m = (o + n_) / 2
                doors[s] = ({0: m[0], 1: -m[1], 2: -m[0], 3: m[1]}[s], float(w.w[i] if ia else w.w[i + 1]), float(w.w[i + 1] if ia else w.w[i]))
    walk = float(np.mean(lv)) if lv else gc + WALK_H
    top = max([walk + 4.4, gc + 10.2] + [max(y0, y1) + 3.9 for _, y0, y1 in doors.values()] + [v + 3.6 for v in lv])
    holes = {}
    for s, l in enumerate((L, W, L, W)):
        if s in doors:
            u, y0, y1 = doors[s]
            u = float(np.clip(u, -l / 2 + 1.6, l / 2 - 1.6))
            holes[s] = [(u, max(y0, y1) - 0.1, 1.5, 2.4, 0)]
        else:
            n = 3 if l > 8.4 else 2
            y = max(walk, gs[s] + 2.4) + 0.9
            holes[s] = [(-l / 2 + l * (i + 0.5) / n, y, 0.95, 1.7, 0) for i in range(n)]
    with f:
        block(L, W, min(g4 + [gc]) - FOUND, gs, top, holes)
        bx(BRK, -1.3, 1.3, top, top + 1.0, -1.0, 1.0, BR, "xXzZ"); A.deck("hierro", C.rect(-1.0, 1.0, -0.7, 0.7), top + 1.01, C.DARK)   # the stairhead
    return Cc, max(L, W) / 2 + 0.8


def gate(name, lines):
    """A gate platform with the road running through its arched passage, and the tablet over the outer arch."""
    Cc, L, W, U, V, f = frame_of(name)
    gc = float(ground(*Cc))
    g4 = [float(ground(*(Cc + U * a * L / 2 + V * b * W / 2))) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    top = gc + 9.0
    H = (0.0, gc, 4.6, 6.0, W / 2)
    with f:
        block(L, W, min(g4) - FOUND, [gc - 0.4] * 4, top, {0: [H], 1: [], 2: [H], 3: []}, 1.6)
        A.deck("losas", C.rect(-2.3, 2.3, -W / 2 - 1.0, W / 2 + 1.0), gc + 0.12, SQUARE); bx("sillares", -2.3, 2.3, gc - 1.5, gc + 0.12, -W / 2 - 1.0, W / 2 + 1.0, GRAN_C, "xXzZ")
        for s in (0, 180):
            with at(s):
                bx("sillares", -1.7, 1.7, gc + 6.45, gc + 7.65, W / 2, W / 2 + 0.14, GRAN_C * 0.9, "xXZyY"); A.rect(C.MAR, -1.5, 1.5, gc + 6.6, gc + 7.5, TABLET, W / 2 + 0.17)
                for i in range(4):                                # the four characters of the tablet
                    u = -1.1 + 0.73 * i
                    for a, b, c, d in ((-0.2, 0.2, 7.28, 7.34), (-0.03, 0.03, 6.75, 7.36), (-0.22, 0.22, 7.0, 7.06), (-0.2, -0.14, 6.78, 7.0), (0.14, 0.2, 6.78, 7.0)):
                        A.rect("hierro", u + a, u + b, gc + c, gc + d, (0.16, 0.15, 0.15), W / 2 + 0.185)
    return Cc, max(L, W) / 2 + 0.6


def fortress(lines):
    """The square inside the pass fortress on the real slope, the garrison halls and the galleries, old trees, the cannon."""
    R = to_xz(TOWER_WAYS["FORT"][1])
    lo, hi = R.min(0) - 4, R.max(0) + 4
    xs, zs = np.arange(lo[0], hi[0] + 4, 4.0), np.arange(lo[1], hi[1] + 4, 4.0)
    X, Z = np.meshgrid(xs, zs)
    V = np.stack([X.ravel(), (ground(X, Z) + 0.05).ravel(), Z.ravel()], 1)
    n, green, pav = len(xs), [], []
    for j in range(len(zs) - 1):
        for i in range(n - 1):
            x, z = xs[i] + 2, zs[j] + 2
            if C.pip(x, z, R):
                a = j * n + i
                g = C.pip(x, z, [(1.6, -47.6), (6.1, -33.0), (-28.1, -20.1), (-30.9, -28.1), (-24.8, -37.2)]) or z < -46 or z > 47
                (green if g else pav).extend([(a, a + n, a + 1), (a + 1, a + n, a + n + 1)])
    A.mesh("losas", Mesh(V, np.array(pav), SQUARE)); A.mesh("jardin", Mesh(V, np.array(green), (0.30, 0.34, 0.19)))
    for P, h, kind in (([(6.8, -30.6), (10.1, -23.1), (-27.5, -6.3), (-30.8, -13.7)], 3.6, "gable"), ([(27.8, 28.9), (30.5, 36.5), (5.9, 45.1), (3.3, 37.5)], 3.6, "gable"),
                       ([(33.2, 23.2), (24.7, -2.0), (33.0, -4.8), (41.5, 20.4)], 3.6, "gable"), ([(24.3, -51.4), (26.1, -46.5), (16.9, -43.2), (15.1, -48.0)], 3.0, "gable"),
                       ([(11.7, -47.4), (13.0, -42.6), (6.0, -40.6), (4.7, -45.4)], 3.0, "gable"), ([(-16.1, 14.2), (-8.9, 38.0), (-15.7, 40.1), (-22.9, 16.3)], 3.4, "gable")):
        a = C.axis_of(P)
        cx, cz, L, D = C.lrect(P, a)
        g = [float(ground(*p)) for p in P]
        b = max(g) + 0.35
        C.hall(cx, cz, a, L + 1.4, D + 1.4, b, b + h, b + h + 0.34 * D + 0.6, kind, C.GREY_T, Lb=L, Db=D, plat=(L + 0.8, D + 0.8), plat_c=GRAN_C, detail=1, found=min(g) - 1.5, gy=None, body_c=BR * 0.85 if L < 12 else C.RED)
    q = np.random.default_rng(3)
    for x, z in ((-2, 10), (3, 22), (16, 15), (-3, -22), (-14, -28), (-20, -24), (0, -40), (-26, 42), (-12, 50), (10, 50), (24, 44), (-30, 30), (36, -28), (30, -38), (20, -56), (-24, -36)):
        if min(float(np.linalg.norm(w.P - (x, z), axis=1).min()) for w in lines) < 6.5:
            continue
        (C.cypress if q.random() < 0.6 else C.pine)(x, z, float(ground(x, z)), q.uniform(7, 11), int(q.integers(99)))
    x, z = -21.8, -2.0                                             # the «Shenwei» cannon on its stone stand
    g = float(ground(x, z))
    with at(30, x, z, g):
        bx("sillares", -0.5, 0.5, -0.5, 1.2, -1.0, 1.0, GRAN_C, "xXzZY"); A.limb("hierro", (0, 1.5, -1.5), (0, 1.9, 1.5), 0.42, 0.3, (0.14, 0.14, 0.15), 8)
    x, z = 8.0, 25.0                                               # the flagpole of the square
    g = float(ground(x, z))
    with at(0, x, z, g):
        C.sumeru(C.rect(-1.5, 1.5, -1.5, 1.5), 0, 0.8, top=C.MARBLE); A.limb(C.PAINT, (0, 0.8, 0), (0, 12.5, 0), 0.08, 0.05, (0.8, 0.8, 0.8), 5)
        for s in (0, 180):
            with at(s):
                A.rect("tela", *((0.06, 2.4) if s == 0 else (-2.4, -0.06)), 10.8, 12.3, (0.78, 0.08, 0.08), 0.01)
    for _ in range(40):
        x, z = float(q.uniform(-4, 24)), float(q.uniform(-4, 34))
        if not C.pip(x, z, [(24, -3), (33, 26), (3, 36), (-6, 14), (-6, -3)]):
            continue
        O.visitor(x, float(ground(x, z)) + 0.08, z, q)


def people_and_bushes(wm, skip):
    q = np.random.default_rng(1957)
    for _ in range(210):                                            # most of the visitors crowd the stretches next to the pass
        s = float(np.clip(q.normal(wm.s[-1] * 0.45, wm.s[-1] * 0.2), 5, wm.s[-1] - 5))
        P, N, T, i, t = wm.at_s(s)
        if skip(P):
            continue
        p = P + N * q.uniform(PI + 1.3, PO - 0.5)
        O.visitor(float(p[0]), wm.walk_at(s), float(p[1]), q)
    for _ in range(420):
        s, o = float(q.uniform(0, wm.s[-1])), q.choice((-1, 1)) * q.uniform(5.0, 8.5)
        P, N, *_ = wm.at_s(s)
        p = P + N * o
        if min(np.linalg.norm(wm.P - p, axis=1)) < 4.4 or C.pip(p[0], p[1], to_xz(TOWER_WAYS["FORT"][1])):
            continue
        r = q.uniform(0.7, 1.6)
        A.ball("jardin", float(p[0]), float(ground(*p)) + r * 0.45, float(p[1]), r, np.array((0.20, 0.27, 0.12)) * q.uniform(0.8, 1.25), 5, (1, 0.8, 1))


def main():
    wm = Line(chain([52440889, 89351141, 89351170, 1250479561, 84335809]), "main")
    F = chain([185535001])                                         # the walls of the fortress, joined to the main wall at both ends
    ends = [wm.P[np.argmin(np.linalg.norm(wm.P - p, axis=1))] for p in (F[0], F[-1])]
    F = np.array(([ends[0]] if np.linalg.norm(ends[0] - F[0]) > 1 else []) + list(F) + ([ends[1]] if np.linalg.norm(ends[1] - F[-1]) > 1 else []))
    wf = Line(F, "fort")
    lines = [wm, wf]
    zones = [tower(n, lines) for n in ("S7", "S6", "S5", "S4", "S3", "S2", "S1", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8")]
    gates = ("GATE_W", "GATE_E")
    zones += [gate(n, lines) for n in gates]
    skip = lambda P: any(np.linalg.norm(P - c) < r for c, r in zones)                     # noqa: E731
    rects = [rect_of(g) for g in gates]
    cut = lambda P: any(abs((P - c) @ U) < L / 2 - 0.6 and abs((P - c) @ np.array([-U[1], U[0]])) < W / 2 + 4.0 for c, L, W, U in rects)      # noqa: E731
    for w in lines:
        w.pieces(skip, cut, 0)
    fortress(lines); people_and_bushes(wm, skip)
    A.save(QID, join={"tela": "madera"})


if __name__ == "__main__":
    main()
