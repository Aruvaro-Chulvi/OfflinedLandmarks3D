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
arched passages and inscribed tablets (plain panels). Not modelled: the shops, museum, cable car and funicular
stations, the station and the town; the stairs and railings of the walkway (the walkway is stepped where steep);
the vegetation (meta.json "surround": woodland — the slopes are covered with scrub and small trees); the wall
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

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, extrude, write_glb  # noqa: E402
import osm  # noqa: E402
from review_ground import load_terrain  # noqa: E402

QID = "Q798826"
LAT0, LON0, HEADING = 40.354262, 116.006939, 210.0
FR = osm.Frame(LAT0, LON0, HEADING)
rng = np.random.default_rng(1505)

# ── Colours ──────────────────────────────────────────────────────────────────
BRICK = (0.56, 0.54, 0.50)          # grey Ming brick
BRICK_D = (0.47, 0.45, 0.42)
GRANITE = (0.66, 0.63, 0.57)        # the dressed granite courses at the foot
PAVE = (0.53, 0.50, 0.46)           # square bricks of the walkway
CAPC = (0.62, 0.60, 0.56)           # copings
DARK = (0.10, 0.09, 0.08)           # openings
TABLET = (0.80, 0.78, 0.72)         # the stone tablets over the gates (plain panels)
SQUARE = (0.60, 0.58, 0.55)         # paving of the fortress square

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


# ── Helpers ──────────────────────────────────────────────────────────────────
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


def colour_noise(m, amp=0.05, seed=0):
    r = np.random.default_rng(seed)
    k = 1 + amp * (r.random(len(m.v)) - 0.5) * 2
    m.c = np.clip(m.c * k[:, None], 0, 1)
    return m


def yaw(tx, tz):
    """Mesh.R angle that turns local +X onto the model direction (tx, tz)."""
    return math.atan2(-tz, tx)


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

    def body(self, skip, seed=0):
        P, w, yb = self.P, self.w, self.yb
        n = len(P)
        bo = np.minimum(self.gside_o + GRAN, w - 0.5)
        bi = np.minimum(self.gside_i + GRAN, w - 0.5)
        def off(y, sign):   # batter: half width from HB at the foot to HT at the walkway
            t = np.clip((y - yb) / np.maximum(w - yb, 1e-3), 0, 1)
            return sign * (HB + (HT - HB) * t)
        ms = []
        # outer face (left, +N)
        ms.append(self.strip(off(yb, 1), yb, off(bo, 1), bo, GRANITE, "out"))
        ms.append(self.strip(off(bo, 1), bo, HT, w + PAR_O, BRICK, "out"))
        ms.append(self.strip(HT, w + PAR_O, PO, w + PAR_O, CAPC, "up"))
        ms.append(self.strip(PO, w + PAR_O, PO, w - 0.6, BRICK_D, "in"))
        # inner face (right, -N)
        ms.append(self.strip(-off(yb, 1), yb, -off(bi, 1), bi, GRANITE, "in"))
        ms.append(self.strip(-off(bi, 1), bi, -HT, w + PAR_I, BRICK, "in"))
        ms.append(self.strip(-HT, w + PAR_I, PI, w + PAR_I, CAPC, "up"))
        ms.append(self.strip(PI, w + PAR_I, PI, w - 0.6, BRICK_D, "out"))
        # bottom (closes the solid; it is buried)
        ms.append(self.strip(off(yb, 1), yb, -off(yb, 1), yb, GRANITE, "down"))
        # end caps
        for k, sg in ((0, -1), (n - 1, 1)):
            p, nn, t = P[k], self.N[k], self.T[k]
            ring = []
            for o, y in ((HB, yb[k]), (HT, w[k] + PAR_O), (-HT, w[k] + PAR_I), (-HB, yb[k])):
                ring.append((p[0] + nn[0] * o, y, p[1] + nn[1] * o))
            v = np.array(ring)
            m = Mesh(v, [(0, 1, 2), (0, 2, 3)], BRICK)
            ms.append(oriented(m, np.array([t[0] * sg, 0, t[1] * sg])))
        ms.append(self.walkway())
        ms.append(self.merlons(skip))
        return [colour_noise(m, 0.05, seed + i) for i, m in enumerate(ms)]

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

    def merlons(self, skip):
        ms = []
        s = 1.0
        L = self.s[-1]
        while s < L - 1.0:
            P, N, T, i, t = self.at_s(s)
            if not skip(P):
                y = self.walk_at(s)
                sl = abs(self.w[min(i + 1, len(self.w) - 1)] - self.w[i]) / STEP
                y0 = y + PAR_O - 0.1 - sl * MER_L * 0.5
                y1 = y + PAR_O + MER_H
                c = (PO + HT) / 2
                m = box(MER_L, y1 - y0, MER_D, BRICK).R(0, yaw(T[0], T[1]), 0)
                m.T(P[0] + N[0] * c, y0, P[1] + N[1] * c)
                ms.append(m)
            s += MER_PITCH
        return merge(ms)


# ── Towers and gates ─────────────────────────────────────────────────────────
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


def oriented_box(L, W, y0, y1, C, U, col):
    m = box(L, y1 - y0, W, col).R(0, yaw(U[0], U[1]), 0)
    return m.T(C[0], y0, C[1])


def crenel_ring(C, L, W, U, y, col, par=0.9, mh=0.8, thick=0.45):
    """Parapet with merlons round the top of a tower or gate platform (L along U)."""
    V = np.array([-U[1], U[0]])
    ms = []
    for sx, sz, ln, dirv, nv in ((0, W / 2 - thick / 2, L, U, V), (0, -(W / 2 - thick / 2), L, U, V),
                                 (L / 2 - thick / 2, 0, W - 2 * thick, V, U), (-(L / 2 - thick / 2), 0, W - 2 * thick, V, U)):
        cc = C + U * sx + V * sz
        ms.append(oriented_box(ln, thick, y, y + par, cc, dirv, BRICK))
        k = max(2, int(ln // 1.9))
        for j in range(k):
            a = -ln / 2 + (j + 0.5) * ln / k
            pc = cc + dirv * a
            ms.append(oriented_box(min(1.2, ln / k - 0.5), thick, y + par - 0.05, y + par + mh, pc, dirv, BRICK))
    return ms


def windows(C, L, W, U, y0, y1, n_long, n_short, col=DARK):
    V = np.array([-U[1], U[0]])
    ms = []
    for half, ln, dirv, nv, k in ((W / 2, L, U, V, n_long), (L / 2, W, V, U, n_short)):
        for sg in (1, -1):
            for j in range(k):
                a = -ln / 2 + (j + 0.5) * ln / k
                pc = C + nv * sg * (half + 0.02) + dirv * a
                ms.append(oriented_box(0.8, 0.14, y0, y1, pc, dirv, col))
    return ms


def tower(name, walls_):
    C, L, W, U = rect_of(name)
    L = float(np.clip(L, 8.0, 12.5)); W = float(np.clip(W, 8.0, 12.0))
    corners = [C + U * a * L / 2 + np.array([-U[1], U[0]]) * b * W / 2 for a in (-1, 1) for b in (-1, 1)]
    gs = [float(ground(*p)) for p in corners] + [float(ground(*C))]
    g_c = float(ground(*C))
    # walkway level(s) of the wall through the tower
    wl = []
    for wl_ in walls_:
        d = np.linalg.norm(wl_.P - C, axis=1)
        near = d < max(L, W) / 2 + 2
        if near.any():
            wl += list(wl_.w[near])
    walk = float(np.mean(wl)) if wl else g_c + WALK_H
    wmax = max(wl) if wl else walk
    top = max(wmax + 3.6, walk + 4.0, g_c + 9.8)
    yb = min(gs) - FOUND
    ms = [oriented_box(L, W, yb, g_c + GRAN, C, U, GRANITE),
          oriented_box(L - 0.1, W - 0.1, g_c + GRAN, top, C, U, BRICK),
          oriented_box(L + 0.3, W + 0.3, top - 0.35, top, C, U, CAPC),          # brick corbel band
          oriented_box(L - 0.9, W - 0.9, top, top + 0.05, C, U, PAVE)]
    ms += crenel_ring(C, L, W, U, top, BRICK)
    nl, ns = (3, 3) if L > 9 else (2, 2)
    ms += windows(C, L - 0.1, W - 0.1, U, walk + 1.0, walk + 2.6, nl, ns)
    return ms, (C, max(L, W) / 2 + 1.5, top + 1.7, g_c)


def gate(name, outer_sign, walls_):
    """Gate platform with an arched passage along its short axis; tablet on the outer face."""
    C, L, W, U = rect_of(name)
    V = np.array([-U[1], U[0]])                       # short axis = the passage
    corners = [C + U * a * L / 2 + V * b * W / 2 for a in (-1, 1) for b in (-1, 1)]
    gs = [float(ground(*p)) for p in corners]
    g_c = float(ground(*C))
    top = g_c + 9.0
    yb = min(gs) - FOUND
    ms = [oriented_box(L, W, yb, g_c + 1.2, C, U, GRANITE),
          oriented_box(L - 0.1, W - 0.1, g_c + 1.2, top, C, U, BRICK),
          oriented_box(L + 0.3, W + 0.3, top - 0.35, top, C, U, CAPC),
          oriented_box(L - 0.9, W - 0.9, top, top + 0.05, C, U, PAVE)]
    ms += crenel_ring(C, L, W, U, top, BRICK)
    # arch: 4.6 m wide, springing 3.7 m, crown 6.0 m, on both faces (dark, the passage is not cut through)
    ring = [(-2.3, 0.0), (2.3, 0.0), (2.3, 3.7)] + [(2.3 * math.cos(a), 3.7 + 2.3 * math.sin(a)) for a in np.linspace(0, math.pi, 13)[1:-1]] + [(-2.3, 3.7)]
    for sg in (1, -1):
        a = extrude(ring, -0.08, 0.08, DARK, bottom=True).R(-math.pi / 2, 0, 0)       # outline (u, v) -> x, y; thickness on z
        nv = V * sg
        # local +Z must face nv: rotate so local x runs along U (the face), z along nv
        a.R(0, yaw(U[0], U[1]), 0)
        pc = C + nv * (W / 2)
        a.T(pc[0], g_c, pc[1])
        ms.append(a)
        if sg == outer_sign:
            t = oriented_box(2.8, 0.18, g_c + 6.6, g_c + 7.6, C + nv * (W / 2 + 0.05), U, TABLET)
            ms.append(t)
    # the road passage floor (paving through the gate)
    ms.append(oriented_box(W + 0.4, 4.4, g_c - 0.3, g_c + 0.05, C, V, SQUARE))
    return ms, (C, max(L, W) / 2 + 1.0, top + 1.7, g_c), V


def fortress_floor():
    _, ll = TOWER_WAYS["FORT"]
    R = to_xz(ll)
    lo, hi = R.min(0) - 4, R.max(0) + 4
    xs = np.arange(lo[0], hi[0] + 4, 4.0); zs = np.arange(lo[1], hi[1] + 4, 4.0)
    def inside(x, z):
        c = False
        for i in range(len(R)):
            (x0, z0), (x1, z1) = R[i - 1], R[i]
            if (z0 > z) != (z1 > z) and x < x0 + (z - z0) * (x1 - x0) / (z1 - z0):
                c = not c
        return c
    X, Z = np.meshgrid(xs, zs)
    Y = ground(X, Z) + 0.05
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    nx = len(xs)
    F = []
    for j in range(len(zs) - 1):
        for i in range(nx - 1):
            if inside(xs[i] + 2, zs[j] + 2):
                a = j * nx + i
                F += [(a, a + nx, a + 1), (a + 1, a + nx, a + nx + 1)]
    m = Mesh(V, F, SQUARE)
    return [colour_noise(oriented(m, (0, 1, 0)), 0.04, 7)]


# ── Assembly ─────────────────────────────────────────────────────────────────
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


def outline(walls_main, fort, wfort_start_i, wfort_end_i, towers_):
    """Footprint: a band around the main wall (left side forward, right side back), going round the outside of the
    pass fortress (its left side) between the junctions."""
    M = walls_main
    def side(w, o):
        return w.P + w.N * o
    left = side(M, 9.0)
    right = side(M, -9.0)
    fl = side(fort, 9.0)
    i_n, i_s = wfort_start_i, wfort_end_i            # main stations at the north / south junctions (i_s < i_n)
    ring = list(left) + list(right[:i_n - 1:-1]) + list(fl) + list(right[i_s::-1])
    R = np.array(ring)
    # thin it (every 3rd point) and keep 1 decimal
    R = R[::3]
    return [[round(float(x), 1), round(float(z), 1)] for x, z in R]


def main():
    out_dir = ROOT / "models" / QID
    main_ids = [52440889, 89351141, 89351170, 1250479561, 84335809]
    PM = chain(main_ids)
    PF = chain([185535001])
    wm = Wall(PM, "main")
    wf = Wall(PF, "fort")
    walls_ = [wm, wf]
    tw_names = ["S7", "S6", "S5", "S4", "S3", "S2", "S1", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8"]
    tparts, zones = [], []
    for nm in tw_names:
        ms, z = tower(nm, walls_)
        tparts += ms; zones.append(z)
    gparts = []
    gw, zw, _ = gate("GATE_W", outer_sign=0, walls_=walls_)
    ge, ze, _ = gate("GATE_E", outer_sign=0, walls_=walls_)
    zones += [zw, ze]
    # tablets: west gate on its west (outer) face, east gate on its east face
    gparts = gate_with_tablet("GATE_W", walls_, toward_east=False) + gate_with_tablet("GATE_E", walls_, toward_east=True)

    def skip(P):
        for C, r, _, _ in zones:
            if np.linalg.norm(P - C) < r:
                return True
        return False

    rects = [rect_of(g) for g in ("GATE_W", "GATE_E")]

    def cut(P):
        for C, L, W, U in rects:
            d = P - C
            if abs(d @ U) < L / 2 - 0.6 and abs(d @ np.array([-U[1], U[0]])) < W / 2 + 4.0:
                return True
        return False

    parts = [("wall", merge(wm.pieces(skip, cut, 100) + wf.pieces(skip, cut, 500))),
             ("towers", merge([colour_noise(m, 0.05, k) for k, m in enumerate(tparts)])),
             ("gates", merge(gparts)),
             ("fortress_square", merge(fortress_floor()))]
    tris, size = write_glb(out_dir / "model.glb", parts, roughness=0.9)
    allv = np.vstack([p[1].v for p in parts])
    lo, hi = allv.min(0), allv.max(0)
    print(f"model.glb: {tris:,} triangles, {size / 2**20:.2f} MB, extent x {lo[0]:.1f}..{hi[0]:.1f}, "
          f"y {lo[1]:.1f}..{hi[1]:.1f}, z {lo[2]:.1f}..{hi[2]:.1f}; wall {wm.s[-1]:.0f} + {wf.s[-1]:.0f} m")
    for name, m in parts:
        print(f"  {name}: {m.tris:,}")
    i_n = int(np.argmin(np.linalg.norm(wm.P - wf.P[0], axis=1)))
    i_s = int(np.argmin(np.linalg.norm(wm.P - wf.P[-1], axis=1)))
    fp = outline(wm, wf, i_n, i_s, zones)
    meta = out_dir / "meta.json"
    mj = json.loads(meta.read_text(encoding="utf-8"))
    mj["triangles"] = int(tris)
    mj["footprint"] = fp
    meta.write_bytes((json.dumps(mj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    for nm, (C, r, top, g) in zip(tw_names + ["GATE_W", "GATE_E"], zones):
        print(f"  {nm}: x {C[0]:.0f} z {C[1]:.0f} ground {g:.1f} top {top - g:.1f} above")


def gate_with_tablet(name, walls_, toward_east):
    C, L, W, U = rect_of(name)
    V = np.array([-U[1], U[0]])
    # which sign of V points east? east in model axes = FR.xz(1, 0)
    ex, ez = FR.xz(1, 0)
    s_east = 1 if V[0] * ex + V[1] * ez > 0 else -1
    ms, _, _ = gate(name, s_east if toward_east else -s_east, walls_)
    return ms


if __name__ == "__main__":
    main()
