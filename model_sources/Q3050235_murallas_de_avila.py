"""
Murallas de Ávila (Q3050235), the medieval walls of Ávila, Spain — built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.
The walls: Romanesque granite walls of the 11th–12th century (traditionally begun in 1090 after the repopulation
of the town by Raymond of Burgundy), finished in the 12th century and altered up to the 14th; restored in the
19th and 20th centuries. No known architect. Public domain.

What is modelled: the whole circuit (about 2.5 km) with its 84 round towers (cubos), the crenellated parapet with
pyramid-capped merlons, the wall walk, the nine gates as real passages through the wall, the two great gates of the
east front (Puerta del Alcázar and Puerta de San Vicente: two tall towers joined high up by a crenellated arch), the
tall towers of the Puerta del Puente, the great low arch and loggia of the Puerta del Rastro, the brick belfry of
the Carmen, the machicolated corner tower of the south-east, and the granite outcrops at the foot of the south wall.
Not modelled: the cathedral (its apse, the cimorro, stands in the gap of the wall in the cathedral's own model,
Q1402296), the houses and palaces built against the wall, the stairs and railings of the wall walk.

Measurements (see meta.json for the sources):
- OpenStreetMap way 45976728 (historic=citywalls, height=12): a closed outline of the wall itself, 1022 nodes —
  the inner face of the wall (nodes 1–146), the outer face with every tower drawn as a bump (nodes 147–1021, 0),
  open at the cimorro, where the cathedral (way 50694497) takes its place. The wall is 2.4–4.3 m thick in the
  outline (3 m on average according to the literature). Towers are found as the runs of outer nodes more than
  5 m from the inner face: 84 towers here, plus the cimorro (es.wikipedia counts 87 cubos): big D-shaped cubos 6–7.5 m wide
  projecting 8–10 m on the north, west and east fronts, shallow half-towers 3–5 m wide on the south front
  (as on the photos of the Paseo del Rastro).
- Gates: the pedestrian/road ways tagged tunnel=building_passage that cross the wall (Alcázar, Peso de la Harina,
  San Vicente, Carmen, Puente, Mariscal, Rastro, San Isidro/Malaventura, la Santa).
- Ground: IGN MDT05 (terrain.json of this model), read along the inner and the outer foot of the wall. y = 0 is the
  ground at the origin (1119 m); the foot goes from +12 m (east, by the cathedral) down to −47 m (west, above the
  Adaja). The wall follows the terrain: wall walk about 9 m above the outside ground (smoothed over 40 m;
  es.wikipedia: 2515 m long, 12 m high to the merlons, 3 m thick), solid parapet 1.0 m, merlons 1.15 m with
  pyramidal caps.
- Heights of the towers and gates measured on photographs (Wikimedia Commons, people and cars for scale, ±10 %):
  the big cubos rise 2.5–4 m above the wall walk, the shallow ones of the south 1.2 m; Puerta del Alcázar and Puerta
  de San Vicente about 20 m, the towers of the Puerta del Puente about 17 m; the belfry of the Carmen 14 m over the wall.
Warm golden-grey granite rubble for the walls.

Axes (docs/MODEL_SPEC.md): +Y up, the east front (Puerta del Alcázar – cimorro – Puerta de San Vicente) faces +Z
(heading 90.9°), +X to the north; origin on the ground at the centroid of the walled town.

    python model_sources/Q3050235_murallas_de_avila.py   -> models/Q3050235/model.glb (+ footprint in meta.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import archkit as A  # noqa: E402
import toledokit as T  # noqa: E402
from ground_fill import terrain_height  # noqa: E402
from meshkit import Mesh, merge, triangulate  # noqa: E402

QID = "Q3050235"
rng = np.random.default_rng(1090)
arr = np.array

GRANITE = arr((0.93, 0.865, 0.755))         # the golden-grey granite rubble of the walls
FOOT_C = arr((0.88, 0.83, 0.745))           # the bigger, greyer blocks of the lower courses
WALK_C = arr((0.76, 0.705, 0.62))            # the wall walk and tower terraces
DRESS = arr((0.93, 0.885, 0.80))             # dressed granite: arches, corbels
BRK = arr((0.84, 0.70, 0.585))
PLAS = arr((0.86, 0.78, 0.67))
ROOF = arr((0.73, 0.56, 0.455))
ROCK = arr((0.74, 0.695, 0.61))
PAVE = arr((0.70, 0.67, 0.61))
WOOD = arr((0.30, 0.22, 0.17))
DARK = arr((0.13, 0.12, 0.11))
RUB, WLK, DRS = "mamposter", "losas", "arenisca"

WALK_ABOVE = 9.2          # wall walk above the outside ground
PARAPET = 1.0             # solid parapet above the walk
PAR_T = 0.75              # parapet thickness
MER_W, MER_PITCH, MER_H, MER_CAP = 0.95, 1.6, 1.15, 0.45
FOUND = 3.0               # foundations below the lowest ground near each point
BUMP = 5.0                # an outer node this far from the inner face belongs to a tower
TOWER_BACK = 1.0          # towers reach this far behind the wall face (hidden in the wall)

TH = terrain_height(QID)


def gy(x, z):
    return float(np.asarray(TH(x, z)).ravel()[0])


# ── Data (OpenStreetMap © OpenStreetMap contributors, ODbL) ──────────────────────────────────────
# ring: way 45976728 in model x/z; cathedral: way 50694497; gates: passage ways and their nodes on the ring.
DATA = json.loads(r"""{"ring":[[-113.88,410.93],[-113.34,407.94],[-160.95,399.87],[-187.63,391.69],[-195.77,389.11],[-203.81,385.72],[-204.13,385.65],[-225.05,381.71],[-224.01,377.44],[-228.57,376.42],[-231.26,375.83],[-238.08,374.8],[-238.27,375.85],[-238.46,376.8],[-289.8,378.01],[-285.36,349.88],[-283.27,336.61],[-279.68,313.88],[-280.3,313.85],[-278.34,302.8],[-273.79,277.03],[-269.45,240.22],[-268.36,240.3],[-267.87,233.72],[-268.87,233.44],[-264.76,210.78],[-258.07,177.64],[-256.39,169.34],[-254.24,158.9],[-247.64,126.79],[-240.13,86.38],[-239.1,86.73],[-236.27,76.13],[-235.53,73.34],[-235.11,71.79],[-232.75,62.97],[-233.52,62.65],[-225.28,32.23],[-222.06,20.37],[-221.01,16.48],[-209.22,-22.27],[-201.83,-57.28],[-192.52,-89.28],[-190.84,-89.01],[-190.06,-90.42],[-189.27,-89.73],[-186.51,-99.05],[-184.27,-106.34],[-183.88,-107.35],[-172.52,-136.99],[-168.38,-147.78],[-141.02,-219.1],[-142.01,-219.38],[-131.17,-248.92],[-132.77,-249.29],[-116.21,-286.98],[-114.1,-292.48],[-113.21,-294.8],[-101.38,-328.82],[-103.57,-379.39],[-83.43,-413.62],[-78.95,-424.34],[-77.59,-427.49],[-70.06,-442.12],[-68.31,-446.27],[-61.43,-459.76],[-56.84,-468.39],[-49.27,-479.85],[-24.34,-480.63],[20.14,-478.85],[35.38,-475.91],[49.91,-472.11],[56.98,-470.07],[72.97,-466.0],[72.95,-465.56],[76.29,-464.85],[76.13,-464.14],[81.11,-461.72],[84.64,-460.65],[85.61,-462.44],[92.26,-461.12],[141.65,-442.73],[165.28,-431.39],[167.65,-430.37],[187.37,-419.45],[210.94,-410.78],[238.42,-409.12],[239.7,-391.92],[239.66,-363.74],[237.91,-335.54],[232.79,-308.29],[223.34,-228.11],[215.22,-208.27],[208.4,-182.28],[207.58,-170.62],[207.1,-157.38],[209.58,-132.23],[210.68,-94.02],[218.41,-84.61],[220.45,-83.34],[222.86,-82.14],[224.16,-81.49],[233.18,-81.94],[236.96,-61.59],[235.96,-49.73],[218.22,-36.6],[216.22,-31.8],[221.82,-3.02],[221.03,22.38],[213.78,48.93],[206.31,76.26],[199.99,103.59],[200.94,103.76],[197.59,125.41],[195.8,132.82],[190.56,154.66],[188.35,163.84],[191.98,195.08],[192.78,201.94],[194.31,215.01],[192.66,224.96],[184.45,262.57],[181.67,275.28],[179.75,297.77],[178.29,328.18],[178.33,334.39],[178.42,347.85],[178.95,365.36],[178.33,375.64],[175.78,375.6],[147.27,375.62],[118.06,380.48],[114.09,381.15],[104.76,382.49],[91.89,383.01],[86.89,383.2],[84.88,383.29],[68.53,386.26],[51.02,389.82],[24.02,405.49],[10.52,425.07],[-12.54,422.92],[-33.89,420.47],[-42.04,419.53],[-47.27,418.9],[-49.68,418.62],[-57.67,417.65],[-59.05,427.48],[-58.81,428.57],[-58.43,429.3],[-57.72,429.98],[-56.94,430.36],[-55.96,430.53],[-55.34,430.54],[-54.76,430.44],[-54.03,430.08],[-53.04,429.08],[-52.76,428.65],[-52.7,428.26],[-51.64,420.71],[-47.21,421.27],[-29.26,423.55],[-30.11,430.64],[-30.03,431.56],[-29.28,432.81],[-28.44,433.38],[-27.6,433.7],[-26.79,433.73],[-25.89,433.56],[-24.59,432.6],[-23.91,431.1],[-22.92,424.39],[0.13,426.82],[6.86,427.44],[4.35,432.08],[2.5,436.43],[2.49,437.33],[2.72,438.15],[3.15,439.01],[3.73,439.6],[4.89,440.17],[5.87,440.46],[7.01,440.36],[8.03,440.05],[9.46,438.7],[13.07,433.16],[9.51,430.36],[21.77,411.33],[27.45,415.74],[29.02,415.99],[30.29,415.49],[31.39,414.35],[31.65,412.93],[31.3,411.41],[26.23,406.5],[48.61,392.99],[50.51,398.92],[51.34,400.27],[52.47,400.82],[53.75,400.92],[55.11,400.46],[56.17,399.51],[56.47,398.14],[54.07,391.18],[75.78,386.64],[77.38,392.9],[77.8,393.85],[78.38,394.22],[79.34,394.83],[80.58,395.03],[81.96,394.49],[82.85,393.16],[82.98,391.83],[82.85,390.52],[82.62,385.1],[104.55,384.23],[104.51,394.33],[105.19,395.52],[106.35,396.44],[107.74,396.82],[109.34,396.6],[110.39,395.98],[111.12,395.16],[111.78,392.87],[112.99,392.91],[115.91,392.71],[118.46,392.55],[119.02,393.16],[119.9,394.44],[121.24,395.19],[122.76,395.29],[123.99,394.84],[124.96,393.98],[125.67,391.91],[124.89,382.13],[148.25,378.1],[148.26,383.37],[148.46,384.88],[149.32,386.1],[150.87,386.83],[152.57,386.65],[153.63,385.95],[154.38,384.7],[154.77,377.8],[178.1,377.83],[177.36,385.69],[177.53,387.3],[178.22,388.56],[179.34,389.51],[180.86,389.98],[183.05,389.56],[184.74,387.84],[185.87,378.0],[181.23,377.73],[182.2,366.3],[181.95,356.44],[187.15,355.73],[188.25,355.37],[189.33,354.32],[189.79,352.79],[189.46,351.36],[188.75,350.44],[187.23,349.73],[181.83,349.93],[180.75,328.69],[186.89,328.75],[188.08,328.38],[188.88,327.44],[189.33,325.98],[189.06,324.46],[188.09,323.3],[186.47,322.61],[181.18,322.53],[182.33,300.91],[188.39,301.91],[189.82,301.4],[190.5,300.62],[190.83,299.13],[190.73,297.89],[190.15,296.89],[188.86,295.91],[183.11,294.83],[184.49,273.17],[190.09,274.65],[191.41,274.58],[192.75,273.84],[193.46,272.9],[193.76,271.66],[193.5,270.53],[192.4,269.27],[186.32,267.55],[190.88,248.53],[196.35,250.17],[197.64,250.15],[198.75,249.54],[199.45,248.36],[199.55,247.19],[199.14,246.03],[197.91,245.01],[192.59,243.03],[195.7,228.71],[196.07,220.09],[200.49,220.47],[202.06,220.52],[203.57,220.3],[204.63,219.15],[205.22,217.66],[205.15,216.25],[204.42,215.22],[203.13,214.39],[197.1,213.81],[196.38,205.74],[196.02,201.68],[195.73,198.41],[195.44,197.22],[194.9,192.28],[201.2,190.92],[202.18,190.15],[202.77,189.08],[202.91,187.8],[202.53,186.61],[201.56,185.52],[200.12,184.98],[194.02,185.67],[191.91,165.02],[197.97,165.33],[198.96,165.08],[199.91,164.46],[200.55,163.67],[200.96,162.49],[200.83,160.92],[200.09,159.69],[198.83,158.84],[192.96,158.58],[197.86,136.29],[204.23,137.42],[205.5,137.22],[206.52,136.63],[207.34,135.61],[207.7,134.42],[207.59,133.14],[207.04,132.02],[206.08,131.17],[199.66,130.03],[201.55,117.58],[202.65,108.27],[208.46,109.53],[210.35,109.9],[211.61,109.49],[212.47,108.75],[213.12,107.5],[213.21,106.43],[212.92,105.31],[212.37,104.48],[211.18,103.67],[203.11,101.78],[208.32,80.03],[214.42,80.88],[215.66,80.48],[216.74,79.46],[217.22,78.37],[217.19,76.91],[216.82,76.01],[215.76,74.94],[209.53,73.61],[215.7,52.49],[221.7,53.78],[223.62,53.58],[224.63,52.88],[225.35,51.78],[225.58,50.74],[225.32,49.32],[224.57,48.23],[223.61,47.59],[217.76,46.09],[223.53,23.86],[228.71,24.6],[229.78,24.87],[231.12,24.68],[232.22,23.95],[232.95,22.74],[232.96,20.83],[232.25,19.63],[230.95,18.8],[224.67,17.18],[224.42,-3.72],[231.02,-4.87],[232.16,-5.55],[232.91,-6.77],[233.06,-7.94],[232.84,-8.89],[232.0,-10.03],[230.69,-10.67],[229.23,-10.62],[223.64,-9.55],[219.15,-31.0],[219.49,-32.21],[224.54,-29.95],[226.06,-29.72],[227.4,-29.95],[228.69,-30.97],[229.01,-32.43],[228.23,-34.13],[223.25,-37.39],[235.35,-45.32],[237.08,-46.85],[238.45,-49.36],[245.96,-49.27],[247.36,-50.27],[248.24,-51.61],[248.31,-53.07],[248.09,-54.43],[246.98,-55.44],[245.69,-56.07],[239.17,-55.46],[240.39,-60.73],[236.35,-82.92],[238.65,-83.03],[238.16,-92.04],[231.27,-94.49],[227.75,-95.75],[224.62,-87.78],[222.23,-88.7],[219.64,-89.83],[220.62,-94.53],[221.28,-97.73],[213.67,-99.68],[212.28,-118.57],[215.77,-118.88],[217.59,-118.91],[219.2,-119.63],[220.01,-120.64],[220.11,-121.9],[219.71,-123.28],[218.76,-124.2],[216.75,-124.67],[212.43,-124.54],[212.06,-136.12],[210.73,-145.26],[216.79,-146.04],[218.53,-147.14],[218.89,-148.34],[218.8,-149.6],[218.02,-150.83],[217.08,-151.64],[215.7,-151.87],[210.07,-151.4],[209.44,-163.65],[209.49,-172.64],[213.05,-172.76],[215.18,-172.79],[216.86,-173.31],[217.85,-174.21],[218.51,-175.48],[218.24,-177.18],[217.42,-178.17],[216.08,-178.83],[214.65,-179.01],[213.21,-178.92],[210.39,-178.87],[215.21,-198.31],[219.59,-196.52],[220.85,-196.43],[221.75,-196.65],[222.68,-197.27],[223.12,-198.43],[223.3,-199.34],[223.14,-200.39],[222.51,-201.54],[216.73,-203.56],[223.56,-221.01],[230.84,-220.27],[232.04,-220.24],[233.13,-221.01],[233.87,-221.98],[234.3,-223.44],[233.92,-224.8],[233.1,-226.04],[226.76,-227.95],[228.25,-248.7],[233.76,-248.69],[235.01,-249.01],[235.84,-249.63],[236.48,-250.49],[236.47,-251.34],[236.26,-252.09],[235.69,-253.09],[234.48,-253.68],[228.91,-253.64],[231.67,-274.58],[239.08,-274.55],[240.29,-274.77],[241.12,-275.54],[241.66,-276.75],[241.64,-278.01],[241.26,-279.31],[240.55,-280.3],[239.23,-281.08],[232.43,-281.13],[235.43,-301.72],[242.55,-301.38],[243.8,-301.7],[244.74,-302.32],[245.47,-303.49],[245.65,-304.65],[245.33,-305.79],[244.72,-306.79],[243.4,-307.57],[236.29,-308.17],[239.41,-328.09],[246.77,-327.85],[248.17,-328.28],[249.15,-329.15],[249.69,-330.31],[249.77,-331.47],[248.89,-333.02],[247.43,-333.64],[240.6,-334.54],[242.08,-355.55],[249.39,-355.51],[250.64,-356.14],[251.62,-357.41],[251.85,-358.83],[251.67,-360.18],[250.9,-361.22],[249.15,-362.0],[242.38,-361.94],[242.6,-384.48],[247.8,-384.8],[249.21,-384.88],[250.55,-385.2],[251.55,-385.77],[252.38,-386.74],[252.46,-388.15],[252.24,-389.2],[251.48,-390.15],[250.12,-390.63],[242.66,-390.41],[240.68,-411.56],[245.69,-411.54],[246.35,-420.7],[246.02,-422.41],[245.56,-423.55],[244.75,-424.34],[243.19,-424.67],[241.48,-424.34],[240.09,-423.57],[239.27,-421.64],[238.72,-411.88],[218.58,-413.03],[218.63,-419.7],[218.45,-421.06],[217.76,-422.17],[216.77,-422.87],[215.79,-423.13],[214.45,-422.97],[213.37,-422.33],[212.47,-420.91],[211.65,-413.54],[192.4,-420.35],[194.12,-426.89],[194.41,-427.99],[194.32,-429.17],[193.78,-430.3],[193.07,-431.01],[192.08,-431.5],[190.98,-431.64],[189.86,-431.39],[188.46,-430.29],[185.86,-423.11],[168.28,-432.5],[170.65,-439.61],[170.96,-441.04],[170.66,-442.44],[170.24,-443.14],[169.28,-443.99],[168.17,-444.42],[167.21,-444.45],[165.49,-443.78],[164.47,-442.55],[161.67,-436.04],[143.04,-444.52],[146.0,-452.27],[145.95,-453.32],[145.44,-454.54],[144.63,-455.41],[143.63,-455.92],[142.65,-456.08],[141.24,-455.79],[139.81,-454.63],[136.69,-447.85],[117.9,-454.86],[120.07,-461.71],[120.08,-462.56],[119.83,-463.46],[119.51,-464.27],[118.94,-464.91],[118.21,-465.54],[117.26,-465.79],[116.13,-465.79],[115.26,-465.49],[114.48,-464.89],[113.69,-464.01],[111.1,-457.4],[94.81,-462.85],[92.15,-463.73],[93.67,-469.7],[93.62,-470.63],[93.38,-471.54],[92.93,-472.3],[92.14,-472.96],[91.21,-473.3],[90.25,-473.32],[88.75,-472.98],[87.73,-472.09],[85.27,-464.66],[82.04,-465.59],[77.4,-467.5],[78.72,-472.82],[78.76,-473.94],[78.56,-474.91],[78.09,-475.83],[77.19,-476.43],[76.09,-476.7],[74.81,-476.65],[73.54,-476.08],[72.63,-474.94],[70.39,-469.03],[51.57,-474.13],[53.07,-480.37],[53.12,-481.04],[53.03,-481.55],[52.89,-482.04],[52.69,-482.48],[52.36,-482.92],[52.03,-483.29],[51.61,-483.61],[51.05,-483.89],[50.43,-484.08],[49.74,-484.12],[49.03,-484.04],[48.48,-483.85],[47.99,-483.58],[47.57,-483.21],[47.15,-482.73],[46.75,-481.96],[44.55,-475.99],[27.19,-480.25],[28.03,-486.49],[28.06,-487.17],[27.96,-487.72],[27.77,-488.26],[27.43,-488.82],[26.97,-489.29],[26.51,-489.66],[25.86,-489.95],[25.2,-490.06],[24.29,-490.03],[23.45,-489.74],[22.79,-489.29],[22.29,-488.72],[21.85,-487.76],[20.93,-481.56],[1.2,-482.6],[1.97,-489.16],[1.85,-490.0],[1.58,-490.76],[1.23,-491.27],[0.72,-491.83],[0.08,-492.2],[-0.66,-492.48],[-1.34,-492.56],[-1.89,-492.5],[-2.39,-492.4],[-2.79,-492.21],[-3.25,-491.97],[-3.63,-491.66],[-4.03,-491.26],[-4.33,-490.76],[-4.64,-489.83],[-5.97,-482.75],[-24.89,-483.49],[-24.75,-490.44],[-24.92,-491.2],[-25.21,-491.81],[-25.63,-492.34],[-26.05,-492.67],[-26.53,-492.94],[-26.94,-493.09],[-27.4,-493.18],[-27.85,-493.22],[-28.32,-493.15],[-28.77,-493.04],[-29.26,-492.83],[-29.8,-492.45],[-30.15,-492.03],[-30.46,-491.54],[-30.72,-490.75],[-32.03,-483.34],[-48.64,-482.62],[-46.12,-491.95],[-46.12,-492.92],[-46.31,-493.57],[-46.64,-494.2],[-47.06,-494.83],[-47.68,-495.29],[-48.35,-495.6],[-49.28,-495.77],[-50.06,-495.76],[-50.78,-495.52],[-51.54,-495.09],[-52.05,-494.56],[-52.56,-493.65],[-56.0,-484.62],[-51.51,-483.21],[-63.56,-464.6],[-69.68,-466.27],[-70.49,-466.31],[-71.2,-466.18],[-71.85,-465.86],[-72.49,-465.31],[-72.9,-464.57],[-73.05,-463.83],[-73.0,-463.08],[-72.66,-462.25],[-72.24,-461.7],[-71.6,-461.31],[-66.26,-458.65],[-83.99,-420.07],[-85.04,-420.37],[-85.88,-420.5],[-86.5,-420.38],[-87.06,-420.07],[-87.44,-419.72],[-87.72,-419.29],[-87.9,-418.56],[-87.8,-417.77],[-87.46,-417.12],[-86.91,-416.57],[-85.46,-415.87],[-103.66,-384.27],[-104.74,-384.65],[-105.48,-384.77],[-106.3,-384.68],[-106.94,-384.39],[-107.54,-383.9],[-107.91,-383.23],[-108.08,-382.52],[-108.03,-381.65],[-107.78,-381.12],[-107.27,-380.46],[-106.72,-380.05],[-106.0,-379.71],[-105.12,-354.77],[-106.22,-354.65],[-106.8,-354.54],[-107.31,-354.2],[-107.78,-353.73],[-108.04,-353.1],[-108.07,-352.57],[-107.98,-351.96],[-107.73,-351.49],[-107.29,-351.04],[-106.79,-350.71],[-106.09,-350.59],[-104.95,-350.46],[-104.13,-328.8],[-105.15,-325.8],[-105.87,-325.95],[-106.56,-325.99],[-107.14,-325.86],[-107.66,-325.59],[-108.17,-325.11],[-108.53,-324.34],[-108.63,-323.7],[-108.54,-323.07],[-108.19,-322.41],[-107.8,-321.91],[-107.2,-321.59],[-106.52,-321.27],[-115.36,-295.68],[-117.21,-289.91],[-118.2,-290.25],[-119.07,-290.39],[-119.93,-290.0],[-120.5,-289.22],[-120.77,-288.4],[-120.63,-287.28],[-120.07,-286.39],[-119.1,-285.7],[-132.7,-255.03],[-133.63,-255.54],[-134.59,-255.48],[-135.63,-254.98],[-136.17,-254.07],[-136.15,-252.96],[-135.58,-251.92],[-134.35,-251.12],[-145.9,-219.14],[-146.42,-219.77],[-146.99,-220.17],[-147.88,-220.5],[-148.71,-220.55],[-149.49,-220.36],[-150.13,-220.03],[-150.91,-219.27],[-151.34,-218.36],[-151.32,-216.66],[-150.78,-215.64],[-150.04,-214.98],[-149.09,-214.59],[-148.11,-214.54],[-147.11,-214.84],[-159.9,-181.6],[-160.32,-182.27],[-161.11,-182.91],[-162.17,-183.28],[-163.02,-183.26],[-164.18,-182.79],[-165.07,-181.83],[-165.42,-180.78],[-165.38,-179.77],[-164.93,-178.73],[-163.92,-177.81],[-162.67,-177.47],[-161.46,-177.67],[-174.18,-142.78],[-174.9,-143.7],[-175.95,-144.29],[-177.37,-144.38],[-178.71,-143.76],[-179.73,-142.12],[-179.53,-140.19],[-178.47,-138.96],[-177.16,-138.49],[-175.81,-138.65],[-186.83,-107.67],[-188.97,-108.46],[-190.53,-104.1],[-188.51,-103.19],[-189.97,-99.91],[-190.77,-95.86],[-192.48,-96.4],[-204.79,-57.37],[-205.65,-57.56],[-206.55,-57.44],[-207.2,-56.83],[-207.58,-55.87],[-207.56,-54.71],[-207.05,-53.92],[-205.19,-53.44],[-212.92,-19.98],[-214.23,-20.41],[-215.24,-20.35],[-216.13,-19.63],[-216.51,-18.67],[-216.54,-17.41],[-215.62,-16.21],[-213.76,-15.59],[-222.2,11.28],[-223.25,11.09],[-224.35,11.06],[-225.26,11.63],[-225.84,12.54],[-225.77,13.8],[-224.99,14.89],[-223.04,15.31],[-229.1,37.67],[-230.11,37.19],[-231.37,36.91],[-232.21,37.02],[-233.05,37.89],[-233.53,39.21],[-232.9,41.06],[-230.48,42.01],[-236.15,61.76],[-240.03,60.14],[-241.67,66.95],[-242.82,71.69],[-246.26,85.96],[-243.11,86.57],[-248.87,119.8],[-250.25,119.64],[-251.17,119.96],[-251.73,120.54],[-251.97,121.55],[-251.7,122.86],[-251.19,123.54],[-249.92,123.9],[-256.9,158.33],[-257.53,158.02],[-258.71,158.41],[-259.58,158.74],[-260.0,159.95],[-259.86,160.95],[-258.91,162.0],[-257.99,162.33],[-264.35,197.46],[-266.28,197.17],[-267.15,197.55],[-267.78,198.2],[-268.04,199.53],[-267.82,200.9],[-266.76,201.76],[-265.16,201.83],[-271.52,233.45],[-272.77,233.39],[-274.05,233.69],[-274.88,234.81],[-274.92,236.02],[-273.72,237.26],[-272.07,237.47],[-275.54,272.14],[-277.57,272.02],[-278.42,272.74],[-278.8,273.84],[-278.61,275.41],[-277.9,276.26],[-276.56,276.64],[-280.53,301.57],[-281.76,301.45],[-282.42,301.39],[-283.4,301.84],[-284.1,302.68],[-284.24,303.88],[-284.04,304.98],[-282.79,306.06],[-280.92,306.47],[-281.34,307.69],[-282.68,307.42],[-284.71,307.65],[-286.63,308.73],[-287.65,309.93],[-288.47,312.34],[-288.22,314.52],[-287.34,316.19],[-285.7,317.59],[-283.37,318.26],[-285.01,327.72],[-286.73,327.41],[-287.89,327.89],[-288.76,328.93],[-288.93,330.85],[-287.79,332.41],[-285.89,332.81],[-288.83,353.79],[-290.85,353.58],[-292.07,354.22],[-293.01,355.71],[-292.92,357.5],[-291.98,358.8],[-289.63,359.4],[-292.34,378.63],[-294.88,378.57],[-296.85,391.47],[-296.22,392.92],[-294.83,394.2],[-293.12,394.73],[-291.41,394.52],[-290.18,393.85],[-288.99,392.35],[-287.3,382.3],[-270.66,381.49],[-270.57,390.65],[-270.19,392.02],[-269.36,393.31],[-268.01,394.37],[-266.71,394.83],[-265.3,394.9],[-263.82,394.52],[-262.64,393.8],[-261.53,392.47],[-260.92,390.46],[-260.67,380.9],[-240.76,380.58],[-242.26,390.38],[-242.29,391.32],[-241.49,393.31],[-240.56,394.15],[-239.21,394.66],[-237.85,394.64],[-236.19,393.84],[-234.66,391.88],[-230.88,392.44],[-226.99,393.02],[-227.06,394.45],[-226.39,396.06],[-225.39,396.99],[-224.21,397.45],[-222.59,397.42],[-221.16,396.69],[-220.01,394.93],[-217.84,386.22],[-205.23,388.27],[-196.98,391.71],[-198.39,396.91],[-198.46,398.78],[-197.9,399.89],[-196.57,400.87],[-195.19,401.06],[-193.78,400.57],[-192.72,399.41],[-191.05,393.74],[-169.11,400.34],[-170.38,404.77],[-170.72,406.57],[-170.0,408.24],[-168.6,409.19],[-166.99,409.29],[-165.26,408.24],[-164.67,407.18],[-162.99,402.13],[-140.95,406.02],[-141.88,412.4],[-141.5,413.53],[-140.34,415.02],[-138.16,415.29],[-136.91,414.65],[-135.54,412.94],[-134.21,407.02],[-124.96,408.9],[-119.3,409.86]],"cathedral":[[-103.53,412.42],[-103.65,400.93],[-117.64,400.84],[-117.69,381.01],[-104.56,381.03],[-104.61,371.75],[-99.1,371.65],[-99.15,336.8],[-96.85,336.81],[-96.85,338.34],[-90.35,338.36],[-90.33,336.64],[-88.03,336.59],[-88.03,339.86],[-83.88,339.93],[-79.75,339.99],[-79.78,337.94],[-77.43,337.89],[-77.49,340.2],[-71.01,340.38],[-71.03,338.42],[-68.92,338.4],[-68.93,340.42],[-61.04,340.5],[-60.81,370.33],[-61.86,370.36],[-61.85,371.88],[-62.81,371.87],[-66.38,371.85],[-66.42,380.3],[-62.62,380.32],[-60.8,380.32],[-60.7,388.56],[-58.28,388.58],[-58.29,390.67],[-60.06,390.68],[-60.09,398.51],[-58.26,398.51],[-58.27,399.54],[-50.28,399.61],[-50.03,415.88],[-64.88,416.09],[-64.92,419.28],[-65.72,422.59],[-67.33,425.57],[-69.39,428.33],[-72.03,430.95],[-75.67,433.16],[-78.27,434.2],[-80.74,434.8],[-83.64,435.2],[-86.47,435.11],[-89.35,434.69],[-91.68,433.94],[-93.84,432.84],[-95.71,431.63],[-97.31,430.18],[-98.67,428.67],[-100.05,426.87],[-101.18,424.88],[-102.33,422.41],[-103.45,417.29],[-103.53,412.42]],"gates":{"Puerta del Alcázar":{"way":48782584,"nodes":[9,983]},"Puerta del Peso de la Harina (de la Catedral)":{"way":50825431,"nodes":[144,160]},"Puerta de San Vicente":{"way":50825434,"nodes":[132,225]},"Puerta del Carmen":{"way":50825436,"nodes":[99,422]},"Puerta del Puente":{"way":50825438,"nodes":[77,616]},"Puerta del Mariscal":{"way":130585190,"nodes":[118,312]},"Puerta del Rastro":{"way":395310790,"nodes":[33,878]},"Puerta de San Isidro (de la Malaventura)":{"way":408686070,"nodes":[57,780]},"Puerta de la Santa (de Santa Teresa)":{"way":408686073,"nodes":[46,840]}}}""")

RING = np.array(DATA["ring"], float)
I = RING[1:147]                                           # inner face: south end of the cimorro -> around -> north end
O = RING[list(range(147, 1022)) + [0]][::-1]              # outer face, same direction
O_OF = lambda k: 0 if k == 0 else 1022 - k                # ring index of an outer node -> index in O  # noqa: E731
GATES = {n: dict(g, inner=g["nodes"][0] - 1, outer=O_OF(g["nodes"][1])) for n, g in DATA["gates"].items()}
GREAT = ("Puerta del Alcázar", "Puerta de San Vicente")


# ── Ground and heights along the wall ───────────────────────────────────────────────
def smooth(a, k):
    p = np.pad(a, k, mode="edge")
    return np.convolve(p, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")


def runmin(a, k):
    p = np.pad(a, k, mode="edge")
    return np.array([p[i:i + 2 * k + 1].min() for i in range(len(a))])


def profile():
    """Points every 5 m along the inner face, and the IGN ground inside, under and outside the wall there."""
    P = [I[0]]
    for a, b in zip(I, I[1:]):
        k = max(1, int(round(np.linalg.norm(b - a) / 5.0)))
        P += [a + (b - a) * (j + 1) / k for j in range(k)]
    P = arr(P)
    t = np.gradient(P, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    n[(n * P).sum(1) < 0] *= -1
    g = lambda d: arr([gy(*q) for q in P + n * d])                                      # noqa: E731
    return P, g(-1.5), g(1.5), np.minimum(g(4.0), g(6.0))


PX, G_IN, G_W, G_OUT = profile()
PS = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PX, axis=0), axis=1))]
WALK = smooth(np.maximum(smooth(G_OUT, 3) + WALK_ABOVE, smooth(G_IN, 2) + 2.2), 3)
FOOT = runmin(np.minimum(np.minimum(G_IN, G_W), G_OUT), 2)
BOT = FOOT - FOUND


def s_of(P):
    """Arc length along the inner face of the nearest point of the profile line."""
    P = np.asarray(P, float).reshape(-1, 2)[:, None, :]
    A, B = PX[:-1][None], PX[1:][None]
    AB = B - A
    t = np.clip(((P - A) * AB).sum(-1) / (AB * AB).sum(-1), 0, 1)
    d = ((P - (A + AB * t[..., None])) ** 2).sum(-1)
    k = d.argmin(1)
    return PS[k] + t[np.arange(len(k)), k] * (PS[k + 1] - PS[k])


def at(P, arr):
    return np.interp(s_of(P), PS, arr)


# ── Geometry helpers ────────────────────────────────────────────────────────────────────────────────────────
def seg_dist(p, L):
    a, b = L[:-1], L[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    q = a + ab * t[:, None]
    return np.linalg.norm(p - q, axis=1).min()


def seg_normals(L, toward=None, away=None):
    """Unit normals of the segments of an open polyline, all on the same side: the side of `toward` (a point),
    or the side away from `away`."""
    t = np.diff(L, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    mid = (L[:-1] + L[1:]) / 2
    ref = (toward - mid) if toward is not None else (mid - away)
    w = np.linalg.norm(L[1:] - L[:-1], axis=1)
    if ((n * ref).sum(1) * w).sum() < 0:
        n = -n
    return n


def offset_open(L, n, d, limit=0.35):
    """Offset an open polyline by d along its segment normals n (mitred joints)."""
    out = []
    for i in range(len(L)):
        if i == 0:
            m, k = n[0], 1.0
        elif i == len(L) - 1:
            m, k = n[-1], 1.0
        else:
            m = n[i - 1] + n[i]
            lm = np.linalg.norm(m)
            if lm < 1e-6:
                m, k = n[i], 1.0
            else:
                m = m / lm
                k = 1.0 / max(float(np.dot(m, n[i])), limit)
        out.append(L[i] + m * d * k)
    return np.array(out)


def resample(L, flags, maxlen):
    """Split segments longer than maxlen; flags (one per segment) are carried to the pieces."""
    P, F = [L[0]], []
    for i in range(len(L) - 1):
        a, b = L[i], L[i + 1]
        k = max(1, int(math.ceil(np.linalg.norm(b - a) / maxlen)))
        for j in range(1, k + 1):
            P.append(a + (b - a) * j / k)
            F.append(flags[i])
    return np.array(P), np.array(F, bool)


def strip(L, ybot, ytop, n, col, smooth_deg=32.0):
    """Vertical faces along an open polyline L from ybot to ytop (arrays per vertex), facing the 2D normals n
    (one per segment). Vertices are shared across gentle bends (smooth shading), split at sharp corners."""
    L = np.asarray(L, float)
    v, f, sharp = [], [], [False]
    t = np.diff(L, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    for i in range(1, len(L) - 1):
        sharp.append(float(np.dot(t[i - 1], t[i])) < math.cos(math.radians(smooth_deg)))
    sharp.append(False)
    idx_end = {}                                           # vertex index of (point i) for the segment that ends there
    for i in range(len(L) - 1):
        for j in (i, i + 1):
            if j == i and (i in idx_end) and not sharp[i]:
                continue
        # start vertices of this segment
        if i in idx_end and not sharp[i]:
            a0, a1 = idx_end[i]
        else:
            a0 = len(v); v.append((L[i][0], ybot[i], L[i][1])); a1 = len(v); v.append((L[i][0], ytop[i], L[i][1]))
        b0 = len(v); v.append((L[i + 1][0], ybot[i + 1], L[i + 1][1])); b1 = len(v); v.append((L[i + 1][0], ytop[i + 1], L[i + 1][1]))
        idx_end[i + 1] = (b0, b1)
        V = np.array(v)
        fn = np.cross(V[b0] - V[a0], V[b1] - V[a0])
        if fn[0] * n[i][0] + fn[2] * n[i][1] >= 0:
            f += [(a0, b0, b1), (a0, b1, a1)]
        else:
            f += [(a0, b1, b0), (a0, a1, b1)]
    return Mesh(v, f, col)


def ribbon(A, B, ya, yb, col):
    """Near-horizontal quads between two matching polylines (parapet tops), facing up."""
    v, f = [], []
    for i in range(len(A) - 1):
        o = len(v)
        P = [(A[i][0], ya[i], A[i][1]), (A[i + 1][0], ya[i + 1], A[i + 1][1]), (B[i + 1][0], yb[i + 1], B[i + 1][1]), (B[i][0], yb[i], B[i][1])]
        v += P
        fn = np.cross(np.subtract(P[1], P[0]), np.subtract(P[2], P[0]))
        f += [(o, o + 1, o + 2), (o, o + 2, o + 3)] if fn[1] >= 0 else [(o, o + 2, o + 1), (o, o + 3, o + 2)]
    return Mesh(v, f, col)


def flat_cap(poly, y, col):
    """A horizontal polygon (y scalar or a function of the points), facing up."""
    pts, tris = triangulate([tuple(p) for p in poly])
    ys = y(pts) if callable(y) else np.full(len(pts), float(y))
    V = np.stack([pts[:, 0], ys, pts[:, 1]], 1)
    a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    up = np.cross(b - a, c - a)[:, 1] >= 0
    tris = np.where(up[:, None], tris, tris[:, ::-1])
    return Mesh(V, tris, col)


def merlons(C, T, y0, y1, dep, col, w=MER_W, cap=MER_CAP):
    """Merlons (box + pyramidal cap) centred at C (n,2) along tangents T, from y0 to y1 (arrays), dep deep."""
    C, T = np.asarray(C, float), np.asarray(T, float)
    if not len(C):
        return Mesh()
    N = np.stack([T[:, 1], -T[:, 0]], 1)
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    Q = np.stack([C + T * (sx * w / 2) + N * (sz * dep / 2) for sx, sz in corners], 1)       # (n,4,2)
    V, F = [], []
    n = len(C)
    for k in range(4):
        p, q = Q[:, k], Q[:, (k + 1) % 4]
        quadv = np.stack([np.c_[p[:, 0], y0, p[:, 1]], np.c_[q[:, 0], y0, q[:, 1]],
                          np.c_[q[:, 0], y1, q[:, 1]], np.c_[p[:, 0], y1, p[:, 1]]], 1)
        V.append(quadv)
    apex = np.c_[C[:, 0], y1 + cap, C[:, 1]][:, None, :]
    for k in range(4):
        p, q = Q[:, k], Q[:, (k + 1) % 4]
        V.append(np.concatenate([np.c_[p[:, 0], y1, p[:, 1]][:, None], np.c_[q[:, 0], y1, q[:, 1]][:, None], apex], 1))
    # faces with local indices: 4 quads (16 verts) then 4 triangles (12 verts)
    allv = np.concatenate(V, 1)                                                                  # (n,28,3)
    loc = []
    for k in range(4):
        o = 4 * k
        loc += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
    for k in range(4):
        o = 16 + 3 * k
        loc.append((o, o + 1, o + 2))
    loc = np.array(loc)
    ctr = np.c_[C[:, 0], (y0 + y1) / 2, C[:, 1]]
    a, b, c = allv[:, loc[:, 0]], allv[:, loc[:, 1]], allv[:, loc[:, 2]]
    fn = np.cross(b - a, c - a)
    outw = ((a + b + c) / 3 - ctr[:, None, :])
    flip = (fn * outw).sum(-1) < 0                                                               # (n,12)
    faces = np.broadcast_to(loc, (n, len(loc), 3)).copy()
    faces[flip] = faces[flip][:, ::-1]
    faces = faces + (np.arange(n) * 28)[:, None, None]
    cols = np.repeat(np.clip(np.asarray(col) * (1 + rng.normal(0, 0.045, (n, 1))), 0, 1), 28, 0)
    return Mesh(allv.reshape(-1, 3), faces.reshape(-1, 3), cols)


def place_along(L, keep, pitch=MER_PITCH, start=0.55):
    """Centres and tangents every `pitch` metres along the runs of segments of L where keep is True."""
    C, T = [], []
    i = 0
    while i < len(L) - 1:
        if not keep[i]:
            i += 1
            continue
        j = i
        while j < len(L) - 1 and keep[j]:
            j += 1
        R = L[i:j + 1]
        seg = np.linalg.norm(np.diff(R, axis=0), axis=1)
        s = np.r_[0, np.cumsum(seg)]
        if s[-1] > MER_W + 0.3:
            n = int((s[-1] - MER_W - 2 * 0.1) // pitch) + 1
            used = (n - 1) * pitch
            for k in range(n):
                sk = (s[-1] - used) / 2 + k * pitch
                m = min(np.searchsorted(s, sk, side="right") - 1, len(seg) - 1)
                u = (sk - s[m]) / max(seg[m], 1e-9)
                C.append(R[m] + (R[m + 1] - R[m]) * u)
                T.append((R[m + 1] - R[m]) / max(seg[m], 1e-9))
        i = j
    return np.array(C).reshape(-1, 2), np.array(T).reshape(-1, 2)


def face(a, b, out):
    """The frame of the wall from a to b that looks towards `out` (a direction): (frame, length)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    if -d[1] * out[0] + d[0] * out[1] < 0:
        a, b = b, a
    return A.side(tuple(a), tuple(b)), float(np.linalg.norm(d))


def courses(L, bot, top, n, col, sd=32.0):
    """A wall face in three rows of its own tone: the big greyer blocks of the foot, the middle, the lighter top."""
    foot = bot + FOUND
    h = np.maximum(top - foot, 1.0)
    y1, y2 = np.minimum(foot + 0.30 * h, top - 0.2), np.minimum(foot + 0.72 * h, top - 0.1)
    k = rng.uniform(0.96, 1.04)
    for a, b, c in ((bot, y1, FOOT_C), (y1, y2, col * 0.985), (y2, top, col * 1.03)):
        A.mesh(RUB, strip(L, a, b, n, np.clip(c * k * rng.uniform(0.975, 1.025), 0, 1), sd))


# ── Towers ───────────────────────────────────────────────────────────────────────
def find_towers():
    dO = np.array([seg_dist(p, I) for p in O])
    bump = dO > BUMP
    bump[836] = False                     # a corner of the wall north of the Peso de la Harina, not a tower
    groups, cur = [], None
    for i, b in enumerate(bump):
        if b and cur is None:
            cur = [i, i]
        elif b:
            cur[1] = i
        elif cur is not None:
            groups.append(cur); cur = None
    if cur:
        groups.append(cur)
    splits = {g["outer"]: name for name, g in GATES.items()}
    towers = []
    for a, b in groups:
        i0, i1 = a - 1, min(b + 1, len(O) - 1)
        cut = [k for k in splits if i0 < k <= i1 - 1]
        if not cut:
            spans = [(i0, i1)]
        elif cut[0] - 1 <= i0:            # the passage is at the foot of the tower
            spans = [(cut[0], i1)]
        else:
            spans = [(i0, cut[0] - 1), (cut[0], i1)]
        if cut and splits[cut[0]] == "Puerta de San Vicente":
            spans[1] = (cut[0] + 2, i1)       # the wall of the gate is drawn in three straight pieces
        for j0, j1 in spans:
            towers.append({"i0": j0, "i1": j1, "gate": splits[cut[0]] if cut and splits[cut[0]] in GREAT else None,
                           "end": j1 == len(O) - 1})
    return towers


def chaikin(P, it=2):
    """Round the corners of an open polyline (the ends stay where they are)."""
    P = np.asarray(P, float)
    for _ in range(it):
        if len(P) < 3:
            return P
        Q = [P[0]]
        for i in range(len(P) - 1):
            a, b = P[i], P[i + 1]
            if i > 0:
                Q.append(0.75 * a + 0.25 * b)
            if i < len(P) - 2:
                Q.append(0.25 * a + 0.75 * b)
        Q.append(P[-1])
        P = np.array(Q)
    return P


def thin(P, tol):
    """Drop the points of a line that add less than tol to its shape."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return P
    a, ab = P[0], P[-1] - P[0]
    ln = np.linalg.norm(ab)
    d = np.abs(ab[0] * (P - a)[:, 1] - ab[1] * (P - a)[:, 0]) / ln if ln > 1e-9 else np.linalg.norm(P - a, axis=1)
    k = int(d.argmax())
    return np.vstack([thin(P[:k + 1], tol)[:-1], thin(P[k:], tol)]) if d[k] > tol else P[[0, -1]]


def tower_poly(t):
    arc = O[t["i0"]:t["i1"] + 1]
    if len(arc) > 7:                      # the OSM bump, its corners rounded (cubos are D-shaped)
        arc = thin(chaikin(arc, 1), 0.07)
    if t["end"]:                          # the tower at the north end of the cimorro: closed on the inner face
        return arc, np.vstack([arc, I[-1:]])
    a, b = arc[0], arc[-1]
    ch = b - a
    n = np.array([ch[1], -ch[0]]) / max(np.linalg.norm(ch), 1e-9)
    mid = (a + b) / 2
    if np.dot(n, arc.mean(0) - mid) > 0:  # point away from the bump (towards the town)
        n = -n
    return arc, np.vstack([arc, b + n * TOWER_BACK, a + n * TOWER_BACK])


def tower(k, t):
    arc, poly = tower_poly(t)
    ctr = poly.mean(0)
    walk = float(at(ctr[None], WALK)[0])
    a, b = arc[0], arc[-1]
    ch = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    depth = max(abs(ch[0] * (p - a)[1] - ch[1] * (p - a)[0]) for p in arc)
    r = np.random.default_rng(500 + k)
    front = min(gy(*p) for p in arc)
    if t["gate"]:
        terrace = float(at(arc[len(arc) // 2][None], G_OUT)[0]) + 17.6
    elif k in BRIDGE:
        terrace = walk + 6.2                                       # the towers of the bridge gate
    elif len(arc) <= 7:
        terrace = walk + (0.8 if k == 57 else 1.6)                 # the square towers of the Carmen
    elif depth > 6.0:
        terrace = max(walk + r.uniform(2.5, 3.9), front + 11.8)
    else:
        terrace = walk + r.uniform(1.0, 1.7)
    bot = np.full(len(arc), min(front, float(at(poly, FOOT).min())) - FOUND)
    ptop = terrace + PARAPET
    n_out = seg_normals(arc, away=ctr)
    one = np.ones(len(arc))
    body, d = arc, 0.0
    if k == 6:                                                     # the machicolated corner tower
        d = 0.55
    courses(arc, bot, one * (ptop if not d else terrace - 1.3), n_out, GRANITE * r.uniform(0.965, 1.035))
    if d:
        body = offset_open(arc, n_out, d)
        A.mesh(RUB, strip(body, one * (terrace - 1.3), one * ptop, n_out, GRANITE * 1.02))
        u = ribbon(arc, body, one * (terrace - 1.3), one * (terrace - 1.3), DRESS * 0.7)
        u.f = u.f[:, ::-1]
        A.mesh(DRS, u)
        C, Tn = place_along(offset_open(arc, n_out, 0.26), np.ones(len(arc) - 1, bool), pitch=0.95)
        A.mesh(DRS, merlons(C, Tn, one[0] * np.full(len(C), terrace - 2.2), np.full(len(C), terrace - 1.3), 0.52, DRESS, w=0.36, cap=0.0))
    back = np.vstack([arc[-1:], poly[len(arc):], arc[:1]])
    m = len(back)
    A.mesh(RUB, strip(back, np.full(m, walk - 2.5 if not t["end"] else bot[0]), np.full(m, terrace + 0.35), seg_normals(back, away=ctr), GRANITE, smooth_deg=1))
    A.mesh(WLK, flat_cap(poly, terrace, WALK_C))
    arc_in = offset_open(body, -n_out, PAR_T)
    A.mesh(RUB, strip(arc_in, one * terrace, one * ptop, -n_out, GRANITE * 0.97))
    A.mesh(RUB, ribbon(body, arc_in, one * ptop, one * ptop, GRANITE * 1.03))
    for p, q, tt in ((body[0], arc_in[0], body[1] - body[0]), (body[-1], arc_in[-1], body[-2] - body[-1])):
        A.add(RUB, [(p[0], terrace, p[1]), (q[0], terrace, q[1]), (q[0], ptop, q[1]), (p[0], ptop, p[1])], GRANITE, (-tt[0], 0, -tt[1]))
    mid = (body + arc_in) / 2
    C, Tn = place_along(mid, np.ones(len(mid) - 1, bool), pitch=1.6)
    if len(C):
        A.mesh(RUB, merlons(C, Tn, np.full(len(C), ptop - 0.12), np.full(len(C), ptop) + MER_H * r.uniform(0.9, 1.08, len(C)), PAR_T, GRANITE * 1.02))
    if depth > 6.0 and k % 3 == 0 and not d:                         # some keep their row of corbels under the parapet
        band = offset_open(arc, n_out, 0.16)
        A.mesh(DRS, strip(band, one * (terrace - 0.5), one * (terrace - 0.15), n_out, DRESS * 0.86))
        A.mesh(DRS, ribbon(arc, band, one * (terrace - 0.15), one * (terrace - 0.15), DRESS))
    return {"arc": arc, "poly": poly, "terrace": terrace, "walk": walk, "ctr": ctr}


BRIDGE = (37, 38)                                                       # the two towers of the Puerta del Puente


# ── The gates ─────────────────────────────────────────────────────────────────────
def arclen(L):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]


def on(L, s):
    S = arclen(L)
    return arr([np.interp(s, S, L[:, 0]), np.interp(s, S, L[:, 1])])


def nearest(L, p):
    S = arclen(L)
    q = np.arange(0, S[-1], 0.1)
    X = np.c_[np.interp(q, S, L[:, 0]), np.interp(q, S, L[:, 1])]
    return q[np.linalg.norm(X - p, axis=1).argmin()]


def place_gate(L, flags, p, w, nm=""):
    """The stretch of the line, w wide and clear of the towers and of the corners, nearest to the passage."""
    S = arclen(L)
    s0 = nearest(L, p)
    for d in np.arange(0, 14, 0.1):
        for s in (s0 + d, s0 - d):
            a, b = s - w / 2, s + w / 2
            if a < 0 or b > S[-1]:
                continue
            i, j = np.searchsorted(S, a + 1e-6) - 1, np.searchsorted(S, b - 1e-6) - 1
            if flags[i:j + 1].all() and np.linalg.norm(on(L, b) - on(L, a)) > w - 0.08:
                return a, b
    raise ValueError("no room for the gate " + nm)


def insert(L, flags, cuts):
    """The line with the ends of the gates among its points; cuts = {name: (a, b)} in arc length -> the marks."""
    S = arclen(L)
    ends = sorted(e for ab in cuts.values() for e in ab)
    pts = [(s, 0, q) for s, q in zip(S, L)] + [(e, 1, on(L, e)) for e in ends]
    pts = [q for q in pts if q[1] or not any(a - 0.03 < q[0] < b + 0.03 for a, b in cuts.values())]
    pts.sort(key=lambda q: q[0])
    Q = arr([q[2] for q in pts])
    s = arr([q[0] for q in pts])
    F = arr([flags[min(np.searchsorted(S, (u + v) / 2) - 1, len(flags) - 1)] for u, v in zip(s, s[1:])], bool)
    G = [next((nm for nm, (a, b) in cuts.items() if a - 1e-6 <= u and v <= b + 1e-6), None) for u, v in zip(s, s[1:])]
    return Q, F, G


GATE_W = {"Puerta del Alcázar": 3.3, "Puerta de San Vicente": 3.3, "Puerta del Puente": 3.4, "Puerta del Rastro": 3.2, "Puerta del Carmen": 2.6}


def gate_level(name):
    """Paving at the outer and the inner side, and the springing of the passage."""
    g = GATES[name]
    y0, y1 = gy(*O[g["outer"]]), gy(*I[g["inner"]])
    h = 2.9 if name in GATE_W else 2.4
    return y0, y1, max(y0, y1) + h


def passage(name, po, pi, out):
    """The passage from the outer opening (two points) to the inner one: spandrels, jambs, vault, paving."""
    y0, y1, ys = gate_level(name)
    w = float(np.linalg.norm(po[1] - po[0]))
    top = ys + w / 2 + 0.35
    if np.linalg.norm(po[0] - pi[0]) > np.linalg.norm(po[0] - pi[1]):
        pi = pi[::-1]
    a = np.linspace(0, math.pi, 11)
    U, Y = (1 - np.cos(a)) / 2, ys + w / 2 * np.sin(a)
    bots = (y0 - 1.5, y1 - 1.5)
    lo, li = [po[0] + (po[1] - po[0]) * u for u in U], [pi[0] + (pi[1] - pi[0]) * u for u in U]
    mid = (po[0] + po[1] + pi[0] + pi[1]) / 4
    for j in range(10):
        A.add(RUB, [(lo[j][0], Y[j], lo[j][1]), (lo[j + 1][0], Y[j + 1], lo[j + 1][1]), (li[j + 1][0], Y[j + 1], li[j + 1][1]), (li[j][0], Y[j], li[j][1])],
              GRANITE * 0.82, (mid[0] - (lo[j][0] + li[j][0]) / 2, -1.0 if 2 < j < 7 else -0.3, mid[1] - (lo[j][1] + li[j][1]) / 2))
    for e in (0, 1):
        p, q = po[e], pi[e]
        A.add(RUB, [(p[0], bots[0], p[1]), (q[0], bots[1], q[1]), (q[0], ys, q[1]), (p[0], ys, p[1])], GRANITE * 0.86, (mid[0] - p[0], 0, mid[1] - p[1]))
    e = out * 2.2
    A.add(WLK, [(po[0][0] + e[0], y0 + 0.06, po[0][1] + e[1]), (po[1][0] + e[0], y0 + 0.06, po[1][1] + e[1]), (po[1][0], y0 + 0.08, po[1][1]), (po[0][0], y0 + 0.08, po[0][1])], PAVE, (0, 1, 0))
    A.add(WLK, [(po[0][0], y0 + 0.08, po[0][1]), (po[1][0], y0 + 0.08, po[1][1]), (pi[1][0], y1 + 0.08, pi[1][1]), (pi[0][0], y1 + 0.08, pi[0][1])], PAVE, (0, 1, 0))
    A.add(WLK, [(pi[0][0] - e[0], y1 + 0.06, pi[0][1] - e[1]), (pi[1][0] - e[0], y1 + 0.06, pi[1][1] - e[1]), (pi[1][0], y1 + 0.08, pi[1][1]), (pi[0][0], y1 + 0.08, pi[0][1])], PAVE, (0, 1, 0))
    for (p, q), o, yb in ((po, out, bots[0]), (pi, -out, bots[1])):
        fr, L = face(p, q, o)
        with fr:
            for s in (-1, 1):
                P = [(s * w / 2, ys)] + [(s * w / 2 * math.cos(t), ys + w / 2 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 6)[1:]] + [(0.0, top), (s * w / 2, top)]
                A.flat(RUB, P if s < 0 else P[::-1], GRANITE, 0.0)
            o_ = T.op("round", 0.0, w, (y0 if o is out else y1) + 0.1, ys + w / 2, 8)
            T.arch("dovela", o_, 0.55, DRESS, 0.06, edge=0.06)
            if o is out:
                yt = ys + w / 2
                if name in GREAT:                                        # the pediment over the gate
                    A.bx(DRS, -2.1, 2.1, yt + 0.9, yt + 1.15, 0.0, 0.25, DRESS, "xXZYy")
                    A.bx(DRS, -1.7, 1.7, yt + 1.15, yt + 2.0, 0.0, 0.12, DRESS, "xXZY")
                    A.bx(DRS, -1.9, 1.9, yt + 2.0, yt + 2.2, 0.0, 0.25, DRESS, "xXZYy")
                    A.flat(DRS, [(1.6 * math.cos(t), yt + 2.2 + 1.3 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], DRESS * 0.97, 0.1)
                else:                                                    # a coat of arms
                    A.bx(DRS, -0.55, 0.55, yt + 1.1, yt + 2.3, 0.0, 0.1, DRESS * 1.05, "xXZYy")


# ── The wall ──────────────────────────────────────────────────────────────────────
def wall(towers):
    drop, chord_after = set(), set()
    for t in towers:
        if t["end"]:
            drop.update(range(t["i0"] + 1, t["i1"] + 1))
        else:
            drop.update(range(t["i0"] + 1, t["i1"]))
            if t["i0"] != 144:                                     # behind the right-hand block of the Rastro
                chord_after.add(t["i0"])
    keep_idx = [k for k in range(len(O)) if k not in drop]
    Ok = O[keep_idx]
    flags = arr([keep_idx[j] not in chord_after for j in range(len(keep_idx) - 1)])      # True = real face
    Or, Fr = resample(Ok, flags, 6.0)
    Ir, Fi = resample(I, np.ones(len(I) - 1, bool), 6.0)
    co, ci = {}, {}
    for nm, g in GATES.items():
        w = GATE_W.get(nm, 2.8)
        k = g["outer"]
        p = (O[k - 1] + O[k]) / 2 if nm in GREAT else O[k]
        co[nm] = place_gate(Or, Fr, p, w, nm)
        q = on(Or, sum(co[nm]) / 2)
        ci[nm] = place_gate(Ir, Fi, q, w, nm + " (inside)")
    Or, Fr, Go = insert(Or, Fr, co)
    Ir, Fi, Gi = insert(Ir, Fi, ci)
    no, ni = seg_normals(Or, away=np.zeros(2)), seg_normals(Ir, away=np.zeros(2))
    Oin = offset_open(Or, -no, PAR_T)
    for L, F, G, n, up in ((Ir, Fi, Gi, -ni, 0.45), (Or, Fr, Go, no, PARAPET)):        # both faces, open at the gates
        i = 0
        while i < len(L) - 1:
            j = i
            while j < len(L) - 1 and (G[j], F[j]) == (G[i], F[i]) and j - i < 12:
                j += 1
            if F[i]:
                Q, y1 = L[i:j + 1], at(L[i:j + 1], WALK) + up
                if G[i]:
                    ys = gate_level(G[i])[2]
                    A.mesh(RUB, strip(Q, np.full(len(Q), ys + GATE_W.get(G[i], 2.8) / 2 + 0.35), y1, n[i:j], GRANITE))
                else:
                    courses(Q, at(Q, BOT), y1, n[i:j], GRANITE)
            i = j
    wo, wi, wn = at(Or, WALK), at(Ir, WALK), at(Oin, WALK)
    A.mesh(RUB, strip(Oin, wn, wn + PARAPET, -no, GRANITE * 0.97))                       # parapet, walk side
    A.mesh(RUB, ribbon(Or, Oin, wo + PARAPET, wn + PARAPET, GRANITE * 1.03))
    kerb = offset_open(Ir, ni, 0.4)                                                      # the low kerb over the town
    A.mesh(RUB, strip(kerb, at(kerb, WALK), at(kerb, WALK) + 0.45, ni, GRANITE * 0.97))
    A.mesh(RUB, ribbon(Ir, kerb, wi + 0.45, at(kerb, WALK) + 0.45, GRANITE * 1.03))
    ring = [tuple(p) for p in kerb] + [tuple(p) for p in Oin[::-1]]
    A.mesh(WLK, flat_cap(ring, lambda P: at(P, WALK), WALK_C))                           # wall walk
    C, Tn = place_along((Or + Oin) / 2, Fr)
    if len(C):
        yt = at(C, WALK) + PARAPET
        A.mesh(RUB, merlons(C, Tn, yt - 0.35, yt + MER_H * rng.uniform(0.88, 1.08, len(C)), PAR_T, GRANITE * 1.02))
    for nm in GATES:
        i, j = Go.index(nm), Gi.index(nm)
        ie, je = len(Go) - Go[::-1].index(nm), len(Gi) - Gi[::-1].index(nm)
        a, b = Or[i], Or[ie]
        n = no[i]
        passage(nm, (a, b), (Ir[j], Ir[je]), n)
        OUTER[nm] = ((a + b) / 2, n)
    return Or, Fr


OUTER = {}


def bridge(pa, pb, out, ysp, rise, ytop, dep, crown=True):
    """An arch thrown from tower to tower in front of a gate."""
    fr, span = face(pa, pb, out)
    n, e = 14, 1.2
    with fr:
        a = np.linspace(0, math.pi, n + 1)
        X, Y = -span / 2 * np.cos(a), ysp + rise * np.sin(a)
        for w, s in ((0.0, 1), (-dep, -1)):
            for j in range(n):
                P = [(X[j], Y[j], w), (X[j + 1], Y[j + 1], w), (X[j + 1], ytop, w), (X[j], ytop, w)]
                A.add(RUB, P, GRANITE, (0, 0, s))
            A.add(RUB, [(-span / 2 - e, ysp - 0.5, w), (-span / 2, ysp - 0.5, w), (-span / 2, ytop, w), (-span / 2 - e, ytop, w)], GRANITE, (0, 0, s))
            A.add(RUB, [(span / 2 + e, ysp - 0.5, w), (span / 2, ysp - 0.5, w), (span / 2, ytop, w), (span / 2 + e, ytop, w)], GRANITE, (0, 0, s))
        for j in range(n):
            A.add(RUB, [(X[j], Y[j], 0.0), (X[j + 1], Y[j + 1], 0.0), (X[j + 1], Y[j + 1], -dep), (X[j], Y[j], -dep)], GRANITE * 0.85, (0, -1, 0))
        t = 0.6
        Xo, Yo = -(span / 2 + t) * np.cos(a), ysp + (rise + t) * np.sin(a)
        A.strip("dovela", list(zip(Xo, Yo)), list(zip(X, Y)), DRESS, 0.05)
        A.add(WLK, [(-span / 2 - e, ytop, 0), (span / 2 + e, ytop, 0), (span / 2 + e, ytop, -dep), (-span / 2 - e, ytop, -dep)], WALK_C, (0, 1, 0))
        if crown:
            k = max(2, int(span / 1.6))
            for w in (-0.375, -dep + 0.375):
                for i in range(k):
                    u = span * ((i + 0.5) / k - 0.5)
                    A.bx(RUB, u - 0.48, u + 0.48, ytop, ytop + 1.1, w - 0.375, w + 0.375, GRANITE * rng.uniform(0.97, 1.05), "xXzZ")
                    for x0, z0, x1, z1 in ((-1, 1, 1, 1), (1, 1, 1, -1), (1, -1, -1, -1), (-1, -1, -1, 1)):
                        A.add(RUB, [(u + 0.48 * x0, ytop + 1.1, w + 0.375 * z0), (u + 0.48 * x1, ytop + 1.1, w + 0.375 * z1), (u, ytop + 1.55, w)], GRANITE * 1.05, (x0 + x1, 1, z0 + z1))


def great_gate(ta, tb):
    """Two towers joined high up by an arch (Puerta del Alcázar, Puerta de San Vicente)."""
    PA, PB = ta["arc"][1:-1], tb["arc"][1:-1]
    m = (ta["ctr"] + tb["ctr"]) / 2
    out = m / np.linalg.norm(m)
    # the flanks that face each other, half way out
    def flank(t, o):
        P = t["arc"]
        d = np.linalg.norm(P - o["ctr"], axis=1) - 0.9 * ((P - m) @ out)
        return P[d.argmin()]
    del PA, PB
    pa, pb = flank(ta, tb), flank(tb, ta)
    span = float(np.linalg.norm(pb - pa))
    top = min(ta["terrace"], tb["terrace"]) + 0.1
    bridge(pa, pb, out, top - span / 2 - 0.9, span / 2, top, 2.6)


def rastro(built):
    """The gate of the Rastro: the big low arch between its two square blocks, the loggia over it, the tiled roof."""
    c, n = OUTER["Puerta del Rastro"]
    y0 = gate_level("Puerta del Rastro")[0]
    t = arr((-n[1], n[0]))
    fr, _ = face(c - t, c + t, n)
    walk = float(at(c[None], WALK)[0])
    EV = max(walk + 2.6, y0 + 11.6)
    with fr:
        W = 4.6
        L0, L1, D = -W - 6.0, W + 6.0, 3.6                            # the two blocks stand 3.6 m in front of the gate
        for a, b in ((L0, -W), (W, L1)):
            A.bx(RUB, a, b, y0 - FOUND, y0 + 4.0, -3.0, D, FOOT_C, "xXZ")
            A.bx(RUB, a, b, y0 + 4.0, EV, -3.0, D, GRANITE * rng.uniform(0.98, 1.03), "xXzZ")
        ysp, rise = y0 + 4.4, 2.5
        a = np.linspace(0, math.pi, 17)
        X, Y = -W * np.cos(a), ysp + rise * np.sin(a)
        yb = ysp + rise + 0.7
        for j in range(16):
            A.add(RUB, [(X[j], Y[j], D), (X[j + 1], Y[j + 1], D), (X[j + 1], yb, D), (X[j], yb, D)], GRANITE, (0, 0, 1))
            A.add(RUB, [(X[j], Y[j], D), (X[j + 1], Y[j + 1], D), (X[j + 1], Y[j + 1], 0.02), (X[j], Y[j], 0.02)], GRANITE * 0.86, (0, -1, 0))
        T.wall(-W, W, y0 - 1.0, ysp + rise + 0.2, GRANITE * 0.97, None, [T.op("round", 0.0, GATE_W["Puerta del Rastro"], y0 - 1.0, gate_level("Puerta del Rastro")[2] + 1.6, 8)], w=0.1, mat=RUB, course=0)
        T.arch("dovela", T.op("round", 0.0, 3.2, y0 + 0.1, gate_level("Puerta del Rastro")[2] + 1.6, 8), 0.55, DRESS, 0.16, edge=0.06)
        A.strip("dovela", list(zip(-(W + 0.7) * np.cos(a), ysp + (rise + 0.6) * np.sin(a))), list(zip(X, Y)), DRESS, D + 0.06)
        A.bx(DRS, -W - 0.2, W + 0.2, yb, yb + 0.25, 0.0, D + 0.7, DRESS, "xXZYy")            # the loggia
        for k in range(12):
            u = -W + 0.4 + k * (2 * W - 0.8) / 11
            A.bx(DRS, u - 0.12, u + 0.12, yb - 0.3, yb, D, D + 0.6, DRESS * 0.95, "xXZy")
        A.rect("stucco", -W, W, yb + 0.25, EV, PLAS * 0.75, 0.8)
        for k in range(5):
            u = -W + 0.25 + k * (2 * W - 0.5) / 4
            A.prism(DRS, 0.17, 0.15, yb + 0.25, EV - 0.65, DRESS, 8, u, D + 0.3, "")
            A.bx(DRS, u - 0.24, u + 0.24, EV - 0.65, EV - 0.4, D + 0.06, D + 0.54, DRESS, "xXzZy")
        A.bx("madera", -W, W, EV - 0.4, EV, D + 0.1, D + 0.5, WOOD, "zZy")
        for u in np.arange(-W + 0.1, W, 0.24):
            A.rect("hierro", u - 0.02, u + 0.02, yb + 0.25, yb + 1.25, DARK, D + 0.45)
        A.bx("hierro", -W, W, yb + 1.22, yb + 1.28, D + 0.42, D + 0.48, DARK, "zZY")
        for u in (-W - 3.4, W + 3.4):
            A.rect("vidrio", u - 0.5, u + 0.5, EV - 1.9, EV - 0.7, DARK, D + 0.03)
            T.arch(DRS, T.op("flat", u, 1.0, EV - 1.9, EV - 0.7), 0.18, DRESS, D + 0.06, edge=0.05)
        A.up("teja", [(L0 - 0.4, EV - 0.02, D + 0.9), (L1 + 0.4, EV - 0.02, D + 0.9), (L1 + 0.4, EV + 1.75, -0.3), (L0 - 0.4, EV + 1.75, -0.3)], ROOF)
        A.up("teja", [(L0 - 0.4, EV + 1.75, -0.3), (L1 + 0.4, EV + 1.75, -0.3), (L1 + 0.4, EV + 0.3, -3.4), (L0 - 0.4, EV + 0.3, -3.4)], ROOF * 0.96)
        for u in (L0, L1):
            A.add(RUB, [(u, EV, D), (u, EV, -3.0), (u, EV + 0.45, -3.0), (u, EV + 1.7, -0.3)], GRANITE, (u, 0, 0))


def carmen():
    """The brick belfry of the vanished convent of the Carmen, standing on the wall beside its gate."""
    x, z = 221.4, -85.7
    y = float(at(arr([[x, z]]), WALK)[0])
    with A.at(157, x, z):                                              # facing the slope, over the gate
        A.bx(RUB, -3.6, 3.6, y - 1.0, y + 2.6, -1.0, 1.0, GRANITE, "xXzZY")
        A.bx(DRS, -3.7, 3.7, y + 2.6, y + 2.85, -1.1, 1.1, DRESS, "xXzZY")
        H = y + 2.85

        def tier(w, y0, y1, ops, th):
            for s in (0, 180):
                with A.at(s):
                    T.wall(-w, w, y0, y1, PLAS * 1.02, None, ops, w=th, mat="stucco", course=0)
                    for o in ops:
                        T.arch("ladrill", o, 0.26, BRK, th + 0.05, edge=0.05)
                        if s == 0:
                            T.reveal("ladrill", o, 2 * th, BRK * 0.92, None, th)
                    for u in (-w + 0.28, w - 0.28):
                        A.bx("ladrill", u - 0.28, u + 0.28, y0, y1, th, th + 0.1, BRK, "xXZ")
            for s in (-1, 1):
                A.add("ladrill", [(s * w, y0, -th), (s * w, y0, th), (s * w, y1, th), (s * w, y1, -th)], BRK, (s, 0, 0))
            A.bx("ladrill", -w - 0.22, w + 0.22, y1, y1 + 0.32, -th - 0.3, th + 0.3, BRK * 1.04, "xXzZYy")

        tier(3.2, H, H + 2.2, [], 0.62)
        tier(3.1, H + 2.5, H + 7.0, [T.op("round", u, 1.15, H + 3.0, H + 6.2, 6) for u in (-1.75, 0.0, 1.75)], 0.6)
        tier(1.75, H + 7.3, H + 10.4, [T.op("round", 0.0, 1.2, H + 7.7, H + 9.8, 6)], 0.5)
        for s in (-1, 1):
            for w in (0.6, -0.6):
                A.flat("ladrill", ([(s * 1.75, H + 7.3), (s * 3.1, H + 7.3), (s * 1.75, H + 9.2)] if (s > 0) == (w > 0) else [(s * 3.1, H + 7.3), (s * 1.75, H + 7.3), (s * 1.75, H + 9.2)]), BRK, w)
            A.pinnacle(DRS, s * 2.9, 0.0, H + 7.3, 0.4, 1.4, DRESS)
        A.flat("ladrill", [(-1.9, H + 10.7), (1.9, H + 10.7), (0.0, H + 11.9)], BRK, 0.5)
        A.flat("ladrill", [(1.9, H + 10.7), (-1.9, H + 10.7), (0.0, H + 11.9)], BRK, -0.5)
        for s in (-1, 1):
            A.up("teja", [(0, H + 11.95, -0.6), (0, H + 11.95, 0.6), (s * 2.0, H + 10.7, 0.6), (s * 2.0, H + 10.7, -0.6)], ROOF)
        for u, yy in ((-1.75, H + 5.0), (1.75, H + 5.0), (0.0, H + 8.9)):
            A.lat("hierro", [(0.38, yy - 0.7), (0.3, yy - 0.45), (0.2, yy - 0.05), (0.0, yy)], (0.36, 0.33, 0.24), 10, u, 0.0)
        A.limb("hierro", (0, H + 11.9, 0), (0, H + 14.0, 0), 0.05, 0.03, DARK, 6)
        A.bx("hierro", -0.4, 0.4, H + 13.2, H + 13.28, -0.03, 0.03, DARK, "zZYy")


def rocks(Or, Fr):
    """The granite outcrops the wall of the south and of the north stands on."""
    r = np.random.default_rng(7)
    V, F = [], []
    n = 0
    for i in range(len(Or) - 1):
        a, b = Or[i], Or[i + 1]
        x = (a[0] + b[0]) / 2
        L = np.linalg.norm(b - a)
        if not Fr[i] or L < 3 or not ((x < -120 and r.random() < 0.55) or (x > 195 and r.random() < 0.3)):
            continue
        t = (b - a) / L
        nn = arr((t[1], -t[0]))
        if nn @ a < 0:
            nn = -nn
        for _ in range(2):
            q = a + t * r.uniform(0.8, L - 0.8) + nn * r.uniform(-0.1, 0.5)
            if min(np.linalg.norm(q - OUTER[g][0]) for g in OUTER) < 9:
                continue
            m, h, w = 7, r.uniform(0.5, 1.9), r.uniform(1.0, 2.4)
            y = gy(*q)
            low = [(q[0] + w * 1.25 * math.cos(6.283 * k / m) * abs(t[0]) + 0.8 * w * math.cos(6.283 * k / m) * abs(t[1]), y - 1.0,
                    q[1] + w * 1.25 * math.sin(6.283 * k / m) * abs(t[1]) + 0.8 * w * math.sin(6.283 * k / m) * abs(t[0])) for k in range(m)]
            hi = [(q[0] + (p[0] - q[0]) * r.uniform(0.55, 0.8), y + h * r.uniform(0.5, 0.9), q[1] + (p[2] - q[1]) * r.uniform(0.55, 0.8)) for p in low]
            c = ROCK * r.uniform(0.93, 1.07)
            for k in range(m):
                k1 = (k + 1) % m
                o = ((low[k][0] + low[k1][0]) / 2 - q[0], 0.4, (low[k][2] + low[k1][2]) / 2 - q[1])
                A.add("roca", [low[k], low[k1], hi[k1], hi[k]], c * r.uniform(0.96, 1.04), o)
                A.add("roca", [hi[k], hi[k1], (q[0], y + h, q[1])], c * 1.05, (0, 1, 0))
            n += 1
    del V, F
    return n


def main():
    towers = find_towers()
    built = [tower(k, t) if k not in (16, 17) else None for k, t in enumerate(towers)]
    for name in GREAT:
        great_gate(*[b for t, b in zip(towers, built) if t["gate"] == name])
    Or, Fr = wall(towers)
    rastro(built)
    carmen()
    print("towers", len(towers), "rocks", rocks(Or, Fr))
    A.save(QID, vary=0.10, freq=0.12)


if __name__ == "__main__":
    main()
