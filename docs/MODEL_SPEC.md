# Model specification

*[Leer en español](MODEL_SPEC.es.md)*

Every model in this repository follows the same rules, so that [Offlined](https://www.offlined.org) — or any
other program — can put it in its real place, size and orientation, and take away the generic building that
was drawn there, without manual tweaks.

## 1. Where a model goes

```
models/<Wikidata id>/        e.g. models/Q1140634/  (Puerta de Alcalá, Madrid)
  model.glb                  required — the model
  meta.json                  required — who made it, licence, sources, position, orientation, rights (§4)
  preview.jpg                recommended — a picture of the model, 1280 × 720
```

The Wikidata id (`Q…`) identifies the landmark without depending on any language, and is how Offlined finds
its Wikipedia article in every language. Look it up on [wikidata.org](https://www.wikidata.org): the
landmark must have an article in at least one Wikipedia.

Models built by code keep their script in `model_sources/<Q…>_<name>.py` (see [`tools/meshkit.py`](../tools/meshkit.py)).

## 2. Format

- **glTF 2.0 binary** (`.glb`), one file with everything inside (no external `.bin` or textures).
- Extensions allowed: `KHR_mesh_quantization`, `KHR_texture_transform`, `KHR_materials_emissive_strength`,
  `EXT_texture_webp`. **Not allowed in the repository:** Draco, meshopt and KTX2/Basis compression (contributed
  models stay plain and easy to open). The release adds a meshopt copy of each model by itself
  (`tools/build_release.py` with `tools/meshopt/compress.mjs`: "mo" in the manifest), which Offlined 4.x downloads.
- Materials: PBR metallic-roughness (the glTF default). Vertex colours (`COLOR_0`) are welcome: they cost
  nothing and fit the illustrated look of 3D Map Flight. No lights, cameras or animations.
  The **name of the material** picks the finish Offlined gives it: `concrete` (board marks and pours), `plaster`
  (smooth painted walls, never bricks or ashlar), `slate` (roofs in small overlapping slates), `brick` (thin courses with lime
  joints, also on battered walls; `brick_fluted` adds upright flutes), `rough_ashlar` (big bossed blocks laid dry, with rounded edges), `rubble` (small uneven stones), `voussoirs` (only the grain: the joints are modelled), `marble` (large blocks with thin joints, veins and a different tone for each piece; also right on domes, round towers and floors), `inlay` (dark stone scrolls and flowers set in a pale ground; give it the average grey, which is what shows from far away), `sandstone` (smooth ashlar with thin joints, whatever its colour), `glass`; with any other name the finish follows the colour and the slope (Spanish tiles, lead, ashlar, brick).
- Textures: JPEG, PNG or WebP, **2048 × 2048 px at most**, and no more than two of that size in all.

## 3. Scale, axes and origin

- **Real size, in metres** (1 glTF unit = 1 m).
- **+Y is up.** **The main façade faces +Z** (the glTF "front"). `heading` in `meta.json` says where that
  façade really faces.
- **Origin = on the ground, in the middle of the building** (or of its main body). `position` in
  `meta.json` is the latitude and longitude of that point. `y = 0` is the ground level there.
- **Foundations:** the ground is not flat everywhere. Extend the walls or a plinth a few metres **below
  `y = 0`** (2–5 m; more on a steep slope), so that no gap shows where the terrain is lower than the origin.
  Do not model the surrounding streets or the terrain itself: Offlined draws them from the map.
- Small things that belong to the monument (its railing, steps, a fountain in front) can be included.
- **On a slope or on terraces** (a monastery with its terraced gardens, a castle on a hill): by default Offlined
  levels the ground inside the footprint to its lowest point and sets the model there, which is right for a
  building on flat ground but sinks one on a hillside. Give `"ground": "keep"` in `meta.json`: the terrain is
  left as it is and `y = 0` is set on the ground at `ground_at` (`[x, z]`, default the origin) — pick a point of
  open ground at the level of `y = 0` (a square in front of the main façade), not the middle of the roofs. Then
  every wall, terrace and retaining wall must go down far enough to meet the real terrain.

### 3.1 The terrain in Offlined, and how to make your model sit on it

**How detailed the terrain is.** Offlined draws the ground from elevation data, not from the real hill:

| Where | Data | Detail |
|---|---|---|
| Everywhere | GEBCO 2026 | one height every ~450 m |
| Where the player downloaded the detailed relief of that country | Copernicus GLO-90 | one height every ~90 m |

So anything narrower than a few hundred metres — a ridge, a crag, a cliff, a small hill, a river bluff — comes out
rounded, often tens of metres lower or higher than in reality, and slopes of a few metres do not show at all.
Count on the ground under your model being **±10 m off on any hillside and ±50 m off on a ridge or a cliff**.
Your model cannot rely on the terrain having the right shape; it has to bring the shape that matters.

**Pick one of three ways to sit (`ground` in `meta.json`):**

1. **Flat** (default, `"flatten"`) — a building on flat ground: the ground falls **less than ~5 m** across the
   footprint. Offlined levels the footprint to its lowest point (with a 20 m blend to the terrain around) and sets
   `y = 0` there. Your model: `y = 0` = the ground at the entrance, and walls or a plinth 2–5 m below it.
   *Do not use it for a model that follows a slope* (city walls going down a hill, a palace on a bluff): the
   whole model would be set at the lowest point and sink.
2. **On a slope, on terraces or on a hilltop** (`"ground": "keep"`) — the ground falls more than ~5 m across the
   model, or it stands on a crest. `y = 0` is set on the ground at `ground_at`, and **Offlined reshapes the
   terrain to fit your model**, but only as much as needed: at the model's edge the ground cannot stay below its
   foot (it would be seen floating) and nowhere above what is seen from the sky (courtyards, terraces, roofs). If
   the relief already falls between the two, it is left alone. What moves goes back to the hillside in a short,
   steep ramp of 10–90 m (the game paints it as rock). Whatever your model has below `ground_low` (foundation
   slabs, basements) is taken as buried. What this means for you:
   - **Model the ground you stand on**: squares, terraces, steps, retaining walls, and the rock of the hill where
     it shows. The lowest surface of your model *becomes* the ground — a courtyard without a floor or a terrace
     without its fill leaves a hole where the coarse terrain shows through.
   - **On a crest or a cliff, add a rock skirt** 20–50 m below the lowest ground (`ground_low`): the ramp then
     starts from rock, and the steep sides look like a mountain, not like a grassy bank.
   - Set `ground_low` to the lowest real ground around the model (the web viewer draws its floor there).
3. **Not touching the terrain** (`"ground": "keep"` and `"ground_fit": false`) — bridges, dams, piers,
   anything standing over water or over a void: the terrain is left exactly as it is (fitting it would raise
   the ground up to the deck).

**The real ground of its area.** `python tools/terrain.py Q…` saves in `terrain.json` the detailed terrain around it (IGN MDT05 in Spain, 3DEP in the USA, GEDTM30 elsewhere) and `python tools/review_ground.py Q…` tells how much your model floats or is buried on it (report for all of them in [GROUND_REVIEW.md](GROUND_REVIEW.md)).

**Common mistakes** (`tools/validate.py` warns about them):
- A model whose base goes far below `y = 0` (it follows a slope) left on **flat**: it sinks. Use `keep`.
- A `keep` model whose base has large holes inside its outline.
- A bridge or anything over water without `"ground_fit": false`.
- `y = 0` that is not the real ground at `ground_at` (for example the floor of a raised terrace, or a roof).

### 3.2 Seated models (the way forward)

The building never bends to fit the ground. Instead, the model is made **on the real ground of its area** and
`tools/seat.py` adds what takes up any difference left. Every landmark is seated; bridges and dams only where
they stand on the ground (rule 8).

**How Offlined shows a seated model** (`meta.json` has `"seat"` and `"ground_hole"`):
- It puts the model's `terrain.json` into its relief, so the ground around the model is the one it was made on.
- **Inside the outline the ground belongs to the model**: Offlined hides its terrain there (`ground_hole`, the
  outline grown 2 m), only while the model is shown.
- The model is **rigid**: it is set with `y = 0` on the ground at `ground_at`, and nothing in it moves.
- Only the **skirt** moves: a band of 8 m around the outline. Its inner edge is glued to the model's ground and
  never moves. Outwards it reaches the terrain Offlined really draws, over 3 to 8 m, and goes on 15 cm under it.

**Rules for making one**
1. Get the ground first: `python tools/terrain.py Q…` (IGN MDT05 in Spain, 3DEP in the USA, GEDTM30 elsewhere),
   and build on it. `"ground": "keep"` and `ground_at` in `meta.json`. It must reach past the whole model, its
   skirt and 200 m more (where Offlined blends it into its own relief): for a model wider than about 2 km set
   `"terrain_radius"` (metres, default 1200). `seat.py` stops and tells you the value when it falls short.
2. Model only what is built, plus the ground **inside** the precinct (paving, courtyards, gardens). No hillsides or
   fields around it: that is the map's.
3. Each part stands at its real height. Where the ground under the model falls more than ~2 m, split it into rigid
   pieces at their own levels (terraces with retaining walls), never one tilted building.
4. Walls go down to the ground under them. `seat.py` adds a plinth wherever the model stays above its edge, down
   to 1 m under the ground there.
   Name natural rock nodes `rock…`: under them that plinth is rock too (`seat_rock`), and where the rim of the rock
   (4 m) lies more than 0.2 m under the terrain, the terrain is what shows.
5. The whole outline needs a floor (open courtyards included). `seat.py` lays one on `terrain.json` wherever
   nothing of the model covers the ground it hides (within 2.5 m of the outline that filling belongs to the skirt,
   so it follows the terrain). A space the model closes in counts as a courtyard when it is
   under 10,000 m² or the model covers most of it. A bigger open precinct (a park inside walls, a town inside its
   walls) stays the map's terrain, and the skirt runs along its inner edge too.
6. Run `python tools/seat.py Q…` after the generator and after `terrain.py`. It adds the nodes `seat_floor`,
   `seat_plinth` and `seat_skirt`, plus `seat` and `ground_hole` in `meta.json`. Running it again replaces them.
   It also lays a floor under trees, arches and porches (anything reached from outside without crossing a wall) and
   closes the steps between two grounds of different height, also under a wall between them: open, the sky showed through the ground.
   The check runs on a 0.5 m raster and must pass: no hidden ground uncovered, and the skirt edge within 0.2 m
   of the terrain.
7. Budget for the seat: 20,000 triangles on top of the model's own limit, or whatever the model leaves up to
   150,000 if that is more. Long outlines get fewer columns automatically.
8. Bridges, dams and piers (`"ground_fit": false`) are seated **only where they stand on the ground**: their
   abutments, the piers on land, the anchorages, the wings of a dam. `seat.py` takes as outline only what stands
   within 2.5 m of `terrain.json`, so the deck and the arches over the river or the valley stay out of it and
   nothing hides the water under them. This needs a bare-earth `terrain.json` (IGN MDT05, USGS 3DEP): terrain
   tiles and SRTM measure the surface, the deck and the water raised by the piers included, so a bridge or dam
   on them is left unseated (§3.1). When the map Offlined draws and the real ground do not match around a bridge
   (the Golden Gate: OpenStreetMap water where 3DEP has the hills of its north end), it may stay unseated with
   `"seat_skip": "why"` in `meta.json`.
9. Offlined clears the map around a bridge or dam: every generated building that touches its footprint (not only
   those whose centre falls inside) and every waterway that runs along it (an aqueduct's channel). A river that
   only passes under it stays.

## 4. `meta.json`

```json
{
  "id": "Q1140634",
  "name": "Puerta de Alcalá",
  "heading": 80.6,
  "position": { "lat": 40.419986, "lon": -3.688725, "source": "https://www.openstreetmap.org/way/174805987" },
  "authors": [{ "name": "Your Name", "url": "https://github.com/you" }],
  "license": "CC-BY-4.0",
  "rights": { "status": "public_domain", "architects": [{ "name": "Francesco Sabatini", "died": 1797 }], "built": 1778 },
  "sources": [{ "title": "Elevation drawing", "url": "https://…" }],
  "triangles": 17838,
  "notes": "Anything worth knowing."
}
```

| Key | Required | Meaning |
|---|---|---|
| `id` | yes | The Wikidata id, the same as the folder name. |
| `name` | yes | Its usual name (any language; the Wikipedia titles come from Wikidata). |
| `heading` | yes | Where the **main façade** (+Z in the file) faces, in degrees clockwise from north (0 = north, 90 = east). |
| `position` | yes | `lat`, `lon` of the origin, and a `source` (an OpenStreetMap element, a survey, an orthophoto…). |
| `authors` | yes | Everyone who made it, `{name, url?}`. Offlined shows them on the model's card, with the number of models each one has in the project. |
| `license` | yes | `CC-BY-4.0` or `CC0-1.0`. Nothing else is accepted (see [NOTICE](../NOTICE.md)). |
| `rights` | yes | `status`: `public_domain` or `protected`; `architects`: `[{name, died?, wikidata?}]`; `built` (year); `note`. See [NOTICE § Buildings and copyright](../NOTICE.md#buildings-and-copyright). |
| `sources` | yes | The plans, photos, surveys or measurements you used. At least one. |
| `footprint` | no | The area, seen from above, where Offlined clears the generated buildings, trees and street furniture: `[[x, z], …]` in metres in the model's own axes. By default, the outline of the model seen from above plus 1 m. Give it for buildings with courtyards or L shapes, where the default would also clear a neighbour. |
| `ground` | no | `"flatten"` (default): Offlined levels the ground inside the footprint to its lowest point and sets the model there. `"keep"`: the terrain is left as it is, for models on a slope or on terraces (§3). |
| `ground_at` | no | With `"ground": "keep"`: `[x, z]` in the model's axes where `y = 0` meets the ground (default `[0, 0]`, the origin). |
| `ground_low` | no | With `"ground": "keep"`: the level (y, ≤ 0) of the lowest ground around the model, e.g. the orchard below a terraced garden. The web viewer and the preview draw their flat ground there, so what stands below `y = 0` can be seen (default 0). Anything below it (foundations, basements) Offlined keeps buried. |
| `ground_elev` | no | The height above sea level (m) of the ground where `y = 0` goes (at `ground_at` with `"keep"`, at the lowest point of the footprint with `"flatten"`), actually measured: a 1–5 m DTM (IGN, USGS 3DEP…) or a survey. Give it where Offlined's relief (90 m, or 450 m where there is no detailed relief) is far off: crests, cliffs, summits. Cite where it comes from in `sources`. |
| `terrain_radius` | no | Half-width (m, 300–5000; default 1200) of the detailed terrain `tools/terrain.py` makes around the model (`terrain.json`). Larger for a monument in the mountains (Machu Picchu: 2500). |
| `surround` | no | The vegetation around it even where the map does not have it: `{"kind": "rainforest" \| "forest" \| "conifer" \| "woodland" \| "holm_oak" \| "palms" \| "garden", "radius": m, "clear"?: m, "density"?: 0–1}`. Offlined paints the ground in that colour and plants those trees in a circle of `radius` (full up to half of it, fading out to the edge), with a clearing of `clear` m next to the model; roads, buildings and water still take them out. Only where it really is like that (Machu Picchu in its mountain forest); not in a city. |
| `around` | no | What the map gets wrong next to the monument, checked on photos or laser data: `{"radius": m, "max_height"?: m, "water"?: "dry" \| "tunnel"}`. `max_height`: the map's buildings in that circle are no taller than this. `"dry"`: a moat or pond drawn with water that has none (only water with no kind in the map, never rivers or lakes). `"tunnel"`: a river or canal that runs underground there (the lines on a negative layer). |
| `terrain_cut` | no | `false` so that `tools/terrain.py` does not cut the building out of a 30 m model (GEDTM30, SRTM): only for models that follow a hill with no building to remove. Default `true`. |
| `terrain_source` | no | `"tiles"`: `tools/terrain.py` takes the AWS Terrain Tiles here instead of GEDTM30. Compare both with `tools/review_ground.py` and keep the one the model sits better on. |
| `terrain_summit` | no | `{"height": m above sea level, "flat": m, "slope": [N, E, S, W], "source"}`: a peak that the 30 m relief misses (Corcovado): `tools/terrain.py` raises it to its published height, falling away with those slopes (metres per metre). |
| `terrain_dam` | no | Dams on a bare-earth relief: `[[[x, z] foot, [x, z] crest, [x, z] shore], …]`, sections along the dam in model metres. The relief takes the dam out as a ramp that climbs its downstream face or sinks the water beside the wall. Between foot and crest `terrain.py` leaves the ground of the foot; between crest and shore (optional), that of the shore. Put the crest point half way through the dam |
| `terrain_lake` | no | With `terrain_dam`: level (m) of the reservoir. The water of the relief from the shore on, up to 4 m under it, goes to that level (surveys join flights with the water at different heights) |
| `terrain_cell` | no | Cell of `terrain.json` in metres (8 or 15 by default); 4 for a thin dam |
| `collision` | no | Only to tune the collision volume, which is made by itself from the model when the release is built: the model turned into boxes (cubes of about 1.5–4 m merged), what a plane can really hit — arches, the space under a bridge deck and the gaps between towers stay open, closed insides are solid. `{"voxel": metres, "close": metres, "add": [[x0, y0, z0, x1, y1, z1], …], "remove": […]}`: cube size, gaps narrower than `close` metres that are closed (default 6: the smallest plane in 3D Map Flight has a span of 8 m, so none gets through), and boxes in model metres made solid or open by hand. `"skip": ["ground", "trees", …]` leaves those parts (glTF node names) out of it: ground laid on the terrain, lawns, trees, rails — the terrain already stops a plane there, and as boxes they would make the cubes coarser for the rest. The web viewer shows it with «Collision». |
| `based_on` | no | If the model adapts someone else's work: `{ "title", "author", "url", "license" }` — that licence must be CC-BY-4.0 or CC0-1.0 too. |
| `ground_fit` | no | With `"ground": "keep"`: `false` for bridges, dams and anything over water or a void — Offlined does not reshape the terrain to the model (§3.1). Default `true`. |
| `country` | no | The country as an ISO 3166-1 alpha-2 code (`ES`, `CN`…). Normally left out: the release takes it from Wikidata (the landmark's *country*, P17). Offlined lets people download only the landmarks of one country. |
| `triangles` | no | Filled in by the checker if missing. |
| `notes` | no | Anything worth knowing (what is simplified, what is uncertain). |

## 5. Size limits

| | |
|---|---|
| File size | 8 MB |
| Triangles | 150,000 |
| Textures | 2048 × 2048 px each, two of that size in all |

Every release also carries a **far-away version** of each model (about 1/8 of its triangles, at most 8,000),
made automatically by [`tools/build_release.py`](../tools/build_release.py). Offlined draws the full model
only when you are close, and never more than a few at a time, so a city full of models still runs on a
modest laptop. The automatic one drops the pieces that are small next to the whole model and then merges
vertices, keeping what rises (halls, towers, spires) finer than the rest and never dropping a piece that reaches
the upper 40 % of the model's height. **It must keep the silhouette**: if it loses more than 10 % of the model's
height, or comes out more than a fifth of the height lower over more than a tenth of its tall places (where the
model rises above half its height), `build_release.py` gives it more triangles (up to 40,000) until it does not.
`python tools/validate.py --lod Q…` warns when even that is not enough (it runs on every pull request for the
models it changes). Such a model may bring its own: `lod.glb` in its folder, same axes and origin, at most
8,000 triangles and 1 MB, vertex colours (made by its source script, like the model).

The checker in [`tools/validate.py`](../tools/validate.py) runs on every pull request and tells you what is
wrong. You can run it yourself: `python tools/validate.py`.

## 6. Good practice

- **Match the illustrated style** of 3D Map Flight: clean volumes, true proportions, colours of the real
  materials. A model that is right from 50–300 m away is worth more than tiny detail nobody will see.
  Photo-scanned textures with baked shadows look wrong under the game's moving sun.
- Use real measurements and cite them: elevation drawings, heritage records, OpenStreetMap heights,
  orthophotos. Take the position and orientation from OpenStreetMap or an orthophoto, not by eye.
- **Do not copy** models, textures or meshes from other websites, games or map services (Google Earth,
  Apple Maps, Sketchfab…) unless their licence is CC-BY-4.0 or CC0-1.0 and you credit them in `based_on`.
  Photogrammetry from Google's or Apple's 3D maps is never allowed.
