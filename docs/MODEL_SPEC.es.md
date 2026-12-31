# Especificación de los modelos

*[Read in English](MODEL_SPEC.md)*

Todos los modelos de este repositorio siguen las mismas reglas, para que [Offlined](https://www.offlined.org)
—o cualquier otro programa— pueda ponerlos en su sitio real, a su tamaño y con su orientación, y quitar el
edificio genérico que se dibujaba ahí, sin retoques a mano.

## 1. Dónde va cada modelo

```
models/<id de Wikidata>/     p. ej. models/Q1140634/  (Puerta de Alcalá, Madrid)
  model.glb                  obligatorio — el modelo
  meta.json                  obligatorio — autoría, licencia, fuentes, posición, orientación, derechos (§4)
  preview.jpg                recomendado — una imagen del modelo, 1280 × 720
```

El id de Wikidata (`Q…`) identifica el monumento sin depender del idioma, y es como Offlined encuentra su
artículo de Wikipedia en cada idioma. Búscalo en [wikidata.org](https://www.wikidata.org): el monumento
tiene que tener artículo en al menos una Wikipedia.

Los modelos hechos por código guardan su programa en `model_sources/<Q…>_<nombre>.py` (ver
[`tools/meshkit.py`](../tools/meshkit.py)).

## 2. Formato

- **glTF 2.0 binario** (`.glb`), un solo archivo con todo dentro (sin `.bin` ni texturas aparte).
- Extensiones permitidas: `KHR_mesh_quantization`, `KHR_texture_transform`, `KHR_materials_emissive_strength`,
  `EXT_texture_webp`. **No se admiten en el repositorio:** compresión Draco, meshopt ni KTX2/Basis (los modelos
  aportados quedan normales y fáciles de abrir). La release añade sola una copia meshopt de cada modelo
  (`tools/build_release.py` con `tools/meshopt/compress.mjs`: «mo» en el manifest), que es la que baja Offlined 4.x.
- Materiales: PBR metálico-rugosidad (el normal de glTF). Los colores por vértice (`COLOR_0`) son bienvenidos:
  no cuestan nada y encajan con el estilo ilustrado de «Mapas 3D en vuelo». Sin luces, cámaras ni animaciones.
  El **nombre del material** elige el acabado que le da Offlined: `concrete` (hormigón: tablas y tongadas),
  `plaster` (revoco liso pintado, nunca ladrillo ni sillares), `slate` (tejados de lajas de pizarra), `ladrillo`
  (hiladas finas con tendel de cal, también en taludes; `ladrillo_acanalado` añade medias cañas verticales), `sillares`
  (bloques grandes almohadillados, sin mortero y de cantos redondeados), `mamposteria` (piedras menudas y desiguales),
  `dovelas` (solo el grano: las juntas van en el modelo),
  `marmol` (losas grandes de junta fina, con vetas y piezas de distinto tono; también en cúpulas, torres redondas y suelos),
  `taracea` (zarcillos y flores de piedra oscura embutidos en el fondo claro; dale el gris medio, que es lo que se ve de lejos),
  `arenisca` (sillares lisos de junta fina, sea cual sea el color), `glass`
  (vidrio); con cualquier otro nombre, el acabado sale del color y la pendiente (teja, plomo, sillares, ladrillo).
- Texturas: JPEG, PNG o WebP, **2048 × 2048 px como mucho**, y no más de dos de ese tamaño en total.

## 3. Escala, ejes y origen

- **Tamaño real, en metros** (1 unidad glTF = 1 m).
- **+Y hacia arriba.** **La fachada principal mira a +Z** (el «frente» de glTF). `heading` en `meta.json`
  dice hacia dónde mira de verdad esa fachada.
- **Origen = en el suelo, en el centro del edificio** (o de su cuerpo principal). `position` en `meta.json`
  es la latitud y longitud de ese punto. `y = 0` es el nivel del suelo ahí.
- **Cimientos:** el suelo no es plano en todas partes. Prolonga los muros o un zócalo unos metros **por
  debajo de `y = 0`** (2–5 m; más en una cuesta fuerte), para que no quede un hueco donde el terreno esté
  más bajo que el origen. No modeles las calles de alrededor ni el terreno: Offlined los dibuja del mapa.
- Lo pequeño que forma parte del monumento (su verja, escalinata, una fuente delante) puede ir incluido.
- **En cuesta o en terrazas** (un monasterio con sus jardines en terrazas, un castillo en un cerro): por
  defecto Offlined allana el suelo dentro de la planta a su punto más bajo y apoya ahí el modelo, que está bien
  para un edificio en llano pero hunde uno en ladera. Pon `"ground": "keep"` en `meta.json`: el terreno se
  deja como está y `y = 0` se apoya en el suelo en `ground_at` (`[x, z]`, por defecto el origen) — elige un
  punto de suelo despejado a la altura de `y = 0` (una plaza delante de la fachada principal), no el centro de
  los tejados. Entonces cada muro, terraza y muro de contención debe bajar lo bastante para tocar el terreno real.

### 3.1 El terreno de Offlined y cómo asentar en él tu modelo

**Cuánto detalle tiene el terreno.** Offlined dibuja el suelo con datos de altura, no con la colina real:

| Dónde | Datos | Detalle |
|---|---|---|
| En todo el mundo | GEBCO 2026 | una altura cada ~450 m |
| Donde el jugador ha descargado el relieve de detalle de ese país | Copernicus GLO-90 | una altura cada ~90 m |

Así que todo lo que mide menos de unos cientos de metros — una cresta, un risco, un acantilado, un cerro, el
talud de un río — sale redondeado, a menudo decenas de metros más bajo o más alto que en la realidad, y las
cuestas de pocos metros ni se notan. Cuenta con que el suelo bajo tu modelo esté **±10 m desviado en cualquier
ladera y ±50 m en una cresta o un acantilado**. Tu modelo no puede fiarse de que el terreno tenga la forma
buena: tiene que traer él la forma que importa.

**Elige una de las tres maneras de asentarlo (`ground` en `meta.json`):**

1. **Llano** (por defecto, `"flatten"`) — un edificio en terreno llano: el suelo baja **menos de ~5 m** de un
   lado a otro de la planta. Offlined allana la planta a su punto más bajo (con 20 m de transición al terreno
   de alrededor) y pone ahí `y = 0`. Tu modelo: `y = 0` = el suelo de la entrada, y muros o un zócalo 2–5 m
   por debajo. *No lo uses para un modelo que sigue una cuesta* (unas murallas que bajan por un cerro, un
   palacio sobre un talud): todo el modelo se pondría en el punto más bajo y quedaría hundido.
2. **En cuesta, en terrazas o en una cumbre** (`"ground": "keep"`) — el suelo baja más de ~5 m de un lado a
   otro del modelo, o está sobre una cresta. `y = 0` se apoya en el suelo en `ground_at`, y **Offlined
   moldea el terreno a tu modelo**, pero solo lo justo: en el borde del modelo el suelo no puede quedar por
   debajo de su pie (se vería flotar) y en ningún sitio por encima de lo que se ve desde el cielo (patios,
   terrazas, tejados). Si el relieve ya cae entre los dos, no se toca. Lo que se mueve vuelve a la ladera en una
   rampa corta y empinada de 10–90 m (el juego la pinta de roca). Lo que tu modelo tenga por debajo de
   `ground_low` (losas de cimentación, sótanos) se da por enterrado. Lo que significa para ti:
   - **Modela el suelo sobre el que está**: plazas, terrazas, escaleras, muros de contención y la roca del cerro
     donde se ve. La superficie más baja de tu modelo *pasa a ser* el suelo: un patio sin suelo o una terraza
     sin su relleno dejan un agujero por el que asoma el terreno basto.
   - **En una cresta o un acantilado, añade un faldón de roca** 20–50 m por debajo del suelo más bajo
     (`ground_low`): así la rampa sale de la roca y los lados empinados parecen montaña, no un talud de hierba.
   - Pon en `ground_low` el suelo real más bajo alrededor del modelo (el visor web dibuja ahí su suelo).
3. **Sin tocar el terreno** (`"ground": "keep"` y `"ground_fit": false`) — puentes, presas, muelles, todo lo
   que está sobre agua o sobre el vacío: el terreno se deja exactamente como está (ajustarlo subiría el suelo
   hasta el tablero).

**El suelo real de su zona.** `python tools/terrain.py Q…` guarda en `terrain.json` el relieve de detalle de alrededor (MDT05 del IGN en España, 3DEP en EE. UU., GEDTM30 en el resto) y `python tools/review_ground.py Q…` dice cuánto flota o queda enterrado tu modelo sobre él (informe de todos en [GROUND_REVIEW.md](GROUND_REVIEW.md)).

**Errores típicos** (`tools/validate.py` avisa de ellos):
- Un modelo cuya base baja mucho por debajo de `y = 0` (sigue una cuesta) dejado en **llano**: se hunde. Usa `keep`.
- Un modelo `keep` con grandes huecos en su base dentro de su contorno.
- Un puente o algo sobre el agua sin `"ground_fit": false`.
- Un `y = 0` que no es el suelo real en `ground_at` (por ejemplo, el piso de una terraza elevada o un tejado).

### 3.2 Modelos asentados (el camino a seguir)

El edificio nunca se deforma para encajar en el suelo. El modelo se hace **sobre el terreno real de su zona**, y
`tools/seat.py` añade lo que absorbe la diferencia que quede. Todos los monumentos van asentados; los puentes y
las presas, solo donde se apoyan en el suelo (regla 8).

**Cómo muestra Offlined un modelo asentado** (`meta.json` con `"seat"` y `"ground_hole"`):
- Pone el `terrain.json` del modelo en su relieve, así que el suelo de alrededor es aquel sobre el que se hizo.
- **Dentro del contorno el suelo es del modelo**: Offlined oculta allí su terreno (`ground_hole`, el contorno
  ampliado 2 m), solo mientras el modelo se ve.
- El modelo es **rígido**: se coloca con `y = 0` en el suelo de `ground_at` y no se mueve nada de él.
- Solo se mueve la **franja**: una banda de 8 m alrededor del contorno. Su borde interior va pegado al suelo del
  modelo y no se mueve nunca. Hacia fuera llega al terreno que Offlined dibuja de verdad, en 3 a 8 m, y sigue
  15 cm por debajo de él.

**Reglas para hacer uno**
1. Primero el suelo: `python tools/terrain.py Q…` (MDT05 del IGN en España, 3DEP en EE. UU., GEDTM30 en el resto),
   y se construye encima. `"ground": "keep"` y `ground_at` en `meta.json`. Tiene que llegar más allá de todo el
   modelo, su franja y 200 m más (donde Offlined lo funde con su relieve): en un modelo de más de unos 2 km, pon
   `"terrain_radius"` (metros, 1200 por defecto). `seat.py` se para y te dice el valor si se queda corto.
2. Se modela solo lo construido, más el suelo **de dentro** del recinto (enlosados, patios, jardines). Nada de
   laderas ni campos alrededor: eso es del mapa.
3. Cada pieza va a su altura real. Donde el suelo bajo el modelo cae más de ~2 m, se parte en piezas rígidas a sus
   propios niveles (terrazas con muros de contención); nunca un edificio inclinado.
4. Los muros bajan hasta el suelo que tienen debajo. `seat.py` añade un zócalo donde el modelo quede por encima de
   su borde, hasta 1 m bajo el suelo de ese punto.
   Llama `rock…` a los nodos de roca natural: bajo ellos ese zócalo también es de roca (`seat_rock`), y donde el
   borde de la roca (4 m) queda más de 0,2 m bajo el terreno, lo que se ve es el terreno.
5. Todo el contorno necesita suelo (patios abiertos incluidos). `seat.py` lo pone sobre `terrain.json` donde nada
   del modelo cubra el terreno que oculta (a menos de 2,5 m del contorno ese relleno va en la franja y sigue al
   terreno). Un espacio que el modelo encierra cuenta como patio si mide menos de
   10.000 m² o el modelo lo cubre casi entero. Un recinto abierto mayor (un parque dentro de unas murallas, un pueblo
   dentro de las suyas) sigue siendo terreno del mapa, y la franja recorre también su borde interior.
6. Se ejecuta `python tools/seat.py Q…` después del generador y de `terrain.py`. Añade los nodos `seat_floor`,
   `seat_plinth` y `seat_skirt`, y `seat` y `ground_hole` en `meta.json`. Si se repite, los sustituye. La
   comprobación se hace en una rejilla de 0,5 m y tiene que pasar: ningún suelo oculto sin cubrir, y el borde de la
   franja a menos de 0,2 m del terreno.
7. Presupuesto del asiento: 20.000 triángulos aparte del límite del propio modelo, o lo que le falte al modelo
   para llegar a 150.000 si eso es más. Con contornos largos se usan menos columnas automáticamente.
8. Puentes, presas y muelles (`"ground_fit": false`) se asientan **solo donde se apoyan en el suelo**: estribos,
   pilas en tierra, anclajes, las alas de una presa. `seat.py` toma como contorno solo lo que queda a menos de
   2,5 m de `terrain.json`, así que el tablero y los arcos sobre el río o el valle quedan fuera y nada oculta el
   agua de debajo. Hace falta un `terrain.json` de suelo desnudo (MDT05 del IGN, 3DEP de USGS): las terrain tiles y
   el SRTM miden la superficie, con el tablero y el agua levantada por las pilas, y un puente o una presa sobre
   ellos se queda sin asentar (§3.1). Si el mapa que dibuja Offlined y el suelo real no casan alrededor de un
   puente (el Golden Gate: agua de OpenStreetMap donde el 3DEP tiene los cerros de su extremo norte), puede quedarse
   sin asentar con `"seat_skip": "por qué"` en `meta.json`.
9. Offlined despeja el mapa alrededor de un puente o una presa: todo edificio generado que toque su planta (no solo
   los que tengan el centro dentro) y todo curso de agua que vaya a lo largo de él (el canal de un acueducto). Un
   río que solo pasa por debajo se queda.

## 4. `meta.json`

```json
{
  "id": "Q1140634",
  "name": "Puerta de Alcalá",
  "heading": 80.6,
  "position": { "lat": 40.419986, "lon": -3.688725, "source": "https://www.openstreetmap.org/way/174805987" },
  "authors": [{ "name": "Tu Nombre", "url": "https://github.com/tu-usuario" }],
  "license": "CC-BY-4.0",
  "rights": { "status": "public_domain", "architects": [{ "name": "Francesco Sabatini", "died": 1797 }], "built": 1778 },
  "sources": [{ "title": "Alzado", "url": "https://…" }],
  "triangles": 17838,
  "notes": "Lo que convenga saber."
}
```

| Clave | Obligatoria | Qué es |
|---|---|---|
| `id` | sí | El id de Wikidata, igual que el nombre de la carpeta. |
| `name` | sí | Su nombre habitual (en cualquier idioma; los títulos de Wikipedia salen de Wikidata). |
| `heading` | sí | Hacia dónde mira la **fachada principal** (+Z en el archivo), en grados desde el norte en el sentido del reloj (0 = norte, 90 = este). |
| `position` | sí | `lat`, `lon` del origen y una fuente (`source`): un elemento de OpenStreetMap, un levantamiento, una ortofoto… |
| `authors` | sí | Todas las personas que lo han hecho, `{name, url?}`. Offlined las enseña en la ficha del modelo, con el número de modelos que cada una tiene en el proyecto. |
| `license` | sí | `CC-BY-4.0` o `CC0-1.0`. No se admite otra (ver [NOTICE](../NOTICE.md)). |
| `rights` | sí | `status`: `public_domain` o `protected`; `architects`: `[{name, died?, wikidata?}]`; `built` (año); `note`. Ver [NOTICE § Edificios y derechos de autor](../NOTICE.md#buildings-and-copyright). |
| `sources` | sí | Los planos, fotos, levantamientos o medidas que has usado. Al menos uno. |
| `footprint` | no | La zona, vista desde arriba, donde Offlined quita los edificios generados, árboles y mobiliario urbano: `[[x, z], …]` en metros en los ejes del propio modelo. Si no se da, el contorno del modelo visto desde arriba más 1 m. Conviene darla en edificios con patio o en L, donde el contorno quitaría también un vecino. |
| `ground` | no | `"flatten"` (por defecto): Offlined allana el suelo dentro de la planta a su punto más bajo y apoya ahí el modelo. `"keep"`: el terreno se deja como está, para modelos en cuesta o en terrazas (§3). |
| `ground_at` | no | Con `"ground": "keep"`: `[x, z]` en los ejes del modelo donde `y = 0` toca el suelo (por defecto `[0, 0]`, el origen). |
| `ground_low` | no | Con `"ground": "keep"`: el nivel (y, ≤ 0) del suelo más bajo alrededor del modelo, p. ej. la huerta bajo un jardín en terrazas. El visor web y la vista previa dibujan ahí su suelo plano, para que se vea lo que queda por debajo de `y = 0` (por defecto 0). Lo que quede por debajo (cimientos, sótanos) Offlined lo deja enterrado. |
| `ground_elev` | no | La altura sobre el mar (m) del suelo donde va `y = 0` (en `ground_at` con `"keep"`, en el punto más bajo de la planta con `"flatten"`), medida de verdad: un MDT de 1–5 m (IGN, USGS 3DEP…) o un levantamiento. Ponla cuando el relieve de Offlined (90 m, o 450 m donde no hay relieve de detalle) se equivoca mucho ahí: crestas, acantilados, cumbres. Cita de dónde sale en `sources`. |
| `terrain_radius` | no | Media anchura (m, 300–5000; por defecto 1200) del relieve de detalle que hace `tools/terrain.py` alrededor del modelo (`terrain.json`). Más grande para un monumento en montaña (Machu Picchu: 2500). |
| `surround` | no | La vegetación que tiene alrededor aunque el mapa no la traiga: `{"kind": "rainforest" \| "forest" \| "conifer" \| "woodland" \| "palms" \| "garden", "radius": m, "clear"?: m, "density"?: 0–1}`. Offlined pinta el suelo de ese color y planta esos árboles en un círculo de `radius` (pleno hasta la mitad, desvaneciéndose hasta el borde), con un claro de `clear` m junto al modelo; carreteras, edificios y agua los siguen quitando. Solo donde es así de verdad (Machu Picchu en su selva de montaña); no en una ciudad. |
| `terrain_cut` | no | `false` para no quitar el edificio del relieve de 30 m (GEDTM30, SRTM) en `tools/terrain.py`: solo en modelos que siguen un cerro sin edificio que quitar. Por defecto `true`. |
| `terrain_source` | no | `"tiles"`: `tools/terrain.py` usa aquí las Terrain Tiles de AWS en vez de GEDTM30. Compara los dos con `tools/review_ground.py` y quédate con el que mejor le siente al modelo. |
| `terrain_summit` | no | `{"height": m sobre el mar, "flat": m, "slope": [N, E, S, O], "source"}`: una cumbre que el relieve de 30 m recorta (el Corcovado): `tools/terrain.py` la sube a su altura publicada y la baja con esas pendientes (metros por metro). |
| `terrain_dam` | no | Presas sobre un relieve de suelo desnudo: `[[[x, z] pie, [x, z] coronación, [x, z] orilla], …]`, secciones a lo largo de la presa en metros del modelo. El relieve quita la presa con una rampa que trepa por su cara de aguas abajo o hunde el agua junto al muro. Entre el pie y la coronación `terrain.py` deja el suelo del pie; entre la coronación y la orilla (opcional), el de la orilla. El punto de coronación, a mitad del grueso de la presa |
| `terrain_lake` | no | Con `terrain_dam`: cota (m) del embalse. El agua del relieve desde la orilla, hasta 4 m por debajo, pasa a esa cota (los vuelos se unen con el agua a distinta altura) |
| `terrain_cell` | no | Celda de `terrain.json` en metros (8 o 15 si no se pone); 4 para una presa delgada |
| `collision` | no | Solo para retocar el volumen de choque, que se hace solo a partir del modelo al preparar la release: el modelo convertido en cajas (cubos de 1,5–4 m unidos), lo que un avión puede tocar de verdad — los arcos, el hueco bajo el tablero de un puente y el aire entre torres quedan abiertos, los interiores cerrados son macizos. `{"voxel": metros, "close": metros, "add": [[x0, y0, z0, x1, y1, z1], …], "remove": […]}`: tamaño del cubo, huecos de menos de `close` metros que se cierran (por defecto 6: el avión más pequeño de «Mapas 3D en vuelo» mide 8 m de punta a punta, así que ninguno pasa), y cajas en metros del modelo que se hacen macizas o se abren a mano. `"skip": ["ground", "trees", …]` deja fuera esas partes (nombres de nodo glTF): suelo tendido sobre el relieve, césped, árboles, barandillas — ahí ya para al avión el relieve, y como cajas harían más gruesos los cubos del resto. El visor web lo enseña con «Choque». |
| `based_on` | no | Si el modelo adapta el trabajo de otra persona: `{ "title", "author", "url", "license" }` — esa licencia también tiene que ser CC-BY-4.0 o CC0-1.0. |
| `ground_fit` | no | Con `"ground": "keep"`: `false` para puentes, presas y todo lo que está sobre agua o sobre el vacío — Offlined no moldea el terreno al modelo (§3.1). Por defecto `true`. |
| `country` | no | El país, como código ISO 3166-1 alfa-2 (`ES`, `CN`…). Normalmente no se pone: la release lo toma de Wikidata (el *país* del monumento, P17). Offlined permite descargar solo los monumentos de un país. |
| `triangles` | no | Lo rellena el comprobador si falta. |
| `notes` | no | Lo que convenga saber (qué está simplificado, qué es dudoso). |

## 5. Límites de tamaño

| | |
|---|---|
| Tamaño del archivo | 8 MB |
| Triángulos | 150.000 |
| Texturas | 2048 × 2048 px cada una, dos de ese tamaño en total |

Cada release lleva además una **versión de lejos** de cada modelo (más o menos 1/8 de sus triángulos, 8.000
como mucho), hecha automáticamente por [`tools/build_release.py`](../tools/build_release.py). Offlined solo
dibuja el modelo completo de cerca, y nunca más de unos pocos a la vez, así que una ciudad llena de modelos
sigue funcionando en un portátil modesto.
La automática quita las piezas pequeñas al lado del modelo entero y luego junta vértices, más fino en lo que se
eleva (pabellones, torres, agujas), y nunca quita una pieza que llegue al 40 % más alto del modelo. **Tiene que
conservar la silueta**: si pierde más de un 10 % de la altura del modelo, o queda más de una quinta parte de la
altura más baja en más de la décima parte de sus sitios altos (donde el modelo pasa de la mitad de su altura), `build_release.py` le da más
triángulos (hasta 40.000) hasta que no. `python tools/validate.py --lod Q…` avisa si ni así basta (se ejecuta en
cada pull request para los modelos que cambia). Un modelo así puede traer la suya: `lod.glb` en su carpeta, mismos ejes y origen, 8.000 triángulos y 1 MB como mucho, colores por
vértice (hecha por su script, como el modelo).

El comprobador [`tools/validate.py`](../tools/validate.py) se ejecuta en cada pull request y dice qué falla.
Puedes ejecutarlo tú: `python tools/validate.py`.

## 6. Buenas prácticas

- **Sigue el estilo ilustrado** de «Mapas 3D en vuelo»: volúmenes limpios, proporciones verdaderas, colores de los
  materiales reales. Un modelo que está bien visto desde 50–300 m vale más que un detalle diminuto que nadie
  verá. Las texturas sacadas de fotos con sombras «horneadas» quedan mal con el sol del juego, que se mueve.
- Usa medidas reales y cítalas: alzados, fichas de patrimonio, alturas de OpenStreetMap, ortofotos. Toma la
  posición y la orientación de OpenStreetMap o de una ortofoto, no a ojo.
- **No copies** modelos, texturas ni mallas de otras webs, juegos o servicios de mapas (Google Earth, Apple
  Maps, Sketchfab…) salvo que su licencia sea CC-BY-4.0 o CC0-1.0 y lo cites en `based_on`. La fotogrametría
  sacada de los mapas 3D de Google o Apple no se admite nunca.
