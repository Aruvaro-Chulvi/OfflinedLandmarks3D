# Offlined Landmarks 3D

[English](README.md) · **Español**

![Offlined Landmarks 3D: modelos 3D abiertos de los monumentos del mundo, en su sitio real — la Puerta de Alcalá, Madrid](docs/social-preview.png)

**Modelos 3D abiertos de monumentos y edificios emblemáticos — cada uno unido a su artículo de Wikipedia por
su id de Wikidata, a tamaño real, colocado y orientado justo donde está.**

Un proyecto de [Offlined](https://www.offlined.org), la biblioteca sin conexión con Wikipedia, mapas y el
relieve de todo el planeta. En *Mapas 3D en vuelo*, dentro de Offlined, vuelas sobre tus propios mapas descargados,
donde cada edificio se dibuja por código a partir de OpenStreetMap: una buena ciudad, pero una ciudad de cajas.
Con estos modelos, **los monumentos se parecen a sí mismos**: se quita el edificio genérico y en su lugar
aparece el de verdad. Cruza el anillo de un monumento que tenga modelo y, junto a su artículo de Wikipedia,
verás el modelo en un visor, **con el nombre de quien lo hizo y el número de modelos que ha aportado**.

**[▶ Ver los modelos en 3D](https://aruvaro-chulvi.github.io/OfflinedLandmarks3D/)** — gíralos, compara su
tamaño real con una persona, abre su artículo de Wikipedia, descarga el `.glb`.

## Qué hay aquí

| | |
|---|---|
| [`models/`](models/) | Los modelos 3D, una carpeta por id de Wikidata: `model.glb`, `meta.json` (autoría, licencia, fuentes, posición, orientación, derechos) y `preview.jpg`. Ya hay 223 monumentos: 39 de **Madrid**, de la [Puerta de Alcalá](models/Q1140634/), la [Puerta de Hierro](models/Q962107/), el [Cuartel del Conde Duque](models/Q5191859/), el [Palacio Real de El Pardo](models/Q1368571/) y el [Palacio Real](models/Q171517/) a las [Cuatro Torres](models/Q519568/) con [Caleido](models/Q22970105/), [Torrespaña](models/Q989733/), la [estación de Atocha](models/Q23093/), el [Teatro Real](models/Q211250/), el [Estadio Metropolitano](models/Q1369687/) la [T4 de Barajas](models/Q166276/), la [Puerta de Toledo](models/Q2657591/), [San Francisco el Grande](models/Q2473884/) y la [Real Casa de Correos](models/Q9067027/) de la Puerta del Sol; en la Comunidad de Madrid, el [Monasterio de El Escorial](models/Q28471/) con sus jardines, la [Casita del Infante](models/Q953919/) con sus jardines en terrazas, la [Casita del Príncipe](models/Q3848635/) con sus jardines, la [presa de El Gasco](models/Q1297922/) en ruinas, las obras del Canal de Isabel II —las presas del [Pontón de la Oliva](models/Q5678588/), [El Villar](models/Q5830463/), [Puentes Viejas](models/Q8775374/), [Riosequillo](models/Q2834413/), [El Atazar](models/Q513846/), [Santillana](models/Q3373807/) y [Valmayor](models/Q8775397/) y el [depósito elevado de Chamberí](models/Q5803317/)—, el [Palacio Real de Aranjuez](models/Q530129/) con sus jardines, la [Casa del Labrador](models/Q5755509/), el [castillo de Manzanares el Real](models/Q1013093/) y el [Monasterio de El Paular](models/Q1752772/); en **Toledo**, la [Catedral](models/Q1123180/), el [Alcázar](models/Q1326589/), [San Juan de los Reyes](models/Q1289106/), las sinagogas del [Tránsito](models/Q1811506/) y de [Santa María la Blanca](models/Q1568115/), la mezquita del [Cristo de la Luz](models/Q1324080/) y los puentes de [Alcántara](models/Q581532/) y [San Martín](models/Q1518670/); en la **Mérida** romana, el [teatro](models/Q2700544/), el [anfiteatro](models/Q2360379/), el [circo](models/Q1984155/), el [templo de Diana](models/Q18808444/), el [puente romano](models/Q588535/), el [acueducto de los Milagros](models/Q3774528/) y la [presa de Proserpina](models/Q1818061/); en **Segovia**, el [acueducto](models/Q244947/), el [Alcázar](models/Q557337/) y la [Catedral](models/Q1499912/), los palacios reales de [La Granja](models/Q1540732/) y [Riofrío](models/Q1972987/), y los castillos de [Pedraza](models/Q15108264/), [Cuéllar](models/Q927265/) y [Coca](models/Q11845/); en Medina del Campo, el [castillo de la Mota](models/Q2969574/); en **Ávila**, la [muralla](models/Q3050235/) y la [Catedral](models/Q1402296/) con su cimorro; en **Córdoba**, la [Mezquita-catedral](models/Q33200/), [Medina Azahara](models/Q211252/), el [Alcázar de los Reyes Cristianos](models/Q212625/), la [sinagoga](models/Q2643179/), la [Puerta de Almodóvar](models/Q9064500/), el [puente romano](models/Q97625652/) y la [torre de la Calahorra](models/Q97625199/); en **Granada**, la [Alhambra](models/Q47476/) con el Generalife, la [Catedral](models/Q5419362/), la [Capilla Real](models/Q429192/), la [Madraza](models/Q4115057/), el [Corral del Carbón](models/Q954839/), [El Bañuelo](models/Q97603021/), la [Puerta de Elvira](models/Q2452989/) y las [Torres Bermejas](models/Q98501260/); en **Nerja** (Málaga), el [Balcón de Europa](models/Q43159474/) con la iglesia de El Salvador; en **Sevilla**, la [Catedral con la Giralda](models/Q231606/), el [Real Alcázar](models/Q498261/) con sus jardines, el [Archivo de Indias](models/Q477051/), la [Torre del Oro](models/Q943873/), la [Plaza de España](models/Q956018/) y el [anfiteatro romano de Itálica](models/Q648075/); y en Barcelona, la [Sagrada Família](models/Q48435/); y los grandes monumentos del mundo: en Roma el [Coliseo](models/Q10285/), el [Arco de Constantino](models/Q5786/), el [Panteón](models/Q99309/), la [Fontana di Trevi](models/Q185382/), el [Vittoriano](models/Q506234/), el [Castel Sant'Angelo](models/Q486382/) con su puente y [San Pedro del Vaticano](models/Q12512/) con su plaza, en la Toscana la [Piazza dei Miracoli de Pisa](models/Q39054/), la [catedral de Florencia](models/Q191739/) con el campanario de Giotto y el baptisterio, el [Palazzo Vecchio](models/Q271928/) con los Uffizi, el [Ponte Vecchio](models/Q208633/), las torres de [San Gimignano](models/Q91413/), la [catedral de Siena](models/Q282554/) y el [Palazzo Pubblico](models/Q1190961/) en la Piazza del Campo, en París la [Torre Eiffel](models/Q243/), [Notre-Dame](models/Q2981/), el [Arco de Triunfo](models/Q64436/), [Los Inválidos](models/Q188977/), el [Panteón](models/Q188856/), el [Sacré-Cœur](models/Q28785/) en Montmartre y el [Palacio de Versalles](models/Q2946/) con sus jardines, en Inglaterra [Westminster y el Big Ben](models/Q62408/), el [Tower Bridge](models/Q83125/), la [Torre de Londres](models/Q62378/), la [catedral de San Pablo](models/Q173882/), el [castillo de Windsor](models/Q42646/), [Stonehenge](models/Q39671/) y la [catedral de Salisbury](models/Q390150/), la [Puerta de Brandeburgo](models/Q82425/), en Baviera [Neuschwanstein](models/Q4152/), [Hohenschwangau](models/Q161988/), [Linderhof](models/Q162052/), la [Wieskirche](models/Q156675/), el [palacio de Nymphenburg](models/Q131631/) y [Herrenchiemsee](models/Q118618/), la [Acrópolis de Atenas](models/Q10288/), en Estambul [Santa Sofía](models/Q12506/), la [Mezquita Azul](models/Q80541/), el [palacio de Topkapı](models/Q170495/), la [mezquita de Süleymaniye](models/Q178643/), la [torre de Gálata](models/Q91274/) y el [palacio de Dolmabahçe](models/Q274141/), [San Basilio y la torre Spasskaya](models/Q129846/), en Egipto la [mezquita de Muhammad Ali](models/Q652046/) en la Ciudadela de El Cairo, las [pirámides de Guiza](models/Q37200/), la [pirámide escalonada de Zoser](models/Q192418/), las pirámides [Roja](models/Q135332/) y [Acodada](models/Q459608/) de Dahshur y la [pirámide de Meidum](models/Q13444093/), el [Taj Mahal](models/Q9141/) con su jardín, en Pekín y alrededores la [Ciudad Prohibida](models/Q80290/), [Tiananmen](models/Q83973/), el [Templo del Cielo](models/Q125445/), el [Palacio de Verano](models/Q4132/), la tumba de Yongle en las [Tumbas Ming](models/Q41135/) y la [Gran Muralla en Badaling](models/Q798826/), en Angkor [Angkor Wat](models/Q43473/), [Phnom Bakheng](models/Q578075/), la [puerta sur de Angkor Thom](models/Q223665/), el [Bayón](models/Q654024/), [Ta Prohm](models/Q592846/) y [Banteay Srei](models/Q790099/), el [Burj Khalifa](models/Q12495/), la [Ópera de Sídney](models/Q45178/), la [Estatua de la Libertad](models/Q9202/), el [Empire State Building](models/Q9188/), el [Golden Gate](models/Q44440/), [Machu Picchu](models/Q676203/) y el [Cristo Redentor](models/Q79961/); y 50 más por toda España: en el Ebro en **Zaragoza**, [Basílica del Pilar](models/Q810684/), [La Seo de Zaragoza](models/Q2196869/), [Palacio de la Aljafería](models/Q1354033/), [Puente de Piedra](models/Q2638325/); en los Pirineos y Navarra, [Ciudadela de Jaca](models/Q206245/), [Monasterio de San Juan de la Peña](models/Q1389060/), [Castillo de Loarre](models/Q1049259/), [Castillo de Javier](models/Q112738/), [Palacio Real de Olite](models/Q1934670/); en la costa norte, [Museo Guggenheim Bilbao](models/Q179199/), [Puente de Vizcaya](models/Q331996/), [Castillo de Butrón](models/Q5002745/), [San Juan de Gaztelugatxe](models/Q1496690/), [Santuario de Loyola](models/Q2167317/), [Palacio de la Magdalena](models/Q2625319/), [Basílica de Covadonga](models/Q3774277/), [Torre de Hércules](models/Q245151/), [Catedral de Santiago de Compostela](models/Q205136/); en **León**, [Catedral de León](models/Q175874/), [Basílica de San Isidoro de León](models/Q383659/), [Casa Botines](models/Q2547508/), [Convento de San Marcos](models/Q744455/), [Palacio Episcopal de Astorga](models/Q507390/), [Castillo de Ponferrada](models/Q1049270/); en **Salamanca**, [Catedrales de Salamanca](models/Q2462558/), [Plaza Mayor de Salamanca](models/Q1561555/), [Convento de San Esteban](models/Q1742828/), [La Clerecía de Salamanca](models/Q5912788/); en el resto de Castilla y Extremadura, [Catedral de Burgos](models/Q744420/), [San Martín de Tours de Frómista](models/Q2858167/), [Castillo de Peñafiel](models/Q1013495/), [Castillo y molinos de Consuegra](models/Q1049172/), [Puente romano de Alcántara](models/Q996197/); en **Valencia** y el este, [Catedral de Valencia y el Miguelete](models/Q1466926/), [Torres de Serranos](models/Q2455550/), [Ciudad de las Artes y las Ciencias](models/Q239935/), [Castillo y teatro romano de Sagunto](models/Q2892716/), [Castillo de Xàtiva](models/Q2455157/), [Castillo de Morella](models/Q4896127/), [Castillo de Peñíscola](models/Q2970221/), [Castillo de Santa Bárbara](models/Q429562/); en **Palma**, [Catedral de Mallorca y La Almudaina](models/Q1298819/), [La Lonja de Palma](models/Q1866881/), [Castillo de Bellver](models/Q261707/); en Andalucía, [Puente Nuevo de Ronda](models/Q2004707/), [Castillo de Olvera](models/Q5757495/), [Castillo de Zahara de la Sierra](models/Q5050444/), [Castillo de Arcos de la Frontera](models/Q2503255/), [Alcazaba y Gibralfaro de Málaga](models/Q3127243/), [Catedral de Cádiz](models/Q650007/). |
| [`model_sources/`](model_sources/) | Modelos hechos por código (Python + [`tools/meshkit.py`](tools/meshkit.py)): ejecutas el programa y sale el `.glb`. |
| [`docs/MODEL_SPEC.es.md`](docs/MODEL_SPEC.es.md) | Las reglas que siguen todos los modelos: glTF `.glb`, metros, ejes, origen, límites, `meta.json`. |
| [`site/`](site/) | La página web publicada en GitHub Pages. |
| [`tools/`](tools/) | El comprobador que se ejecuta en cada pull request, el que prepara las releases, un renderizador para ver un modelo sin navegador y ayudantes de Wikidata y OpenStreetMap (contorno, alturas, centro, orientación). |

## Cómo funciona en Offlined

1. Offlined descarga la última [release](https://github.com/Aruvaro-Chulvi/OfflinedLandmarks3D/releases/latest):
   su `manifest.json` y los modelos, cada uno comprobado por tamaño y SHA-256. Solo los monumentos que eliges (todo
   el mundo, un país o un autor), comprimidos con gzip: más o menos un quinto de lo que ocupan los `.glb`.
2. En «Mapas 3D en vuelo», donde hay un modelo, no se dibujan los edificios, árboles ni farolas que el mapa habría
   puesto dentro de su **planta**, y el modelo se apoya en el suelo, girado hacia su orientación real. Va
   **asentado** ([MODEL_SPEC §3.2](docs/MODEL_SPEC.es.md)): hecho sobre el terreno real de su zona, que Offlined
   pone debajo, y nunca deformado. Dentro de su contorno el suelo es del propio modelo, y una franja de 8 m lo une
   al terreno de alrededor.
3. **Funciona en ordenadores modestos.** Cada release lleva una versión de lejos de cada modelo (más o menos
   1/8 de sus triángulos, hecha automáticamente). El modelo completo solo se dibuja de cerca, y solo unos pocos
   a la vez (2, 4 u 8 según la calidad); a más de 7 km, nada. Un modelo puede tener como mucho 150.000
   triángulos y 8 MB.
   Un avión solo choca con lo que de verdad hay: cada release trae también un **volumen de choque** de cada
   modelo (unos cientos de cajas hechas solas a partir de él), así que se puede pasar bajo los arcos, bajo el
   tablero de un puente o entre torres; los huecos de menos de 6 m, por donde no cabe ningún avión, se cierran.
4. Al cruzar el anillo de un monumento con modelo, su ficha enseña el modelo, quién lo hizo y cuántos modelos
   ha aportado esa persona. Los modelos se encuentran por su id de Wikidata, así que funciona en los diez
   idiomas de Offlined.

## Colaborar

**Cualquiera puede añadir un monumento**: con Blender o cualquier programa que exporte glTF, o por código. Tu
nombre aparece en la ficha del modelo en Offlined, para todas las personas que lo sobrevuelen, junto con el
número de modelos que has aportado. ¿No sabes cuál? La **[lista de deseos](WANTED.es.md)** tiene monumentos
listos para empezar, con su id de Wikidata, su contorno de OpenStreetMap y lo que se sabe de su tamaño. También
puedes ayudar sin modelar: pide un monumento o avisa de un modelo fuera de su sitio.

Cada aportación pasa la comprobación automática, la revisión del responsable y solo entonces entra en una
release: Offlined no descarga nada que no se haya publicado ahí. Ver [CONTRIBUTING.es.md](CONTRIBUTING.es.md).

### Colaboradores

| | Modelos |
|---|---:|
| [Álvaro C. Chulvi](https://github.com/Aruvaro-Chulvi) | 223 |

## Licencias

- **Modelos:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es) (o [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.es) si su autor lo prefiere): libres para cualquier uso, también comercial, citando a sus autores.
- **`meta.json`:** [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.es).
- **Código:** [MIT](LICENSE).

Un edificio es una obra protegida mientras duran los derechos de su arquitecto, así que cada modelo indica si
el edificio es de dominio público o una obra moderna protegida; se aceptan los dos, y cualquier titular de
derechos puede pedir que se retire un modelo. Detalles, fuentes y cómo citar: [NOTICE.md](NOTICE.md#aviso).

Datos: [Wikidata](https://www.wikidata.org) (CC0) · [OpenStreetMap](https://www.openstreetmap.org/copyright) (© colaboradores de OpenStreetMap, ODbL).

## Parte del ecosistema Offlined

Offlined es una app de escritorio que se nutre de varios repositorios abiertos; la [página del ecosistema](https://www.offlined.org/es/ecosistema/) muestra cómo encajan.

- [Offlined](https://github.com/Aruvaro-Chulvi/OFFLINED) — la propia app de escritorio (README y avisos de problemas).
- [Offlined Addons](https://github.com/Aruvaro-Chulvi/OfflinedAddons) — addons y su SDK, para el menú **Addons** de la app.
- [Offlined Guided Tours](https://github.com/Aruvaro-Chulvi/OfflinedTours) — tours guiados para **Mapas 3D en vuelo**.
- [Offlined Landmarks 3D](https://github.com/Aruvaro-Chulvi/OfflinedLandmarks3D) (este repositorio) — monumentos en 3D para **Mapas 3D en vuelo**.
- [Offlined Sea 3D Models](https://github.com/Aruvaro-Chulvi/OfflinedSea3DModels) — pecios y arrecifes en 3D para **Wiki Submarino**.
- [Offlined Sea Charts](https://github.com/Aruvaro-Chulvi/OfflinedSeaCharts) — faros, boyas y balizas de OpenStreetMap para **Mares y Océanos**.
- [Offlined Seafloor](https://github.com/Aruvaro-Chulvi/OfflinedSeafloor) — relieve del fondo marino de GEBCO para **Mares y Océanos**.
- [WikiClassroom](https://github.com/Aruvaro-Chulvi/OfflinedWikiClassroom) — cursos escolares interactivos para **WikiAula**.
- [WikiTrees](https://github.com/Aruvaro-Chulvi/OfflinedWikiTrees) — árboles de temas de Wikipedia para **WikiÁrboles**.
- [offlined.org](https://www.offlined.org/) — la web: descargas, guías y novedades.
