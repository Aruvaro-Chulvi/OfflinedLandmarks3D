# Ground review

Made by `tools/review_ground.py` on 2026-12-03: how each model sits on the real ground of its area (`terrain.json`, from `tools/terrain.py`). See the tool for what the numbers mean.

Flagged (⚠): floating or buried more than 3 m along more than 5% of the edge / open floors.

Best fit: the height of y = 0 (as "keep") that leaves the least edge floating and the least open floor buried, and how much of each would remain; ✓ = both under 5 %, so the model fits its ground as "keep" at that height.

| | Model | ground | base (m) | from | terrain | drop in footprint (m) | floating max (m) | edge > 3 m | buried max (m) | floors > 3 m | best fit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ≈ | Q79961 Cristo Redentor | keep | 525.9 | terrain at ground_at | tiles | 78.5 | 0.6 | 0% | 66.6 | 64% | 527.9 m: 0% / 60%  |
| ≈ | Q274141 Dolmabahçe Palace (Dolmabahçe Sarayı) | keep | 2.7 | terrain at ground_at | tiles | 24.9 | -0.2 | 0% | 22.0 | 57% | 9.7 m: 4% / 24%  |
| ≈ | Q9141 Taj Mahal | keep | 160.3 | terrain at ground_at | tiles | 14.9 | 1.9 | 0% | 10.1 | 47% | 163.3 m: 3% / 14%  |
| ≈ | Q282554 Duomo di Siena (Cattedrale di Santa Maria Assunta), with its campanile, the Baptistery and the Duomo Nuovo | keep | 344.9 | terrain at ground_at | tiles | 24.0 | 0.3 | 0% | 13.6 | 38% | 347.4 m: 0% / 28%  |
| ≈ | Q486382 Castel Sant'Angelo | keep | 21.5 | terrain at ground_at | tiles | 20.6 | 7.0 | 3% | 14.5 | 29% | 23.0 m: 5% / 17%  |
| ≈ | Q12512 St Peter's Basilica | keep | 34.0 | ground_elev | tiles | 37.4 | 28.8 | 4% | 20.8 | 15% | 34.0 m: 4% / 15%  |
| ≈ | Q28785 Basilique du Sacré-Cœur | keep | 124.3 | ground_elev | tiles | 40.4 | 1.2 | 0% | 9.4 | 13% | 125.8 m: 0% / 10%  |
| ≈ | Q118618 Neues Schloss Herrenchiemsee | keep | 534.8 | terrain at ground_at | tiles | 22.8 | 4.7 | 2% | 7.3 | 8% | 534.8 m: 2% / 8%  |
| ≈ | Q4132 Summer Palace (Longevity Hill and Kunming Lake) | keep | 49.7 | terrain at ground_at | tiles | 55.7 | 2.7 | 0% | 12.3 | 8% | 49.7 m: 0% / 8%  |
| ≈ | Q10288 Parthenon (with the Acropolis of Athens) | keep | 148.0 | terrain at ground_at | tiles | 38.6 | -19.8 | 0% | 25.4 | 8% | 164.0 m: 0% / 1% ✓ |
| ≈ | Q10285 Colosseo (Colosseum) | flatten | 36.0 | median terrain of the footprint | tiles | 14.3 | – | – | – | – | 36.5 m: 0% / 4% ✓ |
| ≈ | Q1369687 Estadio Metropolitano | flatten | 665.1 | median terrain of the footprint | ign | 14.8 | – | – | – | – | 665.1 m: 0% / 0% ✓ |
| ≈ | Q164027 Estadio Santiago Bernabéu | flatten | 693.1 | median terrain of the footprint | ign | 11.7 | – | – | – | – | 693.1 m: 0% / 0% ✓ |
| ≈ | Q223665 Angkor Thom (South Gate) | flatten | 38.6 | median terrain of the footprint | tiles | 16.4 | – | – | – | – | 31.1 m: 0% / 37%  |
| ⚠ | Q22970105 Caleido (Torre Caleido) | flatten | 698.0 | median terrain of the footprint | ign | 17.3 | – | – | – | – | 685.5 m: 0% / 3% ✓ |
| ≈ | Q2981 Cathédrale Notre-Dame de Paris | flatten | 38.0 | median terrain of the footprint | tiles | 11.2 | – | – | – | – | 37.0 m: 0% / 0% ✓ |
| ≈ | Q43473 Angkor Wat | flatten | 28.8 | median terrain of the footprint | tiles | 18.7 | – | – | – | – | 28.8 m: 1% / 6%  |
| ≈ | Q45178 Sydney Opera House | flatten | 3.7 | median terrain of the footprint | tiles | 8.7 | – | – | – | – | 7.2 m: 0% / 0% ✓ |
| ≈ | Q592846 Ta Prohm | flatten | 35.4 | median terrain of the footprint | tiles | 17.6 | – | – | – | – | 33.4 m: 1% / 12%  |
| ≈ | Q654024 Bayon | flatten | 43.3 | median terrain of the footprint | tiles | 15.8 | – | – | – | – | 37.8 m: 0% / 50%  |
| ✓ | Q557337 Alcázar de Segovia | keep | 977.0 | ground_elev | ign | 63.5 | 3.7 | 3% | 11.4 | 4% | 976.0 m: 0% / 5%  |
| ✓ | Q652046 Mosque of Muhammad Ali (Alabaster Mosque) | keep | 103.6 | terrain at ground_at | tiles | 63.6 | 7.1 | 2% | 6.5 | 3% | 105.1 m: 2% / 1% ✓ |
| ✓ | Q2946 Palace of Versailles | keep | 139.3 | terrain at ground_at | tiles | 43.6 | 15.4 | 1% | 13.3 | 4% | 138.8 m: 1% / 4% ✓ |
| ✓ | Q1013093 Castillo nuevo de Manzanares el Real | keep | 922.3 | terrain at ground_at | ign | 9.4 | 0.4 | 0% | 4.0 | 4% | 923.8 m: 0% / 0% ✓ |
| ✓ | Q849711 Catedral de Santa María la Real de la Almudena | keep | 633.0 | terrain at ground_at | ign | 11.8 | -5.4 | 0% | 7.7 | 4% | 638.0 m: 0% / 0% ✓ |
| ✓ | Q42646 Windsor Castle | keep | 52.1 | terrain at ground_at | tiles | 38.9 | 1.5 | 0% | 10.6 | 4% | 53.6 m: 0% / 2% ✓ |
| ✓ | Q37200 Great Pyramid of Giza | keep | 58.3 | terrain at ground_at | tiles | 53.8 | 5.1 | 0% | 10.8 | 3% | 59.3 m: 0% / 2% ✓ |
| ✓ | Q41135 Changling, tomb of the Yongle Emperor (Ming Tombs) | keep | 149.4 | terrain at ground_at | tiles | 27.7 | 1.0 | 0% | 9.4 | 3% | 151.9 m: 0% / 1% ✓ |
| ✓ | Q506234 Altare della Patria (Vittoriano) | keep | 24.9 | terrain at ground_at | tiles | 25.5 | -3.6 | 0% | 6.4 | 3% | 28.4 m: 0% / 0% ✓ |
| ✓ | Q188977 Les Invalides | keep | 39.5 | terrain at ground_at | tiles | 15.9 | -0.5 | 0% | 6.1 | 3% | 42.0 m: 0% / 0% ✓ |
| ✓ | Q178643 Süleymaniye Mosque | keep | 57.8 | terrain at ground_at | tiles | 22.8 | -0.3 | 0% | 5.2 | 2% | 60.3 m: 0% / 0% ✓ |
| ✓ | Q212625 Alcázar de los Reyes Cristianos | keep | 99.1 | terrain at ground_at | ign | 7.5 | -3.0 | 0% | 4.6 | 2% | 101.1 m: 0% / 0% ✓ |
| ✓ | Q2700544 Teatro romano de Mérida | keep | 223.1 | terrain at ground_at | ign | 9.5 | -2.9 | 0% | 4.9 | 2% | 225.1 m: 0% / 0% ✓ |
| ✓ | Q211252 Medina Azahara | keep | 188.0 | terrain at ground_at | ign | 57.5 | 1.6 | 0% | 7.7 | 2% | 189.0 m: 0% / 1% ✓ |
| ✓ | Q578075 Phnom Bakheng | keep | 78.3 | terrain at ground_at | tiles | 52.7 | -2.9 | 0% | 5.4 | 2% | 80.3 m: 0% / 0% ✓ |
| ✓ | Q162052 Schloss Linderhof | keep | 960.5 | terrain at ground_at | tiles | 61.0 | 2.0 | 0% | 6.6 | 1% | 961.5 m: 0% / 1% ✓ |
| ✓ | Q91274 Galata Tower | keep | 49.6 | terrain at ground_at | tiles | 9.3 | -7.5 | 0% | 7.6 | 1% | 54.6 m: 0% / 0% ✓ |
| ✓ | Q648075 Anfiteatro de Itálica | keep | 9.9 | ground_elev | ign | 18.6 | -1.0 | 0% | 4.2 | 1% | 11.4 m: 0% / 0% ✓ |
| ✓ | Q2969574 Castillo de la Mota | keep | 737.9 | ground_elev | ign | 13.2 | -0.1 | 0% | 4.7 | 1% | 738.9 m: 0% / 0% ✓ |
| ✓ | Q135332 Red Pyramid | keep | 60.0 | terrain at ground_at | tiles | 10.0 | 1.4 | 0% | 6.0 | 1% | 61.0 m: 0% / 0% ✓ |
| ✓ | Q4152 Schloss Neuschwanstein | keep | 960.0 | ground_elev | tiles | 29.4 | -4.8 | 0% | 6.5 | 1% | 960.5 m: 0% / 0% ✓ |
| ✓ | Q1190961 Palazzo Pubblico and Piazza del Campo | keep | 339.6 | terrain at ground_at | tiles | 20.5 | -4.0 | 0% | 3.7 | 1% | 340.6 m: 0% / 0% ✓ |
| ✓ | Q15108264 Castillo de Pedraza | keep | 1067.5 | ground_elev | ign | 32.4 | 1.3 | 0% | 3.7 | 1% | 1068.5 m: 0% / 0% ✓ |
| ✓ | Q3050235 Murallas de Ávila | keep | 1118.9 | terrain at ground_at | ign | 62.7 | -3.1 | 0% | 5.8 | 0% | 1118.9 m: 0% / 0% ✓ |
| ✓ | Q498261 Real Alcázar de Sevilla | keep | 10.0 | terrain at ground_at | ign | 8.8 | -0.5 | 0% | 4.4 | 0% | 10.5 m: 0% / 0% ✓ |
| ✓ | Q47476 Alhambra | keep | 773.7 | terrain at ground_at | ign | 63.6 | 1.4 | 0% | 8.8 | 0% | 774.2 m: 0% / 0% ✓ |
| ✓ | Q43159474 Balcón de Europa | keep | 21.0 | ground_elev | ign | 23.6 | -0.9 | 0% | 3.9 | 0% | 21.0 m: 0% / 0% ✓ |
| ✓ | Q1326589 Alcázar de Toledo | keep | 546.5 | terrain at ground_at | ign | 15.0 | 2.0 | 0% | 3.1 | 0% | 546.5 m: 0% / 0% ✓ |
| ✓ | Q170495 Topkapı Palace (Topkapı Sarayı) | keep | 48.8 | ground_elev | tiles | 21.1 | -0.6 | 0% | 3.5 | 0% | 48.8 m: 0% / 0% ✓ |
| ✓ | Q1984155 Circo romano de Mérida | keep | 214.9 | ground_elev | ign | 4.9 | -2.3 | 0% | 3.3 | 0% | 214.9 m: 0% / 0% ✓ |
| ✓ | Q12506 Hagia Sophia (Ayasofya) | keep | 39.3 | terrain at ground_at | tiles | 12.9 | -0.0 | 0% | 4.3 | 0% | 39.3 m: 0% / 0% ✓ |
| ✓ | Q676203 Machu Picchu | keep | 2441.0 | terrain at ground_at | tiles | 87.2 | 0.6 | 0% | 3.0 | 0% | 2441.0 m: 0% / 0% ✓ |
| ✓ | Q1063195 Torre de Madrid | flatten | 638.1 | median terrain of the footprint | ign | 4.6 | – | – | – | – | 638.1 m: 0% / 0% ✓ |
| ✓ | Q1123180 Catedral Primada de Toledo | keep | 514.1 | terrain at ground_at | ign | 14.8 | -1.1 | 0% | 1.2 | 0% | 514.1 m: 0% / 0% ✓ |
| ✓ | Q1123493 Plaza Mayor de Madrid | keep | 651.0 | terrain at ground_at | ign | 5.0 | 0.0 | 0% | 1.1 | 0% | 651.0 m: 0% / 0% ✓ |
| ✓ | Q1140249 Templo de Debod | flatten | 645.9 | median terrain of the footprint | ign | 2.0 | – | – | – | – | 645.9 m: 0% / 0% ✓ |
| ✓ | Q1140634 Puerta de Alcalá | flatten | 656.0 | median terrain of the footprint | ign | 0.1 | – | – | – | – | 656.0 m: 0% / 0% ✓ |
| ✓ | Q1141262 Puerta de Europa (Torres KIO) | flatten | 729.0 | median terrain of the footprint | ign | 1.0 | – | – | – | – | 729.0 m: 0% / 0% ✓ |
| ✓ | Q11845 Castillo de Coca | keep | 767.0 | terrain at ground_at | ign | 18.8 | 0.2 | 0% | 0.8 | 0% | 767.0 m: 0% / 0% ✓ |
| ✓ | Q12495 Burj Khalifa | flatten | 5.4 | median terrain of the footprint | tiles | 7.8 | – | – | – | – | 5.4 m: 0% / 0% ✓ |
| ✓ | Q125445 Temple of Heaven | flatten | 47.1 | median terrain of the footprint | tiles | 5.9 | – | – | – | – | 46.1 m: 0% / 0% ✓ |
| ✓ | Q1289106 Monasterio de San Juan de los Reyes | keep | 502.7 | terrain at ground_at | ign | 9.3 | -1.6 | 0% | 0.9 | 0% | 502.7 m: 0% / 0% ✓ |
| ✓ | Q129846 Saint Basil's Cathedral (Cathedral of the Intercession on the Moat), with the Kremlin wall and the Spasskaya Tower | keep | 149.7 | terrain at ground_at | tiles | 7.3 | -2.5 | 0% | -4.3 | 0% | 149.7 m: 0% / 0% ✓ |
| ✓ | Q131631 Nymphenburg Palace | flatten | 521.2 | median terrain of the footprint | tiles | 9.9 | – | – | – | – | 520.2 m: 1% / 4% ✓ |
| ✓ | Q1324080 Mezquita del Cristo de la Luz | keep | 507.4 | terrain at ground_at | ign | 9.5 | -3.4 | 0% | 2.7 | 0% | 507.4 m: 0% / 0% ✓ |
| ✓ | Q13444093 Meidum Pyramid | keep | 38.9 | terrain at ground_at | tiles | 20.1 | 0.3 | 0% | 0.4 | 0% | 38.9 m: 0% / 0% ✓ |
| ✓ | Q1364354 Torre Emperador Castellana (Torre Espacio) | flatten | 732.0 | median terrain of the footprint | ign | 6.4 | – | – | – | – | 732.0 m: 0% / 0% ✓ |
| ✓ | Q1364394 Torre Picasso | flatten | 684.2 | median terrain of the footprint | ign | 7.7 | – | – | – | – | 684.2 m: 0% / 0% ✓ |
| ✓ | Q1368571 Palacio Real de El Pardo | keep | 610.5 | terrain at ground_at | ign | 4.3 | -0.2 | 0% | 1.9 | 0% | 610.5 m: 0% / 0% ✓ |
| ✓ | Q1402296 Catedral de Ávila | keep | 1131.0 | terrain at ground_at | ign | 2.9 | -4.0 | 0% | 0.7 | 0% | 1131.0 m: 0% / 0% ✓ |
| ✓ | Q1431985 Aeródromo de Cuatro Vientos | flatten | 688.0 | median terrain of the footprint | ign | 4.0 | – | – | – | – | 688.0 m: 0% / 0% ✓ |
| ✓ | Q1499912 Catedral de Segovia | keep | 1003.0 | terrain at ground_at | ign | 7.4 | -1.6 | 0% | 0.4 | 0% | 1003.0 m: 0% / 0% ✓ |
| ✓ | Q1540732 Palacio Real de La Granja de San Ildefonso | flatten | 1192.0 | median terrain of the footprint | ign | 3.5 | – | – | – | – | 1192.0 m: 0% / 0% ✓ |
| ✓ | Q156675 Wieskirche | flatten | 876.2 | median terrain of the footprint | tiles | 4.2 | – | – | – | – | 876.2 m: 0% / 0% ✓ |
| ✓ | Q1568115 Santa María la Blanca | keep | 507.2 | terrain at ground_at | ign | 5.1 | -2.1 | 0% | 2.3 | 0% | 507.2 m: 0% / 0% ✓ |
| ✓ | Q160112 Museo del Prado | flatten | 634.8 | median terrain of the footprint | ign | 8.1 | – | – | – | – | 634.8 m: 0% / 0% ✓ |
| ✓ | Q161988 Schloss Hohenschwangau | keep | 845.0 | ground_elev | tiles | 14.4 | 2.4 | 0% | 2.8 | 0% | 845.0 m: 0% / 0% ✓ |
| ✓ | Q1620086 Hipódromo de la Zarzuela | flatten | 604.7 | median terrain of the footprint | ign | 5.5 | – | – | – | – | 604.7 m: 0% / 0% ✓ |
| ✓ | Q166276 Aeropuerto Adolfo Suárez Madrid-Barajas — Terminal 4 | keep | 614.0 | ground_elev | ign | 6.0 | 2.7 | 0% | 2.9 | 0% | 614.0 m: 0% / 0% ✓ |
| ✓ | Q171517 Palacio Real de Madrid | keep | 640.0 | terrain at ground_at | ign | 10.1 | 0.0 | 0% | -0.0 | 0% | 640.0 m: 0% / 0% ✓ |
| ✓ | Q173882 St Paul's Cathedral | flatten | 16.2 | median terrain of the footprint | tiles | 1.8 | – | – | – | – | 16.2 m: 0% / 0% ✓ |
| ✓ | Q1752772 Monasterio de Santa María de El Paular | keep | 1154.2 | terrain at ground_at | ign | 7.4 | -1.9 | 0% | 0.8 | 0% | 1154.2 m: 0% / 0% ✓ |
| ✓ | Q1811506 Sinagoga del Tránsito | keep | 507.2 | terrain at ground_at | ign | 3.4 | -3.7 | 0% | 0.3 | 0% | 507.2 m: 0% / 0% ✓ |
| ✓ | Q1849031 Palacio de Cibeles | flatten | 645.0 | median terrain of the footprint | ign | 5.6 | – | – | – | – | 645.0 m: 0% / 0% ✓ |
| ✓ | Q185382 Fontana di Trevi | keep | 32.8 | terrain at ground_at | tiles | 3.9 | -2.0 | 0% | 2.4 | 0% | 32.8 m: 0% / 0% ✓ |
| ✓ | Q18808444 Templo de Diana (Mérida) | flatten | 225.0 | median terrain of the footprint | ign | 1.9 | – | – | – | – | 225.0 m: 0% / 0% ✓ |
| ✓ | Q188856 Panthéon | flatten | 66.3 | median terrain of the footprint | tiles | 3.8 | – | – | – | – | 66.3 m: 0% / 0% ✓ |
| ✓ | Q191739 Cattedrale di Santa Maria del Fiore (Florence Cathedral), with Giotto's Campanile and the Baptistery | flatten | 64.8 | median terrain of the footprint | tiles | 11.5 | – | – | – | – | 62.3 m: 0% / 24%  |
| ✓ | Q192418 Pyramid of Djoser | flatten | 53.3 | median terrain of the footprint | tiles | 5.4 | – | – | – | – | 53.3 m: 0% / 0% ✓ |
| ✓ | Q1972987 Palacio Real de Riofrío | flatten | 1053.0 | median terrain of the footprint | ign | 5.8 | – | – | – | – | 1055.0 m: 0% / 0% ✓ |
| ✓ | Q2092717 Edificio Telefónica | flatten | 661.6 | median terrain of the footprint | ign | 4.0 | – | – | – | – | 661.6 m: 0% / 0% ✓ |
| ✓ | Q211250 Teatro Real | flatten | 638.9 | median terrain of the footprint | ign | 1.5 | – | – | – | – | 621.4 m: 0% / 4% ✓ |
| ✓ | Q23093 Estación de Atocha | flatten | 619.2 | median terrain of the footprint | ign | 2.0 | – | – | – | – | 619.2 m: 0% / 0% ✓ |
| ✓ | Q231606 Catedral de Sevilla | flatten | 9.9 | median terrain of the footprint | ign | 2.3 | – | – | – | – | 9.9 m: 0% / 0% ✓ |
| ✓ | Q2360379 Anfiteatro de Mérida | keep | 227.0 | ground_elev | ign | 9.5 | -3.5 | 0% | 2.6 | 0% | 227.0 m: 0% / 0% ✓ |
| ✓ | Q243 Torre Eiffel / Tour Eiffel | flatten | 40.0 | median terrain of the footprint | tiles | 4.3 | – | – | – | – | 40.0 m: 0% / 0% ✓ |
| ✓ | Q2452989 Puerta de Elvira | flatten | 688.0 | median terrain of the footprint | ign | 1.9 | – | – | – | – | 688.0 m: 0% / 0% ✓ |
| ✓ | Q2473884 Real Basílica de San Francisco el Grande | keep | 634.4 | terrain at ground_at | ign | 6.0 | -3.8 | 0% | 0.5 | 0% | 634.4 m: 0% / 0% ✓ |
| ✓ | Q2643179 Sinagoga de Córdoba | flatten | 109.1 | median terrain of the footprint | ign | 0.9 | – | – | – | – | 109.1 m: 0% / 0% ✓ |
| ✓ | Q2657591 Puerta de Toledo | keep | 625.5 | terrain at ground_at | ign | 2.6 | 0.1 | 0% | 0.0 | 0% | 625.5 m: 0% / 0% ✓ |
| ✓ | Q271928 Palazzo Vecchio | keep | 63.2 | terrain at ground_at | tiles | 15.6 | -0.9 | 0% | 0.4 | 0% | 63.2 m: 0% / 0% ✓ |
| ✓ | Q2736564 Fuente de Cibeles | flatten | 644.5 | median terrain of the footprint | ign | 1.1 | – | – | – | – | 644.5 m: 0% / 0% ✓ |
| ✓ | Q28471 Real Monasterio de San Lorenzo de El Escorial | keep | 1026.0 | terrain at ground_at | ign | 12.9 | -1.0 | 0% | 2.8 | 0% | 1026.0 m: 0% / 0% ✓ |
| ✓ | Q2859883 Arco de la Victoria | flatten | 654.9 | median terrain of the footprint | ign | 1.3 | – | – | – | – | 654.9 m: 0% / 0% ✓ |
| ✓ | Q2919969 Torres de Colón | flatten | 654.7 | median terrain of the footprint | ign | 2.0 | – | – | – | – | 654.7 m: 0% / 0% ✓ |
| ✓ | Q33200 Mezquita-catedral de Córdoba | keep | 105.0 | terrain at ground_at | ign | 9.2 | -2.1 | 0% | 0.3 | 0% | 105.0 m: 0% / 0% ✓ |
| ✓ | Q3848635 Casita del Príncipe | keep | 937.5 | terrain at ground_at | ign | 8.2 | 0.4 | 0% | 1.5 | 0% | 937.5 m: 0% / 0% ✓ |
| ✓ | Q386413 Faro de Moncloa | flatten | 658.0 | median terrain of the footprint | ign | 4.2 | – | – | – | – | 658.0 m: 0% / 0% ✓ |
| ✓ | Q3891623 Palacio de Velázquez | flatten | 661.2 | median terrain of the footprint | ign | 2.1 | – | – | – | – | 661.2 m: 0% / 0% ✓ |
| ✓ | Q390150 Salisbury Cathedral | flatten | 45.7 | median terrain of the footprint | tiles | 1.3 | – | – | – | – | 45.7 m: 0% / 0% ✓ |
| ✓ | Q39054 Torre di Pisa (Leaning Tower of Pisa) and Piazza dei Miracoli | flatten | 5.9 | median terrain of the footprint | tiles | 3.1 | – | – | – | – | 5.9 m: 0% / 0% ✓ |
| ✓ | Q39671 Stonehenge | keep | 101.8 | terrain at ground_at | tiles | 2.9 | -0.1 | 0% | 0.0 | 0% | 101.8 m: 0% / 0% ✓ |
| ✓ | Q4115057 Madraza de Granada | keep | 684.4 | ground_elev | ign | 3.0 | -2.6 | 0% | -3.3 | 0% | 684.4 m: 0% / 0% ✓ |
| ✓ | Q429192 Capilla Real de Granada | keep | 684.3 | ground_elev | ign | 1.9 | -2.7 | 0% | 0.7 | 0% | 684.3 m: 0% / 0% ✓ |
| ✓ | Q459608 Bent Pyramid | keep | 56.6 | terrain at ground_at | tiles | 31.3 | 1.7 | 0% | 2.9 | 0% | 56.6 m: 0% / 0% ✓ |
| ✓ | Q477051 Archivo General de Indias | keep | 9.4 | terrain at ground_at | ign | 2.0 | -2.6 | 0% | 1.4 | 0% | 9.4 m: 0% / 0% ✓ |
| ✓ | Q48435 Basílica de la Sagrada Família | flatten | 30.9 | median terrain of the footprint | ign | 5.8 | – | – | – | – | 30.9 m: 0% / 0% ✓ |
| ✓ | Q4889526 Banco de España | flatten | 641.0 | median terrain of the footprint | ign | 5.0 | – | – | – | – | 625.5 m: 0% / 9%  |
| ✓ | Q5191859 Cuartel del Conde-Duque | keep | 660.0 | terrain at ground_at | ign | 13.3 | -2.8 | 0% | 0.6 | 0% | 660.0 m: 0% / 0% ✓ |
| ✓ | Q519568 Torre Moeve (Torre Cepsa) | flatten | 731.5 | median terrain of the footprint | ign | 1.8 | – | – | – | – | 731.5 m: 0% / 0% ✓ |
| ✓ | Q530129 Palacio Real de Aranjuez | flatten | 488.2 | median terrain of the footprint | ign | 5.8 | – | – | – | – | 488.2 m: 0% / 0% ✓ |
| ✓ | Q5419362 Catedral de Granada | keep | 681.9 | ground_elev | ign | 5.2 | -2.9 | 0% | 0.3 | 0% | 681.9 m: 0% / 0% ✓ |
| ✓ | Q5755509 Casa del Labrador | flatten | 491.0 | median terrain of the footprint | ign | 0.0 | – | – | – | – | 491.0 m: 0% / 0% ✓ |
| ✓ | Q5786 Arco di Costantino (Arch of Constantine) | flatten | 29.2 | median terrain of the footprint | tiles | 1.9 | – | – | – | – | 29.2 m: 0% / 0% ✓ |
| ✓ | Q5803317 Depósito elevado de Chamberí | flatten | 693.0 | median terrain of the footprint | ign | 0.2 | – | – | – | – | 693.0 m: 0% / 0% ✓ |
| ✓ | Q6057871 Palacio de Biblioteca y Museos Nacionales | flatten | 652.1 | median terrain of the footprint | ign | 7.1 | – | – | – | – | 652.1 m: 0% / 0% ✓ |
| ✓ | Q62378 Tower of London | keep | 9.6 | ground_elev | tiles | 7.8 | 1.4 | 0% | 2.5 | 0% | 9.6 m: 0% / 0% ✓ |
| ✓ | Q62408 Palace of Westminster | flatten | 1.8 | median terrain of the footprint | tiles | 5.5 | – | – | – | – | 1.8 m: 0% / 0% ✓ |
| ✓ | Q64436 Arc de Triomphe de l'Étoile | flatten | 62.3 | median terrain of the footprint | tiles | 4.2 | – | – | – | – | 62.3 m: 0% / 0% ✓ |
| ✓ | Q649426 Edificio España | flatten | 638.5 | median terrain of the footprint | ign | 5.6 | – | – | – | – | 638.5 m: 0% / 0% ✓ |
| ✓ | Q651643 Torre PwC (Torre Sacyr Vallehermoso) | flatten | 728.3 | median terrain of the footprint | ign | 7.2 | – | – | – | – | 728.3 m: 0% / 0% ✓ |
| ✓ | Q790099 Banteay Srei | flatten | 65.9 | median terrain of the footprint | tiles | 9.7 | – | – | – | – | 65.4 m: 2% / 15%  |
| ✓ | Q798826 Badaling Great Wall | keep | 656.8 | terrain at ground_at | tiles | 210.0 | -3.5 | 0% | 0.1 | 0% | 656.8 m: 0% / 0% ✓ |
| ✓ | Q80290 Forbidden City (Palace Museum) | flatten | 51.3 | median terrain of the footprint | tiles | 7.9 | – | – | – | – | 51.3 m: 0% / 0% ✓ |
| ✓ | Q80541 Sultan Ahmed Mosque (Blue Mosque) | keep | 39.6 | terrain at ground_at | tiles | 6.0 | 0.6 | 0% | 0.5 | 0% | 39.6 m: 0% / 0% ✓ |
| ✓ | Q82425 Brandenburger Tor | flatten | 39.6 | median terrain of the footprint | tiles | 4.1 | – | – | – | – | 39.6 m: 0% / 0% ✓ |
| ✓ | Q83973 Tiananmen (Gate of Heavenly Peace) | flatten | 49.7 | median terrain of the footprint | tiles | 4.7 | – | – | – | – | 49.2 m: 0% / 0% ✓ |
| ✓ | Q9054619 Palacio de las Cortes (Congreso de los Diputados) | flatten | 645.0 | median terrain of the footprint | ign | 4.0 | – | – | – | – | 645.0 m: 0% / 0% ✓ |
| ✓ | Q9064500 Puerta de Almodóvar | flatten | 110.1 | median terrain of the footprint | ign | 1.5 | – | – | – | – | 110.1 m: 0% / 0% ✓ |
| ✓ | Q9067027 Real Casa de Correos | flatten | 648.9 | median terrain of the footprint | ign | 3.0 | – | – | – | – | 648.9 m: 0% / 0% ✓ |
| ✓ | Q91413 San Gimignano | keep | 331.2 | terrain at ground_at | tiles | 45.5 | 0.3 | 0% | 0.2 | 0% | 331.2 m: 0% / 0% ✓ |
| ✓ | Q9188 Empire State Building | flatten | 15.0 | median terrain of the footprint | usgs | 3.2 | – | – | – | – | 15.0 m: 0% / 0% ✓ |
| ✓ | Q9202 Statue of Liberty | flatten | 4.9 | median terrain of the footprint | usgs | 2.7 | – | – | – | – | 4.9 m: 0% / 0% ✓ |
| ✓ | Q927265 Castillo de Cuéllar | keep | 882.0 | ground_elev | ign | 12.3 | 0.9 | 0% | 1.4 | 0% | 882.0 m: 0% / 0% ✓ |
| ✓ | Q943873 Torre del Oro | keep | 4.5 | terrain at ground_at | ign | 4.0 | -2.5 | 0% | 2.7 | 0% | 4.5 m: 0% / 0% ✓ |
| ✓ | Q953610 Torre de Cristal | flatten | 731.3 | median terrain of the footprint | ign | 2.9 | – | – | – | – | 731.3 m: 0% / 0% ✓ |
| ✓ | Q953919 Casita del Infante | keep | 1024.7 | terrain at ground_at | ign | 6.2 | -0.1 | 0% | 0.9 | 0% | 1024.7 m: 0% / 0% ✓ |
| ✓ | Q954839 Corral del Carbón | flatten | 684.1 | median terrain of the footprint | ign | 3.6 | – | – | – | – | 684.1 m: 0% / 0% ✓ |
| ✓ | Q956018 Plaza de España (Sevilla) | flatten | 8.0 | median terrain of the footprint | ign | 3.9 | – | – | – | – | 8.0 m: 0% / 0% ✓ |
| ✓ | Q962107 Puerta de Hierro | flatten | 594.9 | median terrain of the footprint | ign | 0.5 | – | – | – | – | 594.9 m: 0% / 0% ✓ |
| ✓ | Q97603021 El Bañuelo | keep | 692.5 | terrain at ground_at | ign | 5.6 | -4.0 | 0% | 2.3 | 0% | 692.5 m: 0% / 0% ✓ |
| ✓ | Q97625199 Torre de la Calahorra | keep | 96.0 | ground_elev | ign | 7.5 | -0.1 | 0% | -1.5 | 0% | 96.0 m: 0% / 0% ✓ |
| ✓ | Q98501260 Torres Bermejas | keep | 749.0 | terrain at ground_at | ign | 11.3 | -4.7 | 0% | 0.9 | 0% | 749.0 m: 0% / 0% ✓ |
| ✓ | Q989733 Torrespaña (El Pirulí) | flatten | 658.0 | median terrain of the footprint | ign | 0.6 | – | – | – | – | 658.0 m: 0% / 0% ✓ |
| ✓ | Q99309 Pantheon | flatten | 30.2 | median terrain of the footprint | tiles | 1.6 | – | – | – | – | 30.2 m: 0% / 0% ✓ |

## Accepted after review (≈)

- **Q79961 Cristo Redentor** — the model carries the top of Corcovado, sharper than SRTM: the game cuts the blunt summit down to it.
- **Q274141 Dolmabahçe Palace (Dolmabahçe Sarayı)** — the palace stands on a filled-in bay (dolma bahçe, the filled garden), flat just above the sea; SRTM sees its big garden trees, the hall itself and the wooded slope behind.
- **Q9141 Taj Mahal** — SRTM sees the trees of the gardens: the game cuts them down to the model's paths and lawns.
- **Q282554 Duomo di Siena (Cattedrale di Santa Maria Assunta), with its campanile, the Baptistery and the Duomo Nuovo** — levels from the OSM step counts (the 50 steps down to Piazza San Giovanni and the Baptistery); SRTM sees the Palazzo Reale, the museum and the houses as ground.
- **Q486382 Castel Sant'Angelo** — SRTM sees the pines of the park round the castle and the 7 m dry moat is real: the game cuts the ground down to the model's park and moat.
- **Q12512 St Peter's Basilica** — ground_elev fitted (34 m): what is left is SRTM mixing in the Vatican buildings around.
- **Q28785 Basilique du Sacré-Cœur** — the garden levels follow the step counts of OSM (they match the 263 steps of the rue Foyatier and the funicular's 36 m); the coarse surface model flattens the Butte and sees the trees.
- **Q118618 Neues Schloss Herrenchiemsee** — levels from the OSM step counts; the coarse terrain misses the 35 m canal (at the Chiemsee level) and sees the 25 m limes round the court.
- **Q4132 Summer Palace (Longevity Hill and Kunming Lake)** — the coarse surface model blurs the shore of Kunming Lake over ~100 m and sees the trees and roofs of Longevity Hill; the quay and courts follow the photos.
- **Q10288 Parthenon (with the Acropolis of Athens)** — the model carries the rock of the Acropolis, sharper than SRTM: the game cuts the blunt hill down to it.
- **Q10285 Colosseo (Colosseum)** — the Colosseum stands in the valley between the Palatine, the Esquiline and the Caelian: the level square around it is real.
- **Q1369687 Estadio Metropolitano** — a stadium on a slope; the game levels it at its median height (about 7 m of cut and 8 m of fill).
- **Q164027 Estadio Santiago Bernabéu** — a stadium on the slope of the Castellana; about 7 m of cut on the north side.
- **Q223665 Angkor Thom (South Gate)** — as at Angkor Wat, SRTM sees the forest canopy 15–20 m over the flat ground by the moat; the game levels it.
- **Q2981 Cathédrale Notre-Dame de Paris** — the footprint reaches down to the Seine quays: the fill is on the river side.
- **Q43473 Angkor Wat** — the footprint takes in the temple's terraces and the forest around (SRTM sees the trees); the game levels it.
- **Q45178 Sydney Opera House** — on the platform of Bennelong Point, a few metres above the water.
- **Q592846 Ta Prohm** — a flat site under tall forest: SRTM reads the canopy (31–41 m against ~33 m ground); the game levels it.
- **Q654024 Bayon** — as at Angkor Wat, SRTM sees the forest canopy round the flat clearing of the Bayon; the game levels it.
