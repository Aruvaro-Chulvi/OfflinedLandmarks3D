# Ground review

Made by `tools/review_ground.py` on 2026-12-29: how each model sits on the real ground of its area (`terrain.json`, from `tools/terrain.py`). See the tool for what the numbers mean.

Flagged (⚠): floating or buried more than 3 m along more than 5% of the edge / open floors.

Best fit: the height of y = 0 (as "keep") that leaves the least edge floating and the least open floor buried, and how much of each would remain; ✓ = both under 5 %, so the model fits its ground as "keep" at that height.

| | Model | ground | base (m) | from | terrain | drop in footprint (m) | floating max (m) | edge > 3 m | buried max (m) | floors > 3 m | best fit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ⚠ | Q22970105 Caleido (Torre Caleido) | keep | 698.0 | terrain at ground_at | ign | 22.5 | 20.0 | 29% | 3.3 | 0% | 681.0 m: 0% / 28%  |
| ≈ | Q274141 Dolmabahçe Palace (Dolmabahçe Sarayı) | keep | 2.3 | terrain at ground_at | gedtm | 15.6 | 0.4 | 0% | 10.7 | 25% | 4.8 m: 0% / 5%  |
| ≈ | Q12512 St Peter's Basilica | keep | 34.0 | ground_elev | tiles | 38.5 | 26.4 | 1% | 21.0 | 21% | 34.0 m: 1% / 21%  |
| ≈ | Q79961 Cristo Redentor | keep | 705.0 | terrain at ground_at | gedtm | 45.7 | 1.6 | 0% | 23.5 | 16% | 706.0 m: 0% / 15%  |
| ⚠ | Q652046 Mosque of Muhammad Ali (Alabaster Mosque) | keep | 103.6 | terrain at ground_at | tiles | 64.6 | 7.1 | 15% | 6.7 | 1% | 101.1 m: 5% / 10%  |
| ≈ | Q191739 Cattedrale di Santa Maria del Fiore (Florence Cathedral), with Giotto's Campanile and the Baptistery | keep | 51.7 | terrain at ground_at | gedtm | 15.8 | -1.1 | 0% | 9.4 | 15% | 55.7 m: 0% / 4% ✓ |
| ≈ | Q9141 Taj Mahal | keep | 158.8 | terrain at ground_at | gedtm | 15.9 | 7.6 | 9% | 6.1 | 6% | 159.8 m: 9% / 2%  |
| ≈ | Q486382 Castel Sant'Angelo | keep | 15.3 | terrain at ground_at | gedtm | 23.6 | 5.7 | 2% | 11.9 | 13% | 15.8 m: 2% / 12%  |
| ⚠ | Q2092717 Edificio Telefónica | keep | 660.7 | terrain at ground_at | ign | 4.5 | 11.0 | 14% | 0.3 | 0% | 660.7 m: 14% / 0%  |
| ⚠ | Q6057871 Palacio de Biblioteca y Museos Nacionales | keep | 652.7 | terrain at ground_at | ign | 7.7 | 21.7 | 11% | 0.3 | 0% | 633.7 m: 0% / 25%  |
| ≈ | Q28785 Basilique du Sacré-Cœur | keep | 124.3 | ground_elev | tiles | 41.0 | -12.1 | 0% | 9.2 | 9% | 130.3 m: 0% / 0% ✓ |
| ≈ | Q592846 Ta Prohm | keep | 24.6 | terrain at ground_at | gedtm | 15.3 | 4.8 | 7% | 4.7 | 1% | 22.6 m: 0% / 2% ✓ |
| ≈ | Q223665 Angkor Thom (South Gate) | keep | 27.5 | terrain at ground_at | gedtm | 11.8 | 5.5 | 7% | 3.6 | 0% | 25.0 m: 0% / 1% ✓ |
| ≈ | Q118618 Neues Schloss Herrenchiemsee | keep | 534.8 | terrain at ground_at | tiles | 22.9 | 1.2 | 0% | 5.6 | 6% | 536.3 m: 0% / 0% ✓ |
| ≈ | Q4132 Summer Palace (Longevity Hill and Kunming Lake) | keep | 49.7 | terrain at ground_at | tiles | 55.7 | 2.7 | 0% | 12.5 | 6% | 49.7 m: 0% / 6%  |
| ✓ | Q2946 Palace of Versailles | keep | 139.3 | terrain at ground_at | tiles | 43.6 | 16.2 | 3% | 13.0 | 3% | 137.3 m: 1% / 5%  |
| ✓ | Q10288 Parthenon (with the Acropolis of Athens) | keep | 153.7 | terrain at ground_at | gedtm | 54.1 | -6.7 | 0% | 18.3 | 4% | 162.7 m: 0% / 1% ✓ |
| ✓ | Q557337 Alcázar de Segovia | keep | 977.0 | ground_elev | ign | 63.7 | 3.3 | 1% | 14.5 | 3% | 976.5 m: 0% / 4% ✓ |
| ✓ | Q43473 Angkor Wat | keep | 22.0 | terrain at ground_at | gedtm | 14.6 | 5.7 | 2% | 9.1 | 1% | 21.0 m: 0% / 2% ✓ |
| ✓ | Q42646 Windsor Castle | keep | 52.1 | terrain at ground_at | tiles | 41.0 | 0.3 | 0% | 9.0 | 2% | 54.6 m: 0% / 1% ✓ |
| ✓ | Q131631 Nymphenburg Palace | keep | 520.6 | terrain at ground_at | tiles | 10.0 | 3.5 | 0% | 4.9 | 2% | 520.6 m: 0% / 2% ✓ |
| ✓ | Q178643 Süleymaniye Mosque | keep | 57.8 | terrain at ground_at | tiles | 24.6 | 0.1 | 0% | 5.2 | 2% | 60.3 m: 0% / 0% ✓ |
| ✓ | Q849711 Catedral de Santa María la Real de la Almudena | keep | 633.1 | terrain at ground_at | ign | 12.4 | -6.9 | 0% | 7.6 | 2% | 638.1 m: 0% / 0% ✓ |
| ✓ | Q15108264 Castillo de Pedraza | keep | 1067.5 | ground_elev | ign | 33.5 | 1.6 | 0% | 5.4 | 2% | 1068.5 m: 0% / 1% ✓ |
| ✓ | Q10285 Colosseo (Colosseum) | keep | 36.2 | terrain at ground_at | tiles | 15.8 | -0.0 | 0% | 6.9 | 1% | 39.2 m: 0% / 1% ✓ |
| ✓ | Q578075 Phnom Bakheng | keep | 78.3 | terrain at ground_at | tiles | 53.3 | 0.5 | 0% | 5.4 | 1% | 80.3 m: 0% / 0% ✓ |
| ✓ | Q212625 Alcázar de los Reyes Cristianos | keep | 99.1 | terrain at ground_at | ign | 6.9 | -0.1 | 0% | 3.9 | 1% | 100.1 m: 0% / 0% ✓ |
| ✓ | Q211252 Medina Azahara | keep | 188.0 | terrain at ground_at | ign | 61.8 | 1.4 | 0% | 7.6 | 1% | 189.5 m: 0% / 1% ✓ |
| ✓ | Q125445 Temple of Heaven | keep | 47.4 | terrain at ground_at | tiles | 6.8 | 4.6 | 1% | 1.6 | 0% | 45.9 m: 0% / 0% ✓ |
| ✓ | Q648075 Anfiteatro de Itálica | keep | 9.9 | ground_elev | ign | 18.8 | -5.4 | 0% | 4.6 | 1% | 11.4 m: 0% / 0% ✓ |
| ✓ | Q2969574 Castillo de la Mota | keep | 737.9 | ground_elev | ign | 13.5 | 1.2 | 0% | 4.6 | 1% | 738.9 m: 0% / 0% ✓ |
| ✓ | Q37200 Great Pyramid of Giza | keep | 59.7 | terrain at ground_at | gedtm | 58.7 | 0.8 | 0% | 8.1 | 1% | 61.2 m: 0% / 0% ✓ |
| ✓ | Q790099 Banteay Srei | keep | 47.4 | terrain at ground_at | gedtm | 6.0 | -0.0 | 0% | 3.7 | 1% | 48.4 m: 0% / 0% ✓ |
| ✓ | Q162052 Schloss Linderhof | keep | 960.5 | terrain at ground_at | tiles | 62.7 | 0.2 | 0% | 5.3 | 1% | 962.0 m: 0% / 0% ✓ |
| ✓ | Q282554 Duomo di Siena (Cattedrale di Santa Maria Assunta), with its campanile, the Baptistery and the Duomo Nuovo | keep | 356.3 | terrain at ground_at | gedtm | 20.2 | 0.6 | 0% | 3.7 | 1% | 356.8 m: 0% / 0% ✓ |
| ✓ | Q45178 Sydney Opera House | keep | 2.0 | terrain at ground_at | gedtm | 7.3 | -4.8 | 0% | 3.8 | 1% | 3.0 m: 0% / 0% ✓ |
| ✓ | Q41135 Changling, tomb of the Yongle Emperor (Ming Tombs) | keep | 146.6 | terrain at ground_at | gedtm | 26.7 | 1.2 | 0% | 6.2 | 1% | 147.1 m: 0% / 0% ✓ |
| ✓ | Q1190961 Palazzo Pubblico and Piazza del Campo | keep | 339.6 | terrain at ground_at | tiles | 24.1 | 0.0 | 0% | 3.7 | 1% | 340.1 m: 0% / 0% ✓ |
| ✓ | Q1013093 Castillo nuevo de Manzanares el Real | keep | 922.0 | terrain at ground_at | ign | 10.5 | 0.2 | 0% | 3.9 | 1% | 923.0 m: 0% / 0% ✓ |
| ✓ | Q188977 Les Invalides | keep | 37.3 | terrain at ground_at | gedtm | 7.8 | -3.9 | 0% | 4.1 | 0% | 38.3 m: 0% / 0% ✓ |
| ✓ | Q956018 Plaza de España (Sevilla) | keep | 8.8 | terrain at ground_at | ign | 3.6 | 3.1 | 0% | 0.3 | 0% | 8.3 m: 0% / 0% ✓ |
| ✓ | Q1972987 Palacio Real de Riofrío | keep | 1053.0 | terrain at ground_at | ign | 6.0 | 0.0 | 0% | 4.4 | 0% | 1053.0 m: 0% / 0% ✓ |
| ✓ | Q47476 Alhambra | keep | 773.7 | terrain at ground_at | ign | 74.7 | 1.3 | 0% | 3.9 | 0% | 774.2 m: 0% / 0% ✓ |
| ✓ | Q498261 Real Alcázar de Sevilla | keep | 10.0 | terrain at ground_at | ign | 9.0 | 0.6 | 0% | 3.9 | 0% | 10.5 m: 0% / 0% ✓ |
| ✓ | Q4152 Schloss Neuschwanstein | keep | 960.0 | ground_elev | tiles | 33.0 | -21.3 | 0% | 5.4 | 0% | 960.0 m: 0% / 0% ✓ |
| ✓ | Q43159474 Balcón de Europa | keep | 21.0 | ground_elev | ign | 23.8 | -0.0 | 0% | 3.2 | 0% | 21.0 m: 0% / 0% ✓ |
| ✓ | Q80290 Forbidden City (Palace Museum) | keep | 51.5 | terrain at ground_at | tiles | 8.6 | 2.7 | 0% | 3.1 | 0% | 51.5 m: 0% / 0% ✓ |
| ✓ | Q1063195 Torre de Madrid | keep | 638.0 | terrain at ground_at | ign | 5.0 | -0.1 | 0% | 0.2 | 0% | 638.0 m: 0% / 0% ✓ |
| ✓ | Q1123180 Catedral Primada de Toledo | keep | 514.1 | terrain at ground_at | ign | 16.2 | -0.0 | 0% | 1.3 | 0% | 514.1 m: 0% / 0% ✓ |
| ✓ | Q1123493 Plaza Mayor de Madrid | keep | 651.0 | terrain at ground_at | ign | 7.0 | -0.1 | 0% | 1.0 | 0% | 651.0 m: 0% / 0% ✓ |
| ✓ | Q1140249 Templo de Debod | keep | 647.0 | terrain at ground_at | ign | 2.0 | 1.7 | 0% | 0.2 | 0% | 647.0 m: 0% / 0% ✓ |
| ✓ | Q1140634 Puerta de Alcalá | keep | 656.0 | terrain at ground_at | ign | 1.1 | -0.1 | 0% | 0.2 | 0% | 656.0 m: 0% / 0% ✓ |
| ✓ | Q1141262 Puerta de Europa (Torres KIO) | keep | 729.9 | terrain at ground_at | ign | 1.3 | -0.1 | 0% | 0.2 | 0% | 729.9 m: 0% / 0% ✓ |
| ✓ | Q11845 Castillo de Coca | keep | 767.1 | terrain at ground_at | ign | 19.4 | -0.2 | 0% | 2.2 | 0% | 767.1 m: 0% / 0% ✓ |
| ✓ | Q12495 Burj Khalifa | keep | 12.5 | terrain at ground_at | gedtm | 14.0 | -0.0 | 0% | 0.7 | 0% | 12.5 m: 0% / 0% ✓ |
| ✓ | Q12506 Hagia Sophia (Ayasofya) | keep | 39.3 | terrain at ground_at | tiles | 13.6 | -0.1 | 0% | 0.6 | 0% | 39.3 m: 0% / 0% ✓ |
| ✓ | Q1289106 Monasterio de San Juan de los Reyes | keep | 502.8 | terrain at ground_at | ign | 11.8 | 0.0 | 0% | 0.5 | 0% | 502.8 m: 0% / 0% ✓ |
| ✓ | Q129846 Saint Basil's Cathedral (Cathedral of the Intercession on the Moat), with the Kremlin wall and the Spasskaya Tower | keep | 149.7 | terrain at ground_at | tiles | 8.4 | -0.1 | 0% | 0.4 | 0% | 149.7 m: 0% / 0% ✓ |
| ✓ | Q1324080 Mezquita del Cristo de la Luz | keep | 508.0 | terrain at ground_at | ign | 14.9 | 0.1 | 0% | 1.4 | 0% | 508.0 m: 0% / 0% ✓ |
| ✓ | Q1326589 Alcázar de Toledo | keep | 546.3 | terrain at ground_at | ign | 16.0 | 0.2 | 0% | 2.9 | 0% | 546.3 m: 0% / 0% ✓ |
| ✓ | Q13444093 Meidum Pyramid | keep | 38.9 | terrain at ground_at | tiles | 20.5 | 0.1 | 0% | 0.6 | 0% | 38.9 m: 0% / 0% ✓ |
| ✓ | Q135332 Red Pyramid | keep | 58.2 | terrain at ground_at | gedtm | 3.7 | -0.2 | 0% | 2.5 | 0% | 58.2 m: 0% / 0% ✓ |
| ✓ | Q1364354 Torre Emperador Castellana (Torre Espacio) | keep | 732.6 | terrain at ground_at | ign | 5.8 | -0.1 | 0% | 0.2 | 0% | 732.6 m: 0% / 0% ✓ |
| ✓ | Q1364394 Torre Picasso | keep | 683.3 | terrain at ground_at | ign | 7.6 | -4.1 | 0% | 0.6 | 0% | 683.3 m: 0% / 0% ✓ |
| ✓ | Q1368571 Palacio Real de El Pardo | keep | 610.6 | terrain at ground_at | ign | 5.8 | -1.0 | 0% | 2.1 | 0% | 610.6 m: 0% / 0% ✓ |
| ✓ | Q1369687 Estadio Metropolitano | keep | 663.0 | terrain at ground_at | ign | 14.5 | -0.9 | 0% | -0.3 | 0% | 663.0 m: 0% / 0% ✓ |
| ✓ | Q1402296 Catedral de Ávila | keep | 1131.0 | terrain at ground_at | ign | 3.3 | -4.2 | 0% | 0.7 | 0% | 1131.0 m: 0% / 0% ✓ |
| ✓ | Q1431985 Aeródromo de Cuatro Vientos | keep | 688.0 | terrain at ground_at | ign | 4.0 | -0.2 | 0% | 0.2 | 0% | 688.0 m: 0% / 0% ✓ |
| ✓ | Q1499912 Catedral de Segovia | keep | 1003.2 | terrain at ground_at | ign | 8.2 | -0.0 | 0% | 0.3 | 0% | 1003.2 m: 0% / 0% ✓ |
| ✓ | Q1540732 Palacio Real de La Granja de San Ildefonso | keep | 1192.0 | terrain at ground_at | ign | 5.1 | 0.1 | 0% | 0.4 | 0% | 1192.0 m: 0% / 0% ✓ |
| ✓ | Q156675 Wieskirche | keep | 874.8 | terrain at ground_at | gedtm | 4.7 | 0.0 | 0% | 1.2 | 0% | 874.8 m: 0% / 0% ✓ |
| ✓ | Q1568115 Santa María la Blanca | keep | 507.3 | terrain at ground_at | ign | 6.9 | -0.1 | 0% | 1.6 | 0% | 507.3 m: 0% / 0% ✓ |
| ✓ | Q160112 Museo del Prado | keep | 634.7 | terrain at ground_at | ign | 10.1 | -0.1 | 0% | 0.9 | 0% | 634.7 m: 0% / 0% ✓ |
| ✓ | Q161988 Schloss Hohenschwangau | keep | 845.0 | ground_elev | tiles | 17.1 | 2.7 | 0% | 2.8 | 0% | 845.0 m: 0% / 0% ✓ |
| ✓ | Q1620086 Hipódromo de la Zarzuela | keep | 604.4 | terrain at ground_at | ign | 40.8 | 2.5 | 0% | 1.1 | 0% | 604.4 m: 0% / 0% ✓ |
| ✓ | Q164027 Estadio Santiago Bernabéu | keep | 689.0 | terrain at ground_at | ign | 11.3 | 0.0 | 0% | 0.3 | 0% | 689.0 m: 0% / 0% ✓ |
| ✓ | Q166276 Aeropuerto Adolfo Suárez Madrid-Barajas — Terminal 4 | keep | 614.0 | ground_elev | ign | 6.0 | 2.7 | 0% | 2.6 | 0% | 614.0 m: 0% / 0% ✓ |
| ✓ | Q170495 Topkapı Palace (Topkapı Sarayı) | keep | 48.8 | ground_elev | tiles | 24.2 | -3.1 | 0% | 2.9 | 0% | 48.8 m: 0% / 0% ✓ |
| ✓ | Q171517 Palacio Real de Madrid | keep | 640.0 | terrain at ground_at | ign | 12.8 | 0.2 | 0% | 1.5 | 0% | 640.0 m: 0% / 0% ✓ |
| ✓ | Q173882 St Paul's Cathedral | keep | 16.2 | terrain at ground_at | tiles | 2.0 | 0.6 | 0% | 0.8 | 0% | 16.2 m: 0% / 0% ✓ |
| ✓ | Q1752772 Monasterio de Santa María de El Paular | keep | 1154.2 | terrain at ground_at | ign | 8.8 | -0.0 | 0% | 0.7 | 0% | 1154.2 m: 0% / 0% ✓ |
| ✓ | Q1811506 Sinagoga del Tránsito | keep | 507.2 | terrain at ground_at | ign | 5.1 | -0.1 | 0% | 0.3 | 0% | 507.2 m: 0% / 0% ✓ |
| ✓ | Q1849031 Palacio de Cibeles | keep | 644.7 | terrain at ground_at | ign | 6.0 | -0.0 | 0% | 0.3 | 0% | 644.7 m: 0% / 0% ✓ |
| ✓ | Q185382 Fontana di Trevi | keep | 32.8 | terrain at ground_at | tiles | 4.7 | -0.2 | 0% | 2.4 | 0% | 32.8 m: 0% / 0% ✓ |
| ✓ | Q18808444 Templo de Diana (Mérida) | keep | 225.0 | terrain at ground_at | ign | 2.6 | -0.1 | 0% | 2.4 | 0% | 225.0 m: 0% / 0% ✓ |
| ✓ | Q188856 Panthéon | keep | 66.3 | terrain at ground_at | tiles | 4.4 | 0.4 | 0% | 1.9 | 0% | 66.3 m: 0% / 0% ✓ |
| ✓ | Q192418 Pyramid of Djoser | keep | 56.6 | terrain at ground_at | gedtm | 5.5 | 2.6 | 0% | 1.9 | 0% | 56.6 m: 0% / 0% ✓ |
| ✓ | Q1984155 Circo romano de Mérida | keep | 214.9 | ground_elev | ign | 5.9 | 0.1 | 0% | 2.4 | 0% | 214.9 m: 0% / 0% ✓ |
| ✓ | Q211250 Teatro Real | keep | 638.7 | terrain at ground_at | ign | 2.5 | -5.3 | 0% | 0.3 | 0% | 638.7 m: 0% / 0% ✓ |
| ✓ | Q23093 Estación de Atocha | keep | 620.1 | terrain at ground_at | ign | 2.5 | 1.1 | 0% | 0.3 | 0% | 620.1 m: 0% / 0% ✓ |
| ✓ | Q231606 Catedral de Sevilla | keep | 10.0 | terrain at ground_at | ign | 2.5 | -0.1 | 0% | 0.3 | 0% | 10.0 m: 0% / 0% ✓ |
| ✓ | Q2360379 Anfiteatro de Mérida | keep | 227.0 | ground_elev | ign | 11.1 | -0.9 | 0% | 2.7 | 0% | 227.0 m: 0% / 0% ✓ |
| ✓ | Q243 Torre Eiffel / Tour Eiffel | keep | 40.1 | terrain at ground_at | tiles | 4.8 | -0.1 | 0% | 0.3 | 0% | 40.1 m: 0% / 0% ✓ |
| ✓ | Q2452989 Puerta de Elvira | keep | 687.8 | terrain at ground_at | ign | 3.1 | -0.1 | 0% | 0.4 | 0% | 687.8 m: 0% / 0% ✓ |
| ✓ | Q2473884 Real Basílica de San Francisco el Grande | keep | 634.5 | terrain at ground_at | ign | 9.8 | -4.6 | 0% | 0.4 | 0% | 634.5 m: 0% / 0% ✓ |
| ✓ | Q2643179 Sinagoga de Córdoba | keep | 109.0 | terrain at ground_at | ign | 1.6 | -0.1 | 0% | 0.2 | 0% | 109.0 m: 0% / 0% ✓ |
| ✓ | Q2657591 Puerta de Toledo | keep | 625.4 | terrain at ground_at | ign | 3.2 | -0.1 | 0% | 0.2 | 0% | 625.4 m: 0% / 0% ✓ |
| ✓ | Q2700544 Teatro romano de Mérida | keep | 223.8 | terrain at ground_at | ign | 11.3 | -0.2 | 0% | 1.8 | 0% | 223.8 m: 0% / 0% ✓ |
| ✓ | Q271928 Palazzo Vecchio | keep | 63.2 | terrain at ground_at | tiles | 16.7 | 0.1 | 0% | 0.7 | 0% | 63.2 m: 0% / 0% ✓ |
| ✓ | Q2736564 Fuente de Cibeles | keep | 645.2 | terrain at ground_at | ign | 2.0 | -0.1 | 0% | 0.2 | 0% | 645.2 m: 0% / 0% ✓ |
| ✓ | Q28471 Real Monasterio de San Lorenzo de El Escorial | keep | 1026.0 | terrain at ground_at | ign | 16.1 | 0.5 | 0% | 2.2 | 0% | 1026.0 m: 0% / 0% ✓ |
| ✓ | Q2859883 Arco de la Victoria | keep | 655.0 | terrain at ground_at | ign | 2.3 | 0.1 | 0% | 0.4 | 0% | 655.0 m: 0% / 0% ✓ |
| ✓ | Q2919969 Torres de Colón | keep | 654.5 | terrain at ground_at | ign | 2.0 | -0.1 | 0% | 0.3 | 0% | 654.5 m: 0% / 0% ✓ |
| ✓ | Q2981 Cathédrale Notre-Dame de Paris | keep | 38.2 | terrain at ground_at | tiles | 12.9 | 0.3 | 0% | 0.4 | 0% | 38.2 m: 0% / 0% ✓ |
| ✓ | Q3050235 Murallas de Ávila | keep | 1118.9 | terrain at ground_at | ign | 63.2 | -0.3 | 0% | 0.6 | 0% | 1118.9 m: 0% / 0% ✓ |
| ✓ | Q33200 Mezquita-catedral de Córdoba | keep | 105.0 | terrain at ground_at | ign | 9.1 | -0.0 | 0% | 0.3 | 0% | 105.0 m: 0% / 0% ✓ |
| ✓ | Q3848635 Casita del Príncipe | keep | 937.3 | terrain at ground_at | ign | 9.5 | -0.1 | 0% | 0.8 | 0% | 937.3 m: 0% / 0% ✓ |
| ✓ | Q386413 Faro de Moncloa | keep | 657.5 | terrain at ground_at | ign | 4.4 | 0.6 | 0% | 0.5 | 0% | 657.5 m: 0% / 0% ✓ |
| ✓ | Q3891623 Palacio de Velázquez | keep | 661.1 | terrain at ground_at | ign | 3.1 | -0.1 | 0% | 0.3 | 0% | 661.1 m: 0% / 0% ✓ |
| ✓ | Q390150 Salisbury Cathedral | keep | 45.6 | terrain at ground_at | tiles | 1.4 | 0.5 | 0% | 0.6 | 0% | 45.6 m: 0% / 0% ✓ |
| ✓ | Q39054 Torre di Pisa (Leaning Tower of Pisa) and Piazza dei Miracoli | keep | 5.3 | terrain at ground_at | gedtm | 4.2 | 1.8 | 0% | 0.7 | 0% | 5.3 m: 0% / 0% ✓ |
| ✓ | Q39671 Stonehenge | keep | 101.8 | terrain at ground_at | tiles | 3.3 | -0.1 | 0% | 0.4 | 0% | 101.8 m: 0% / 0% ✓ |
| ✓ | Q4115057 Madraza de Granada | keep | 684.4 | ground_elev | ign | 4.0 | -0.0 | 0% | 0.3 | 0% | 684.4 m: 0% / 0% ✓ |
| ✓ | Q429192 Capilla Real de Granada | keep | 684.3 | ground_elev | ign | 2.5 | 0.1 | 0% | 0.7 | 0% | 684.3 m: 0% / 0% ✓ |
| ✓ | Q459608 Bent Pyramid | keep | 57.5 | terrain at ground_at | gedtm | 31.5 | 0.4 | 0% | 2.6 | 0% | 57.5 m: 0% / 0% ✓ |
| ✓ | Q477051 Archivo General de Indias | keep | 9.5 | terrain at ground_at | ign | 2.4 | -0.1 | 0% | 0.4 | 0% | 9.5 m: 0% / 0% ✓ |
| ✓ | Q48435 Basílica de la Sagrada Família | keep | 31.5 | terrain at ground_at | ign | 5.7 | 0.0 | 0% | 0.4 | 0% | 31.5 m: 0% / 0% ✓ |
| ✓ | Q4889526 Banco de España | keep | 641.0 | terrain at ground_at | ign | 5.0 | -0.2 | 0% | 1.5 | 0% | 641.0 m: 0% / 0% ✓ |
| ✓ | Q506234 Altare della Patria (Vittoriano) | keep | 21.8 | terrain at ground_at | gedtm | 25.5 | -12.0 | 0% | 2.2 | 0% | 21.8 m: 0% / 0% ✓ |
| ✓ | Q5191859 Cuartel del Conde-Duque | keep | 660.0 | terrain at ground_at | ign | 13.8 | -0.1 | 0% | 0.8 | 0% | 660.0 m: 0% / 0% ✓ |
| ✓ | Q519568 Torre Moeve (Torre Cepsa) | keep | 731.0 | terrain at ground_at | ign | 1.7 | -0.1 | 0% | 0.2 | 0% | 731.0 m: 0% / 0% ✓ |
| ✓ | Q530129 Palacio Real de Aranjuez | keep | 490.1 | terrain at ground_at | ign | 6.0 | 2.9 | 0% | 0.9 | 0% | 490.1 m: 0% / 0% ✓ |
| ✓ | Q5419362 Catedral de Granada | keep | 681.9 | ground_elev | ign | 5.6 | -0.2 | 0% | 0.2 | 0% | 681.9 m: 0% / 0% ✓ |
| ✓ | Q5755509 Casa del Labrador | keep | 491.0 | terrain at ground_at | ign | 0.3 | 0.0 | 0% | 0.2 | 0% | 491.0 m: 0% / 0% ✓ |
| ✓ | Q5786 Arco di Costantino (Arch of Constantine) | keep | 21.5 | terrain at ground_at | gedtm | 2.1 | -0.1 | 0% | 0.5 | 0% | 21.5 m: 0% / 0% ✓ |
| ✓ | Q5803317 Depósito elevado de Chamberí | keep | 693.0 | terrain at ground_at | ign | 0.7 | -0.2 | 0% | 0.3 | 0% | 693.0 m: 0% / 0% ✓ |
| ✓ | Q62378 Tower of London | keep | 9.6 | ground_elev | tiles | 10.0 | 1.9 | 0% | 2.5 | 0% | 9.6 m: 0% / 0% ✓ |
| ✓ | Q62408 Palace of Westminster | keep | 1.1 | terrain at ground_at | tiles | 6.1 | -0.2 | 0% | 2.3 | 0% | 1.1 m: 0% / 0% ✓ |
| ✓ | Q64436 Arc de Triomphe de l'Étoile | keep | 55.2 | terrain at ground_at | gedtm | 5.0 | 0.4 | 0% | 2.1 | 0% | 55.2 m: 0% / 0% ✓ |
| ✓ | Q649426 Edificio España | keep | 638.7 | terrain at ground_at | ign | 6.1 | -9.3 | 0% | 0.3 | 0% | 638.7 m: 0% / 0% ✓ |
| ✓ | Q651643 Torre PwC (Torre Sacyr Vallehermoso) | keep | 727.2 | terrain at ground_at | ign | 7.3 | -1.8 | 0% | 1.0 | 0% | 727.2 m: 0% / 0% ✓ |
| ✓ | Q654024 Bayon | keep | 26.4 | terrain at ground_at | gedtm | 8.4 | 0.0 | 0% | 3.0 | 0% | 26.4 m: 0% / 0% ✓ |
| ✓ | Q676203 Machu Picchu | keep | 2441.0 | terrain at ground_at | tiles | 108.1 | 1.3 | 0% | 2.4 | 0% | 2441.0 m: 0% / 0% ✓ |
| ✓ | Q798826 Badaling Great Wall | keep | 656.8 | terrain at ground_at | tiles | 211.5 | 0.9 | 0% | 0.8 | 0% | 656.8 m: 0% / 0% ✓ |
| ✓ | Q80541 Sultan Ahmed Mosque (Blue Mosque) | keep | 37.4 | terrain at ground_at | gedtm | 8.7 | 1.2 | 0% | 1.4 | 0% | 37.4 m: 0% / 0% ✓ |
| ✓ | Q82425 Brandenburger Tor | keep | 38.3 | terrain at ground_at | gedtm | 3.4 | -0.1 | 0% | 0.2 | 0% | 38.3 m: 0% / 0% ✓ |
| ✓ | Q83973 Tiananmen (Gate of Heavenly Peace) | keep | 45.0 | terrain at ground_at | gedtm | 7.2 | 2.8 | 0% | 2.8 | 0% | 45.0 m: 0% / 0% ✓ |
| ✓ | Q9054619 Palacio de las Cortes (Congreso de los Diputados) | keep | 644.9 | terrain at ground_at | ign | 4.4 | -0.1 | 0% | 1.0 | 0% | 644.9 m: 0% / 0% ✓ |
| ✓ | Q9064500 Puerta de Almodóvar | keep | 110.0 | terrain at ground_at | ign | 2.2 | -0.1 | 0% | 0.4 | 0% | 110.0 m: 0% / 0% ✓ |
| ✓ | Q9067027 Real Casa de Correos | keep | 649.0 | terrain at ground_at | ign | 3.5 | -0.1 | 0% | 0.3 | 0% | 649.0 m: 0% / 0% ✓ |
| ✓ | Q91274 Galata Tower | keep | 52.9 | terrain at ground_at | gedtm | 10.2 | -0.7 | 0% | 0.4 | 0% | 52.9 m: 0% / 0% ✓ |
| ✓ | Q91413 San Gimignano | keep | 331.2 | terrain at ground_at | tiles | 48.2 | 0.3 | 0% | 0.7 | 0% | 331.2 m: 0% / 0% ✓ |
| ✓ | Q9188 Empire State Building | keep | 15.2 | terrain at ground_at | usgs | 3.2 | 0.9 | 0% | 0.3 | 0% | 15.2 m: 0% / 0% ✓ |
| ✓ | Q9202 Statue of Liberty | keep | 4.9 | terrain at ground_at | usgs | 5.0 | 0.1 | 0% | 0.3 | 0% | 4.9 m: 0% / 0% ✓ |
| ✓ | Q927265 Castillo de Cuéllar | keep | 882.0 | ground_elev | ign | 13.2 | 1.1 | 0% | 1.6 | 0% | 882.0 m: 0% / 0% ✓ |
| ✓ | Q943873 Torre del Oro | keep | 4.5 | terrain at ground_at | ign | 4.3 | -0.1 | 0% | 1.4 | 0% | 4.5 m: 0% / 0% ✓ |
| ✓ | Q953610 Torre de Cristal | keep | 730.6 | terrain at ground_at | ign | 2.4 | -0.4 | 0% | 0.3 | 0% | 730.6 m: 0% / 0% ✓ |
| ✓ | Q953919 Casita del Infante | keep | 1024.9 | terrain at ground_at | ign | 7.6 | 0.1 | 0% | 1.1 | 0% | 1024.9 m: 0% / 0% ✓ |
| ✓ | Q954839 Corral del Carbón | keep | 683.6 | terrain at ground_at | ign | 4.0 | -0.1 | 0% | 0.4 | 0% | 683.6 m: 0% / 0% ✓ |
| ✓ | Q962107 Puerta de Hierro | keep | 595.0 | terrain at ground_at | ign | 1.6 | -0.0 | 0% | 0.2 | 0% | 595.0 m: 0% / 0% ✓ |
| ✓ | Q97603021 El Bañuelo | keep | 690.5 | terrain at ground_at | ign | 11.4 | 0.3 | 0% | 2.5 | 0% | 690.5 m: 0% / 0% ✓ |
| ✓ | Q97625199 Torre de la Calahorra | keep | 96.0 | ground_elev | ign | 8.1 | 0.4 | 0% | 0.0 | 0% | 96.0 m: 0% / 0% ✓ |
| ✓ | Q98501260 Torres Bermejas | keep | 749.3 | terrain at ground_at | ign | 16.2 | 0.8 | 0% | 2.0 | 0% | 749.3 m: 0% / 0% ✓ |
| ✓ | Q989733 Torrespaña (El Pirulí) | keep | 658.0 | terrain at ground_at | ign | 0.7 | 0.0 | 0% | -141.7 | 0% | 658.0 m: 0% / 0% ✓ |
| ✓ | Q99309 Pantheon | keep | 30.0 | terrain at ground_at | tiles | 2.1 | -0.1 | 0% | 0.7 | 0% | 30.0 m: 0% / 0% ✓ |

## Accepted after review (≈)

- **Q274141 Dolmabahçe Palace (Dolmabahçe Sarayı)** — the palace stands on a filled-in bay (dolma bahçe, the filled garden), flat just above the sea; SRTM sees its big garden trees, the hall itself and the wooded slope behind.
- **Q12512 St Peter's Basilica** — ground_elev fitted (34 m): what is left is SRTM mixing in the Vatican buildings around.
- **Q79961 Cristo Redentor** — the model carries the top of Corcovado, sharper than SRTM: the game cuts the blunt summit down to it.
- **Q191739 Cattedrale di Santa Maria del Fiore (Florence Cathedral), with Giotto's Campanile and the Baptistery** — the Piazza del Duomo and Piazza San Giovanni are almost flat; the 11 m spread is SRTM seeing the houses round the squares.
- **Q9141 Taj Mahal** — SRTM sees the trees of the gardens: the game cuts them down to the model's paths and lawns.
- **Q486382 Castel Sant'Angelo** — SRTM sees the pines of the park round the castle and the 7 m dry moat is real: the game cuts the ground down to the model's park and moat.
- **Q28785 Basilique du Sacré-Cœur** — the garden levels follow the step counts of OSM (they match the 263 steps of the rue Foyatier and the funicular's 36 m); the coarse surface model flattens the Butte and sees the trees.
- **Q592846 Ta Prohm** — a flat site under tall forest: SRTM reads the canopy (31–41 m against ~33 m ground); the game levels it.
- **Q223665 Angkor Thom (South Gate)** — as at Angkor Wat, SRTM sees the forest canopy 15–20 m over the flat ground by the moat; the game levels it.
- **Q118618 Neues Schloss Herrenchiemsee** — levels from the OSM step counts; the coarse terrain misses the 35 m canal (at the Chiemsee level) and sees the 25 m limes round the court.
- **Q4132 Summer Palace (Longevity Hill and Kunming Lake)** — the coarse surface model blurs the shore of Kunming Lake over ~100 m and sees the trees and roofs of Longevity Hill; the quay and courts follow the photos.
