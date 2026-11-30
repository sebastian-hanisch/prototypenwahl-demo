# Lernen als Überdecken: Muss jeder Punkt gedeckt sein? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-prototypenwahl-demo.streamlit.app/)**

Demo der Reihe **„Alles abgedeckt, und dann?“** in der „Konzepte“-Reihe der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Sie nimmt die Mengenüberdeckung
([mengenueberdeckung-demo](https://github.com/sebastian-hanisch/mengenueberdeckung-demo), [mengenueberdeckung-schranke-demo](https://github.com/sebastian-hanisch/mengenueberdeckung-schranke-demo))
als **Lernverfahren**: Wenige gespeicherte Beispielpunkte (**Prototypen**) sollen zwei Klassen beschreiben, und gesucht ist die billigste Auswahl. Die benannte Schwäche, um die es geht:
Eine bewiesen kleinste Auswahl ist optimal **für ihre Kostenfunktion**; die enthält weder den Testfehler noch eine Regel, welche von mehreren gleich guten Lösungen man nimmt.

**Der Befund ist zum Teil negativ:** Zu einem verlässlich besseren Klassifikator wird die Überdeckung auf den Daten dieser Demo nicht. Alle Daten sind **erfunden** (zwei Klassen in der Ebene).

## Warum dieses Problem

Ein Löser, der „optimal“ meldet, beantwortet nur die Frage, die man ihm gestellt hat. Bei der Prototypenwahl lässt sich das ansehen: Eine einzige Modellentscheidung (muss jeder Trainingspunkt gedeckt sein?) ändert den Testfehler bei 10 % vertauschten Labels stark, und unter den optimalen Lösungen liegen meist solche mit verschiedenem Testfehler (in 172 von 200 Instanzen unter 20 gezogenen, Standardwelt).

## Die Kernbotschaft

Eine bewiesen kleinste Auswahl ist nur so gut wie die Frage, die man dem Löser stellt. Verlangt man, dass die Prototypen jeden Trainingspunkt ihrer Klasse abdecken, muss auch jeder Punkt mit falschem Label abgedeckt werden: Auf erfundenen Daten mit 10 % vertauschten Labels (zwei Klassen in der Ebene, Radius 0,18, Strafe 1 je fremdem Punkt, 200 Instanzen) machte das **36,3 %** Testfehler; durfte ein Punkt für Kosten 1 offen bleiben, waren es bei sonst gleichem Modell **19,0 %**. Zum besseren Klassifikator wird die Überdeckung damit nicht: Auf derselben Datenart lag „auffällige Punkte streichen, dann k-Medoids“ mit 6,0 Prototypen auf beiden Messsätzen vor der Überdeckung mit abgestimmtem Radius 0,17 (im Mittel 7,1 Prototypen), um **0,56** bzw. 0,50 Punkte. Bekam jede Seite je Datenart eine feste, auf anderen Instanzen gewählte Einstellung, lag die Überdeckung in keiner von acht Datenarten auf beiden Messsätzen vor k-Medoids mit eigener Zahl je Klasse und in vier auf beiden dahinter; in der Datenart „Ring um einen Klumpen“ lag sie auf nur einem der beiden Sätze vorn. Wählten beide ihre Einstellung je Instanz selbst (fünf Datenarten), lag sie nur in der Ring-Datenart auf beiden Sätzen vor dem vorab gewählten k-Medoids-Gegner (0,64 bzw. 0,83 Punkte); in der Datenart „2 gegen 8“ lag sie auf nur einem der beiden vorn. Dass der Vorsprung in der Ring-Datenart daher kommt, dass die Überdeckung die Zahl der Prototypen je Klasse selbst bestimmt, zeigt die Messung nicht: Gegen k-NN und gegen k-Medoids mit für diese Datenart fest gewählten Zahlen war dort auf keinem der beiden Sätze etwas nachweisbar, und die Selbstwahl machte den k-Medoids-Gegner schlechter (um 0,76 Punkte auf dem ersten Satz; auf dem zweiten nicht nachweisbar). Die Intervalle sind nicht für Mehrfachvergleiche korrigiert.

1. Vor dem Optimieren steht, was das Modell verlangt.
2. „Bewiesen optimal“ heißt optimal für die Kosten, nicht für den Testfehler; in der gemessenen Standardwelt gab es meist mehrere gleich gute Lösungen.
3. Ein Vergleich gilt nur zusammen mit der Antwort, woher die Einstellung des Gegners kommt.

## Modell

* **Daten:** zwei Klassen in der Ebene, je Klasse einige Gauß-Klumpen (Streuung 0,08, Zentren gleichverteilt im Einheitsquadrat); 150 Trainingspunkte (eine Welt mit 450) und 2000 Testpunkte; ein fester Anteil der Labels ist vertauscht, in Training und Test. Acht **Welten** (Bauarten): 3 + 3 Klumpen (Standard, 10 %), 1 + 1, 6 + 6, 2 gegen 8, ein Ring (Radius 0,32) um einen Klumpen, ohne vertauschte Labels, mit 20 %, mit 450 Trainingspunkten. Zufall nur aus SplitMix64 (`ptw_rng.py`).
* **Überdeckung je Klasse** (eigene schlichte Fassung **nach der Idee von** Bien und Tibshirani, 2011): Kandidat ist jeder Trainingspunkt der Klasse; er deckt die eigenen Punkte im Radius r. Kosten: 1 je Prototyp (oder 1/n) plus λ je fremdem Punkt im Radius; ein eigener Punkt darf für Kosten 1 **offen** bleiben. Gelöst exakt mit HiGHS (`mip_rel_gap = 0`, nur Status 0 gilt als bewiesen, Knotenbudget). Zweites Ziel in fester Reihenfolge: kleinste Kosten, wenigste Prototypen, kleinste Abstandssumme zu den gedeckten eigenen Punkten („zentralste“). Gerechnet wird in ganzen Zahlen; exakte Gleichstände der Abstandssumme (Unterschiede unter etwa 10⁻⁵) entscheidet eine feste Rangfolge. Eine Klasse ohne Prototyp bekommt ihren Medoid.
* **Einordnen:** Klasse des nächsten Prototyps (bei gleichem Abstand der kleinere Listenplatz).
* **Abstand zum Original:** Das Verfahren von Bien/Tibshirani ([arXiv 1202.5933](https://arxiv.org/abs/1202.5933), Annals of Applied Statistics 5(4); Einleitung und Abschnitte zu Modell und Lösungsverfahren im Volltext gelesen) ist **nicht** nachgebaut. Dort kann **jeder** Trainingspunkt Prototyp einer Klasse sein, hier nur ein Punkt der eigenen Klasse. Die Kosten je Prototyp sind dort eine Grundgebühr (meist 1/n) plus die Zahl der fremden Punkte im Radius, je offenem Punkt 1; gelöst wird gierig oder über ein gerundetes lineares Programm, der Radius lässt sich per Kreuzvalidierung wählen, und die Stärke des Verfahrens sehen die Autoren vor allem in der Deutbarkeit. Der Schalter „Grundkosten 1/n“ rechnet **mit λ = 1** die Kosten je Prototyp wie dort, hier **exakt** gelöst und mit den Kandidaten der eigenen Klasse; mit λ = 0,5 oder 2 sind es andere Kosten.

Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Gegner:** Wilson-Bereinigung (Punkt streichen, wenn die Mehrheit seiner 3 nächsten Nachbarn ein anderes Label hat), danach je Klasse **k-Medoids** (PAM: BUILD und SWAP) oder **k-Means** (Lloyd, Start k-means++, 5 Starts); dieselben ohne Bereinigung; **k-NN**; Bereinigung + 1-NN. Eine Klasse, die die Bereinigung ganz streicht, bekäme beim Gegner keinen Prototyp.
* **Einstellungen** (Radius und λ, k bzw. (k_A, k_B), k von k-NN) werden je Verfahren **auf Abstimm-Instanzen** gewählt (Standardwelt: Instanzen 100 bis 199; übrige Welten: 100 bis 159) und auf anderen gemessen: Standardwelt 200 bis 399 sowie ein zweiter Satz 400 bis 599; je Welt 200 bis 299 und ein zweiter Satz 300 bis 399.
* **Raster** (Regel, vor der Messung mit dem feinen Raster festgelegt): Der Radius läuft in gleich großen Schritten von 0,015 ab 0,08 bis 0,29, dazu kommen alle Radien des früheren groben Rasters (0,08, 0,12, 0,15, 0,18, 0,21, 0,25, 0,30), zusammen 21; alle Fassungen der Überdeckung nutzen es. λ bleibt bei 0,5, 1 und 2, damit sich beim Radius nur eine Sache ändert; in einigen Fassungen ist ein Ende davon gewählt. Liegt eine auf den Abstimm-Instanzen gewählte Einstellung am Rand ihres Rasters, wird es dort verlängert, entschieden allein nach den Abstimm-Instanzen. Beim Radius war das nicht nötig. Das k-NN-Raster ist um 63 und 89 verlängert, weil im früheren Raster in zwei Welten (1 + 1, 450 Punkte) das größte k (45) gewählt war; es bleibt gewählt und liegt jetzt innen. k = 1 bei k-Medoids und k-Means (1 + 1) ist der kleinstmögliche Wert. `tools/ptw_make_tables.py --rand` prüft die Regel, `--check` ebenfalls.
* **Selbstwahl:** 5-fache Kreuzvalidierung auf den 150 Trainingspunkten jeder Instanz (Falte = Index modulo 5). Die Überdeckung wählt den Radius aus **demselben Raster** wie bei der festen Einstellung (λ fest auf dem Standardwert), k-Medoids k gemeinsam oder (k_A, k_B) aus 14 × 14 Paaren, k-NN k aus demselben k-NN-Raster. Welche k-Medoids-Fassung als Gegner gilt, wird je Welt auf den Instanzen 100 bis 159 entschieden.
* **Vergleiche** sind gepaart über dieselben Instanzen; „Überdeckung minus X“ in Fehlerpunkten, Intervall Mittel ± 1,96 Standardfehler. **Negativ heißt: Die Überdeckung macht weniger Fehler.** Ein Intervall mit 0 belegt keine Gleichheit. Für viele Intervalle zugleich ist **nicht korrigiert** (acht Welten, zwei Messsätze, mehrere Gegner). Deshalb heißt in den Welten-Vergleichen etwas nur dann Vorsprung oder Rückstand, wenn es auf **beiden** Messsätzen nachweisbar ist; Treffer auf nur einem Satz heißen so.
* **Vorgerechnet:** Alle Reihen stehen in `ptw_tabellen.json`; Erzeuger `tools/ptw_make_tables.py` (`--alle`, in Teilen je Welt mit `--teile`, Stichprobe mit `--check`). Die Rechnung dauerte mit 4 Prozessen knapp eine Stunde (einmal gemessen).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: erfundene Daten, Testfehler in Prozent. Die Zahlen der folgenden Tabellen rechnet `tests/test_claims.py` aus `ptw_tabellen.json` nach; `--check` rechnet eine Stichprobe der Tabelle neu.

### Muss jeder Punkt gedeckt sein?

Standardwelt (10 % vertauschte Labels), λ = 1, 200 Instanzen (ein Messsatz); gleicher Radius, gleiche Strafe, gleicher Löser, nur die Deckpflicht ändert sich. Die vier Radien dieses Experiments sind fest vorgegeben und nicht abgestimmt. In Klammern die mittlere Zahl der Prototypen; „Zufall“ sind je Klasse gleich viele zufällige Punkte.

| Radius | Deckpflicht | Zufall dazu | Auslassen | Zufall dazu | Pflicht minus Auslassen | Pflicht schlechter als Zufall |
|---|---|---|---|---|---|---|
| 0,08 | 34,64 (41,0) | 26,11 | 19,51 (18,3) | 27,34 | +15,13 | 192 von 200 |
| 0,12 | 37,02 (24,4) | 26,90 | 19,16 (11,9) | 29,22 | +17,86 | 182 von 200 |
| 0,18 | 36,30 (13,7) | 28,13 | 18,97 (6,5) | 32,48 | +17,33 | 159 von 200 |
| 0,25 | 33,79 (8,6) | 30,60 | 19,46 (4,9) | 35,16 | +14,33 | 115 von 200 |

„Schlechter als Zufall“ gilt hier **bei 10 % vertauschten Labels**. Ohne vertauschte Labels ist die vollständige Deckung bei Radius 0,18 weit besser als Zufall (11,06 gegen 18,89 %), nicht aber bei 0,08 (13,40 gegen 12,43 %).

**Woher der Schaden kommt:** Nimmt man die falschen Labels weg (Welt ohne vertauschte Labels) oder bereinigt man vorher (Wilson: gestrichen werden Punkte, die der Mehrheit ihrer 3 Nachbarn widersprechen, nicht gezielt die vertauschten), schrumpft der Abstand. In den 12 Zeilen dieser drei Varianten (je vier Radien) liegt er zwischen −0,72 und +3,77 Punkten: Das Auslassen liegt in 8 Zeilen nachweisbar vorn, in 2 ist nichts nachweisbar, in 2 (beide Radius 0,25 ohne vertauschte Labels) liegt die **vollständige Deckung vorn**. Bei Radius 0,18: ohne vertauschte Labels +1,46, nach Bereinigung +1,19. Die Welten mit und ohne vertauschte Labels haben verschiedene Instanzen; die Differenz wird immer innerhalb derselben Instanzen gebildet.

### Der Gegner mit derselben Grundidee (Standardwelt, 200 Instanzen)

| Verfahren (abgestimmt) | Fehler Mittel | Punkte | Überdeckung minus dieses (95 %) | Überdeckung besser / schlechter |
|---|---|---|---|---|
| Überdeckung (Radius 0,17, λ 1,0) | 19,02 | 7,1 | | |
| Bereinigung + Überdeckung (Radius 0,18, λ 0,5) | 18,91 | 6,9 | +0,11 (−0,07 bis +0,29) | 78 / 115 |
| Überdeckung gierig (gleiche Einstellung) | 19,23 | 8,1 | −0,21 (−0,37 bis −0,06) | 118 / 65 |
| Überdeckung, Grundkosten 1/n (gleiche Einstellung) | 19,03 | 9,0 | −0,01 (−0,10 bis +0,08) | 75 / 49 |
| k-Medoids (k = 3) | 19,61 | 6,0 | −0,59 (−1,10 bis −0,09) | 85 / 110 |
| **Bereinigung + k-Medoids (k = 3)** | **18,46** | 6,0 | **+0,56 (+0,32 bis +0,79)** | 58 / 135 |
| k-Means (k = 3) | 22,40 | 6,0 | −3,38 (−4,20 bis −2,55) | 134 / 65 |
| Bereinigung + k-Means (k = 3) | 18,28 | 6,0 | +0,74 (+0,50 bis +0,98) | 43 / 151 |
| 15-NN | 18,69 | 150 | +0,33 (+0,15 bis +0,52) | 65 / 129 |
| Bereinigung + 9-NN | 18,73 | 118,2 | +0,29 (+0,09 bis +0,48) | 67 / 130 |
| Bereinigung + 1-NN | 19,73 | 118,2 | −0,71 (−0,98 bis −0,44) | 122 / 70 |

Diese Tabelle stammt von **einem** Messsatz. Einen zweiten gibt es für Bereinigung + k-Medoids und 15-NN; die übrigen Zeilen sind Ergebnisse auf nur einem Satz.

* **Zweiter Instanzsatz** (400 bis 599, nie abgestimmt): Überdeckung 17,76 %, Bereinigung + k-Medoids 17,26 %, 15-NN 17,50 %. Überdeckung minus k-Medoids **+0,50 (+0,30 bis +0,69)**, 58-mal besser, 135-mal schlechter; minus 15-NN **+0,27 (+0,11 bis +0,43)**. Auf beiden 200er-Sätzen der Standardwelt liegt die Überdeckung hinter beiden.
* **Gegen k-Medoids ohne Bereinigung trügt das Mittel** (ein Satz): −0,59 im Mittel, aber besser nur in 85 Instanzen und schlechter in 110.
* **Die Bereinigung** bringt bei jeweils gleicher Einstellung k-Medoids 1,15 Punkte (+0,71 bis +1,59), k-Means 4,12 (+3,34 bis +4,89), der Überdeckung nichts Nachweisbares (+0,07; −0,12 bis +0,26). Deutung (nicht gemessen): Die Strafe für fremde Punkte wirkt ähnlich wie eine Bereinigung.
* **Gierig gegen exakt** bei gleichem Radius und gleicher Strafe (ein Satz): Gierig macht 0,21 Punkte mehr Fehler (0,06 bis 0,37) und braucht 8,1 statt 7,1 Prototypen; nach Bereinigung ist der Abstand nicht nachweisbar (+0,01; −0,09 bis +0,11). Das gilt für die gewählten Gleichstandsregeln.
* **PAM schwächt den Gegner nicht messbar** (60 Instanzen 200 bis 259, k = 3 nach Bereinigung): gleiches Abstandsziel wie die exakte k-Medoids-Lösung in 111 von 120 Klassen, sonst höchstens 3,7 % größer; Testfehler 19,37 gegen 19,40 % (Differenz −0,03; −0,07 bis +0,01).
* **Kurve (beschreibend, keine Auswahl daraus):** Überdeckung über den Radius (λ = 1), hier sechs der 21 Radien (die ganze Reihe zeigt die App): 4,9 Prototypen 19,46 %, 5,5: 18,98, 6,5: 18,97, 8,8: 19,14, 11,9: 19,16, 18,3: 19,51. Der kleinste Wert dieses Satzes liegt bei Radius 0,185 (18,95 %), nicht bei dem auf den Abstimm-Instanzen gewählten 0,17. Bereinigung + k-Medoids: 4 Prototypen 22,97 %, 6: 18,46, 8: 18,93, 10: 19,31, 12: 19,45, 18: 19,91, 20: 19,87. Bei rund 6 Prototypen liegt k-Medoids tiefer, bei 12 und 18 die Überdeckung; die Zahlen sind verschieden und nicht gepaart verglichen.

### Woher kommt die Einstellung? Je Welt fest abgestimmt

Überdeckung mit (Radius, λ) und Bereinigung + k-Medoids mit eigener Zahl je Klasse, beide je Welt auf den Abstimm-Instanzen gewählt. 100 Instanzen je Satz.

| Welt | Radius, λ | (k_A, k_B) | Überdeckung minus k-Medoids, 200 bis 299 | dasselbe, 300 bis 399 |
|---|---|---|---|---|
| Standard | 0,17, 1,0 | (3, 3) | +0,50 (+0,14 bis +0,86) | +0,62 (+0,31 bis +0,92) |
| 1 + 1 | 0,21, 1,0 | (1, 1) | +0,21 (0,00 bis +0,41) | +0,20 (+0,04 bis +0,35) |
| 6 + 6 | 0,14, 1,0 | (5, 5) | −0,31 (−0,77 bis +0,15) | +0,32 (−0,17 bis +0,82) |
| 2 gegen 8 | 0,21, 1,0 | (2, 5) | −0,28 (−0,65 bis +0,09) | −0,43 (−0,89 bis +0,03) |
| Ring | 0,23, 1,0 | (5, 9) | +0,28 (−0,16 bis +0,72) | −0,68 (−1,19 bis −0,16) |
| ohne vertauschte Labels | 0,21, 0,5 | (3, 3) | +0,51 (+0,25 bis +0,77) | +0,27 (+0,05 bis +0,49) |
| 20 % vertauschte Labels | 0,155, 1,0 | (3, 3) | +0,07 (−0,38 bis +0,52) | +0,48 (−0,04 bis +0,99) |
| 450 Trainingspunkte | 0,21, 1,0 | (3, 3) | +0,44 (+0,24 bis +0,63) | +0,56 (+0,40 bis +0,73) |

* **Auf beiden Sätzen** liegt die Überdeckung in keiner der acht Welten vorn und in vier dahinter (Standard, 1 + 1, ohne vertauschte Labels, 450 Punkte). Das Intervall bei 1 + 1 im ersten Satz beginnt bei +0,003 und schließt 0 nur knapp aus.
* **Auf nur einem Satz** liegt sie in der Ring-Welt vorn (zweiter Satz, 0,68 Punkte); im ersten ist dort nichts nachweisbar. In 6 + 6, 2 gegen 8 und 20 % ist auf keinem Satz etwas nachweisbar. Die Intervalle sind nicht für Mehrfachvergleiche korrigiert.
* Gegen k-Medoids mit **gemeinsamem** k (auf den Abstimm-Instanzen nie besser als die Fassung je Klasse, weil in ihr enthalten) liegt die Überdeckung in zwei Welten auf je nur einem Satz vorn: in 2 gegen 8 (k = 8) im ersten um 0,78 Punkte, im Ring (k = 9) im zweiten um 1,34.
* Gegen je Welt abgestimmtes **k-NN** liegt die Überdeckung in keiner Welt auf einem der beiden Sätze nachweisbar vorn. Auf beiden Sätzen dahinter ist sie in drei Welten (Standard, ohne vertauschte Labels, 450 Punkte), auf nur einem in vier (1 + 1 und 6 + 6 im zweiten, Ring im ersten, 20 % im zweiten); in 2 gegen 8 ist auf keinem Satz etwas nachweisbar (erster Satz: 4 Welten hinten, 4 offen; zweiter: 6 hinten, 2 offen).

### Übertragen: Einstellungen der Standardwelt unverändert

Hier läuft Bereinigung + k-Medoids mit **k = 3 aus der Standardwelt**. Überdeckung minus Gegner (erster / zweiter Satz): Standard +0,50 / +0,62, 1 + 1 −0,40 / −0,77, 6 + 6 −3,88 / −3,64, 2 gegen 8 −2,02 / −2,68, Ring −6,16 / −6,15, ohne vertauschte Labels +0,49 / +0,34, 20 % +0,06 / 0,00, 450 Punkte +0,42 / +0,58. In 1 + 1, 6 + 6, 2 gegen 8 und Ring liegt die Überdeckung auf beiden Sätzen nachweisbar vorn, **gegen eine Zahl, die für eine andere Welt gewählt wurde**.

### Selbstwahl je Instanz (Kreuzvalidierung, fünf Welten)

| Welt | gewählter k-Medoids-Gegner | minus Gegner, 200 bis 299 | dasselbe, 300 bis 399 | minus k-NN, 200 bis 299 | dasselbe, 300 bis 399 |
|---|---|---|---|---|---|
| Standard | gemeinsames k | +0,18 (−0,25 bis +0,61) | +0,03 (−0,34 bis +0,39) | +0,25 (−0,10 bis +0,60) | +0,04 (−0,29 bis +0,37) |
| 1 + 1 | gemeinsames k | +0,09 (−0,14 bis +0,32) | −0,07 (−0,26 bis +0,12) | −0,02 (−0,34 bis +0,31) | −0,05 (−0,23 bis +0,14) |
| 6 + 6 | gemeinsames k | −0,23 (−0,79 bis +0,32) | +0,31 (−0,21 bis +0,83) | −0,37 (−0,87 bis +0,13) | −0,10 (−0,57 bis +0,37) |
| 2 gegen 8 | (k_A, k_B) | −0,25 (−0,55 bis +0,05) | −0,51 (−0,88 bis −0,13) | −0,37 (−0,75 bis +0,01) | −0,68 (−1,07 bis −0,29) |
| Ring | (k_A, k_B) | **−0,64 (−1,07 bis −0,21)** | **−0,83 (−1,30 bis −0,37)** | 0,00 (−0,38 bis +0,38) | −0,05 (−0,43 bis +0,33) |

* **Auf beiden Sätzen** liegt die Überdeckung nur in der Ring-Welt vor dem gewählten k-Medoids-Gegner; gegen k-NN ist dort nichts nachweisbar. **Auf nur einem Satz** (dem zweiten) liegt sie in 2 gegen 8 vor beiden Gegnern. In Standard, 1 + 1 und 6 + 6 ist gegen beide auf keinem Satz etwas nachweisbar. Gegen diese beiden selbstwählenden Gegner liegt sie auf keinem Satz nachweisbar dahinter.
* **Gegenprobe gegen k-Medoids mit je Welt fest gewählten Zahlen** (Überdeckung weiter mit Selbstwahl): In Standard (+0,71 und +0,65) und 1 + 1 (+0,30 und +0,18) liegt sie auf beiden Sätzen dahinter, in 6 + 6 nur auf dem zweiten (+0,64). In 2 gegen 8 liegt sie nur auf dem zweiten vorn (−0,43; das Intervall endet knapp unter 0). In der Ring-Welt ist auf keinem Satz etwas nachweisbar (+0,12; −0,27 bis +0,51 und −0,41; −0,96 bis +0,14).
* **Die Selbstwahl kann dem Gegner schaden.** Gewählter k-Medoids-Gegner mit Selbstwahl minus dieselbe Fassung mit fester Zahl, dieselben Instanzen: In Standard (+0,53 und +0,62) und 1 + 1 (+0,21 und +0,25) macht er auf beiden Sätzen nachweisbar mehr Fehler, in der Ring-Welt nachweisbar nur auf dem ersten (+0,76; +0,40 bis +1,12; zweiter +0,42; −0,02 bis +0,86), in 6 + 6 und 2 gegen 8 auf keinem. Der Vorsprung in der Ring-Welt belegt deshalb nicht, dass er daher kommt, dass die Überdeckung die Zahl der Prototypen je Klasse selbst bestimmt.
* **Der Überdeckung selbst** schadet oder nützt die Selbstwahl gegenüber ihrer festen Einstellung in keiner der fünf Welten auf einem der Sätze nachweisbar. Standardwelt, erster Satz: 19,37 gegen 19,16 % mit der festen Einstellung (dieselben 100 Instanzen, +0,21; −0,09 bis +0,51); zweiter Satz +0,03; −0,24 bis +0,30.

### Gleich gute Lösungen

Standardwelt, abgestimmte Einstellung, je Instanz 20 Überdeckungen mit **denselben Kosten und derselben Zahl** von Prototypen, gezogen über zufällige Zweitziele (also **nicht gleichverteilt**): Schon 5 Ziehungen liefern in 190 von 200 Instanzen verschiedene Auswahlen. Testfehler im Mittel über die Instanzen: kleinster 18,73, Mittel 18,99, größter 19,29 %; Spanne je Instanz im Median 0,35, höchstens 5,25 Punkte. Alle 20 Ziehungen ergeben dieselbe Auswahl in 10 Instanzen, denselben Fehler in 28. Die „zentralste“ liegt bei 19,02 %; ob sie sich vom Mittel der Ziehungen unterscheidet, ist nicht getestet. Den kleinsten Wert kann niemand wählen, er braucht die Testdaten. Diese Spanne (eine Größe aus 20 Ziehungen, die mit der Zahl der Ziehungen wächst) lässt sich nicht mit den gepaarten Abständen oben verrechnen.

## Befunde und Korrekturen gegenüber früheren Rechnungen

### Feineres Radiusraster statt des groben

Die vorige Fassung dieser Messung stufte den Radius der Überdeckung nur in sieben Werten ab (zwischen 0,15 und 0,30 nur 0,18, 0,21 und 0,25), während k-Medoids jedes Zahlenpaar von 1 bis 14 zur Wahl hatte. Eine unabhängige Prüfung beanstandete das. Alle Welten sind mit dem Raster oben neu abgestimmt und auf beiden Messsätzen neu gemessen. Gegenüber dem groben Raster:

* **Gewählte Radien:** Standard 0,17 statt 0,18 (auf den Abstimm-Instanzen 17,891 gegen 17,895 %, praktisch gleich), 6 + 6 jetzt 0,14 mit λ 1 statt 0,18 mit λ 0,5, Ring 0,23 statt 0,25, 20 % vertauschte Labels 0,155 statt 0,18; in den vier übrigen Welten bleibt 0,21. Die gewählten k von k-NN sind dieselben.
* **Ring-Welt, fest abgestimmt:** vorher auf dem ersten Satz nachweisbar dahinter (+0,68) und auf dem zweiten offen (−0,27), jetzt auf dem ersten offen (+0,28) und auf dem zweiten nachweisbar vorn (−0,68). Der frühere Satz, die Überdeckung sei in keiner Welt auf einem der Sätze nachweisbar besser als k-Medoids mit eigener Zahl je Klasse, gilt damit nicht mehr. Auf beiden Sätzen vorn ist sie weiterhin in keiner Welt, auf beiden dahinter in denselben vier.
* **k-NN, fest abgestimmt:** Die Zählung je Satz bleibt (4 hinten und 4 offen, dann 6 und 2), die Welten haben sich verschoben: im ersten Satz jetzt die Standardwelt statt 6 + 6, im zweiten 20 % statt Ring.
* **Standardwelt, 200 Instanzen:** Überdeckung 19,02 % mit 7,1 Prototypen statt 18,97 % mit 6,5. Rückstand gegen Bereinigung + k-Medoids 0,56 statt 0,51 (zweiter Satz 0,50 statt 0,55), gegen 15-NN 0,33 und 0,27 statt 0,29 und 0,32. Gierig gegen exakt 0,21 statt 0,31 Punkte.
* **Selbstwahl:** Auf beiden Sätzen vor dem gewählten k-Medoids-Gegner bleibt allein die Ring-Welt (0,64 und 0,83 statt 0,69 und 0,80 Punkte). Mit dem groben Raster unterschied sich die Selbstwahl der Überdeckung in einzelnen Fällen nachweisbar von ihrer festen Einstellung (Ring, erster Satz, um 0,60 Punkte besser als mit festem Radius 0,25; 6 + 6, zweiter, um 0,56 und 2 gegen 8, erster, um 0,27 schlechter); jetzt in keinem.
* **Unverändert:** Experiment 1 (eigene, feste Radien) und die PAM-Probe. Beim Übertragen verschieben sich die Werte, die Urteile gegen k-Medoids mit k = 3 bleiben.

### Gegenüber den Rechnungen vor dem Bau

Vor dem Bau gab es Rechnungen mit einem anderen Zufallsgenerator und anderen Instanzen. Alle Zahlen oben sind neu gemessen; alle Einstellungen wurden neu gewählt. Verändert hat sich:

* **Standardeinstellung** der Überdeckung: Radius 0,17 und λ 1 statt 0,21 und 0,5. Deckpflicht gegen Auslassen: 36,3 gegen 19,0 % statt 35,9 gegen 17,9 %; der Rückstand gegen Bereinigung + k-Medoids 0,56 statt 0,54 Punkte.
* **15-NN:** früher auf einem der Instanzsätze nicht nachweisbar anders, jetzt auf beiden 200er-Sätzen hinten (+0,33 und +0,27).
* **Ring-Welt, fest abgestimmt:** früher als Ausnahme geführt (Überdeckung 0,69 Punkte vorn). Jetzt liegt sie nur auf dem zweiten Satz nachweisbar vorn, auf dem ersten ist nichts nachweisbar; das Urteil in dieser Welt hängt am Radius (siehe oben).
* **Selbstwahl:** früher in keiner Welt nachweisbar besser als der gewählte Gegner. Jetzt in der Ring-Welt auf beiden Sätzen besser als der gewählte k-Medoids-Gegner, nicht nachweisbar besser als k-NN oder als k-Medoids mit fest gewählten Zahlen. Standardwelt: früher knapp schlechter (+0,31), jetzt nicht nachweisbar anders (+0,18 und +0,03).
* **Rest ohne falsche Labels:** früher blieb in allen gemessenen Fällen ein kleiner Vorsprung des Auslassens. Mit den Radien 0,12 und 0,25 dazu gilt das nicht: Bei Radius 0,25 ohne vertauschte Labels liegt die vollständige Deckung vorn.
* **Kurve:** früher lag k-Medoids ab 6 Prototypen vorn oder gleichauf. Jetzt liegt bei 12 und 18 Prototypen die Überdeckung tiefer (beschreibend).
* **Neu hinzugekommen:** der zweite Instanzsatz je Welt, weil mehrere dieser Abstände unter 1 Punkt liegen und sich zwischen den Rechnungen umgekehrt hatten.

## Ehrliche Grenzen

- **Erfundene Daten:** zwei Klassen in zwei Dimensionen, runde Gauß-Klumpen (Streuung 0,08) bzw. ein Ring, vertauschte Labels nach festem Anteil, auch in den Testpunkten. Über echte Daten sagt die Demo nichts.
- **Eigene schlichte Fassungen:** Die Überdeckung ist nicht das Verfahren von Bien/Tibshirani; k-Medoids ist PAM (BUILD und SWAP), k-Means Lloyd mit Start k-means++ (5 Starts), die Bereinigung ist die Regel mit 3 Nachbarn.
- **Abstände unter einem Fehlerpunkt** zwischen guten Verfahren sind klein im Verhältnis zur Streuung je Instanz; sie sind nur über viele Instanzen mit Intervall zu lesen und können mit anderen Instanzsätzen anders ausfallen.
- **Intervalle** sind Mittel ± 1,96 Standardfehler der gepaarten Differenzen; ein Intervall mit 0 belegt keine Gleichheit. Für mehrere Intervalle zugleich ist **nicht korrigiert**, und es sind viele (acht Welten, zwei Messsätze, mehrere Gegner): Ein einzelnes, knapp neben 0 liegendes Intervall kann Zufall sein. Ohne Zusatz heißt „vorn“ oder „dahinter“ beim Vergleich der Welten und beim Gegner mit zwei Messsätzen: auf beiden. Wo es nur einen Messsatz gibt (Deckpflicht und die meisten Zeilen der Gegner-Tabelle), steht das dabei.
- **Raster:** Der Radius wird in Schritten von 0,015 von 0,08 bis 0,29 gewählt, dazu aus den Werten des früheren Rasters (0,08, 0,12, 0,15, 0,18, 0,21, 0,25 und 0,30); λ nur aus 0,5, 1 und 2, und in einigen Welten und Fassungen liegt die gewählte λ bei 0,5 oder 2, also am Ende dieser drei Werte. Ein anderes Raster kann einzelne Urteile ändern: Mit dem früheren, gröberen Radiusraster fiel das Urteil in der Ring-Welt anders aus.
- **Die Nachbarzahl 3** der Bereinigung wurde nicht abgestimmt; **λ** bei der Kreuzvalidierung ist fest (der auf der Standardwelt gewählte Wert).
- **Selbstwahl am Rasterende:** In der Welt 1 + 1 wählt die Kreuzvalidierung je Instanz oft das Ende des Rasters (Überdeckung: Radius 0,30 in 56 und 58 von 100 Instanzen je Messsatz; k-NN: k = 89 in 63 und 60); bei Gleichstand gewinnt der größere Radius bzw. das größere k. Die Randregel gilt für die feste Einstellung, nicht für diese Wahl je Instanz.
- **Gleiche Lösungen aus Zufallsgewichten** (Experiment 4) sind nicht gleichverteilt über alle Lösungen mit diesen Kosten.
- **Knotenbudget:** HiGHS bekommt eine Knotengrenze; wird eine Lösung darin nicht bewiesen, zeigt die App eine Meldung statt eines Optimums.
- **Vorgerechnet:** Alle Reihen und Tabellen stehen fertig in `ptw_tabellen.json` (Erzeuger `tools/ptw_make_tables.py`, mit `--check`). Sie hängen an den gewählten Einstellungen; andere Regler zeigen nur die einzelne Instanz.
- **Plattformen:** Bei mehreren gleich teuren Lösungen unterhalb der Gleichstandstoleranz könnte eine andere Löserversion anders wählen; die Tests vergleichen neu gerechnete Fehler deshalb mit Toleranz.

## Bewusst nicht umgesetzt

Das Verfahren von Bien/Tibshirani (gierige Regel, gerundetes lineares Programm, Wahl des Radius mit 1-Standardfehler-Regel); LVQ, Stützvektormaschinen, Set Covering Machine und andere Editierverfahren; mehr als zwei Klassen, höhere Dimension, schiefe Klassenanteile, echte Daten; eine Abstimmung der Nachbarzahl der Bereinigung; eine Messung der Deutbarkeit; Kreuzvalidierung in den Welten ohne vertauschte Labels, mit 20 % und mit 450 Trainingspunkten (die App sagt dort „nicht gemessen“); eine gleichverteilte Ziehung aus allen optimalen Lösungen.

## Tests

269 Tests (`pytest tests`, einige Minuten; mit `-n 4` aus pytest-xdist deutlich kürzer):

* **Mini-Tests je Einheit** an sieben Punkten auf einer Zahlengeraden, alle von Hand gerechnet (`tests/test_algorithm.py`).
* **Orakel** (`tests/test_oracle_prototypenwahl.py`): exakte Überdeckung gegen das Aufzählen aller Prototypmengen mit exakten Brüchen (mit und ohne Deckpflicht, Grundkosten 1 und 1/n), gierig nie billiger, PAM nie unter der Aufzählung, k-Medoids als eigenes ganzzahliges Programm gegen die Aufzählung, k-NN, Wilson und nächster Prototyp gegen Schleifenfassungen.
* **Eigenschaften** (Umordnen, Umbenennen, Verschieben und Skalieren, gleiche Kosten und Anzahl der Alternativen), **Verdikte** an gesetzten Werten, **Presets** (Zufalls-Seeds nach der Regel „gepaarte Differenz am nächsten am Median“), **Claims** (die Zahlen dieser README gegen die Tabelle, dazu die Stichprobe `--check` mit Toleranz), **AppTest** (jeder Knopf, jedes Preset, Regler an den Rändern, Permalink), Layout, Footer, Laufzeit-Importe, `modul_frisch`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `ptw_constants.py` | Welten, Raster, Instanzsätze, Regler, Presets |
| `ptw_rng.py` | SplitMix64 (gleiche Zufallsfolgen auf jeder Plattform) |
| `ptw_daten.py` | Erzeuger der erfundenen Daten |
| `ptw_ueberdeckung.py` | Überdeckung je Klasse: Deckmatrix, Kosten, zwei Stufen mit HiGHS, gierig, Medoid-Ersatz, Prüfer |
| `ptw_gegner.py` | Wilson-Bereinigung, PAM, k-Means, k-NN, nächster Prototyp |
| `ptw_auswahl.py` | Kreuzvalidierung, gleich gute Lösungen |
| `ptw_statistik.py` | gepaarte Kennzahlen, Zufallsprototypen |
| `ptw_evaluation.py` | Auswertung, eingefrorene Reihen, Verdikte, Kernbotschaft |
| `ptw_visualization.py` | Plotly-Abbildungen |
| `ptw_pdf.py` | PDF-Bericht |
| `ptw_texte.py` | Texte, die App und README teilen |
| `ptw_presets.py`, `ptw_layout.py` | Presets und Permalink, fester Kopf |
| `ptw_tabellen.json` | vorgerechnete Messreihen |
| `tools/ptw_make_tables.py` | Erzeuger der Messreihen mit `--check` |
| `tests/` | Tests |
| `.github/workflows/tests.yml`, `.streamlit/config.toml`, `requirements.txt`, `requirements-dev.txt` | CI, Einstellungen, Abhängigkeiten |

## Lokal ausführen

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install -r requirements-dev.txt`, dann `pytest tests/ -v`. Für die Streamlit-Cloud ist Python 3.14 vorgesehen; die CI rechnet mit 3.12. <!-- lint-ok: dezimalpunkt -->

Gebaut mit Streamlit, Plotly, NumPy, SciPy (HiGHS) und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
