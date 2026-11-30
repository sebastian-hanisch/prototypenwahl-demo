"""Längere Texte, die App und README gemeinsam haben (tests/test_claims.py vergleicht sie)."""

SO_FUNKTIONIERT = """
1. **Je Klasse ein eigenes Überdeckungsproblem.** Kandidat ist jeder Trainingspunkt der Klasse. Wird er **Prototyp**, deckt er die Punkte seiner Klasse im **Radius r**.
2. **Kosten.** Jeder Prototyp kostet 1 (Grundkosten) plus **λ je Punkt der anderen Klasse** in seinem Radius. Ein eigener Punkt, den kein Prototyp deckt, darf für Kosten 1 **offen** bleiben.
3. **Exakt lösen.** Der Löser HiGHS findet die billigste Auswahl; bei gleichen Kosten die mit den wenigsten Prototypen, dann die „zentralste“ (kleinste Abstandssumme zu den gedeckten Punkten).
4. **Einordnen.** Ein neuer Punkt bekommt die Klasse des **nächsten Prototyps**. Gemessen wird der **Testfehler** auf 2000 neuen Punkten.
5. **Was der Löser nicht weiß:** Testfehler kommt in den Kosten nicht vor. „Bewiesen optimal“ heißt optimal für die Kosten.

Alle Daten sind **erfunden**: zwei Klassen in der Ebene, je Klasse einige runde Klumpen (in einer Welt ein Ring um einen Klumpen), ein Teil der Labels vertauscht.
"""

ANNAHMEN_MARKDOWN = """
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
"""
