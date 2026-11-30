"""Verdikte an von Hand gesetzten Werten: jeder Zweig, jede Schwelle und jede Zahl im Text."""

import ptw_constants as C
import ptw_evaluation as ev
import ptw_statistik as S


def P(mittel, lo, hi, besser=10, schlechter=20, n=200):
    return S.Paarung(mittel, lo, hi, besser, schlechter, n - besser - schlechter, n)


# --- Hauptbild ------------------------------------------------------------------------------------------------------------------------
def test_verdikt_hauptbild_mit_und_ohne_reihe():
    art, text = ev.verdict_ergebnis(12.345, 7, "Welt X", 17.9)
    assert art == "info" and "12,35 %" in text and "7 Prototypen" in text and "im Mittel 17,90 %" in text and "einen Instanz" in text
    art, text = ev.verdict_ergebnis(12.0, 7, "Welt X", None)
    assert "keine Reihe" in text and "entscheidet nichts" in text


# --- Experiment 1 -----------------------------------------------------------------------------------------------------------------------
def test_verdikt_e1_auslassen_besser():
    art, text = ev.verdict_e1(36.0, 14, 18.0, 7, 9, True, 27.0, P(18.1, 17.0, 19.2))
    assert art == "warning"
    assert "**36,00 %** Fehler mit vollständiger Deckung (14 Prototypen)" in text and "**18,00 %** mit Auslassen (7)" in text
    assert "9 Prototypen der vollständigen Deckung" in text and "um 18,00 Punkte besser" in text
    assert "27,00 % mit gleich vielen Zufallspunkten: Die vollständige Deckung ist hier schlechter als diese." in text
    assert "Über 200 Instanzen" in text and "**18,10 Punkte** zugunsten des Auslassens" in text and "+17,00 bis +19,20" in text


def test_verdikt_e1_kein_effekt_unter_einem_punkt():
    art, text = ev.verdict_e1(10.0, 9, 10.99, 6, 0, False, 12.0, None)
    assert art == "info" and "ändert das Auslassen wenig" in text and "Für diese Einstellung gibt es keine Reihe." in text
    assert "Die Fassung mit Auslassen ist hier besser als diese." in text   # gezeigt wird die weiche Fassung
    assert "0 Prototypen der vollständigen Deckung haben" in text
    assert "1 Prototyp der vollständigen Deckung hat ein" in ev.verdict_e1(10.0, 9, 10.5, 6, 1, False, 12.0, None)[1]
    assert "ändert das Auslassen wenig" not in ev.verdict_e1(10.0, 9, 11.0, 6, 0, False, 12.0, None)[1]      # genau 1 Punkt zählt


def test_verdikt_e1_deckpflicht_vorn_und_gleichstand_mit_zufall():
    art, text = ev.verdict_e1(10.0, 9, 13.0, 6, 0, True, 10.0, P(-0.5, -0.9, -0.1))
    assert art == "info" and "liegt die vollständige Deckung um 3,00 Punkte vorn" in text
    assert "hier gleich viele wie die vollständige Deckung" in text
    assert "**0,50 Punkte** zugunsten der vollständigen Deckung" in text


def test_verdikt_e1_intervall_mit_null_meldet_keinen_nachweis():
    """Beide Richtungen: Enthält das Intervall 0, darf „zugunsten“ nicht ohne den Hinweis stehen; sonst steht der Hinweis nicht da."""
    hinweis = "Das Intervall enthält 0: Kein nachweisbarer Unterschied; das heißt nicht, dass beide gleich gut sind."
    assert hinweis in ev.verdict_e1(14.0, 9, 13.0, 6, 0, True, 12.0, P(0.44, -0.04, 0.92))[1]
    assert hinweis in ev.verdict_e1(14.0, 9, 13.0, 6, 0, True, 12.0, P(-0.10, -0.31, 0.12))[1]
    assert hinweis not in ev.verdict_e1(14.0, 9, 13.0, 6, 0, True, 12.0, P(1.46, 1.0, 1.9))[1]
    assert hinweis not in ev.verdict_e1(14.0, 9, 13.0, 6, 0, True, 12.0, None)[1]


def test_radius_text_zeigt_die_dritte_stelle_nur_wo_noetig():
    assert [ev.radius_text(r) for r in (0.08, 0.095, 0.18, 0.2, 0.3, 0.215)] == ["0,08", "0,095", "0,18", "0,20", "0,30", "0,215"]
    assert len({ev.radius_text(r) for r in C.RADIEN}) == len(C.RADIEN)                 # keine zwei Radien mit derselben Beschriftung


def test_radiusraster_nach_der_regel():
    """Gleiche Schritte von 0,015 ab 0,08 bis zum letzten Gitterwert unter 0,30, dazu alle früheren Radien."""
    schritte = {round(0.08 + 0.015 * i, 3) for i in range(15)}
    assert max(schritte) == 0.29 and set(C.RADIEN) == schritte | set(C.RADIEN_GROB) and list(C.RADIEN) == sorted(C.RADIEN)
    assert set(C.RADIEN_GROB) == {0.08, 0.12, 0.15, 0.18, 0.21, 0.25, 0.30} and C.LAMBDAS == (0.5, 1.0, 2.0)


def test_randregel_erkennt_wahlen_am_rand():
    import ptw_make_tables as M

    innen = {"w": {"wahl": {"ue": {"p": [0.2, 0.5]}, "knn": {"p": 15}, "w_kmed": {"p": 1}, "w_1nn": {"p": 1}, "paar": {"p": [1, 3]}}}}
    assert M.rand_befunde(innen) == []                                                  # λ am Rand und k = 1 sind keine Befunde
    aussen = {"w": {"wahl": {"ue": {"p": [0.3, 1.0]}, "ue_n": {"p": [0.08, 1.0]}, "knn": {"p": C.KNN[-1]}, "kmed": {"p": C.KS[-1]},
                             "paar": {"p": [2, C.KS[-1]]}}}}
    assert len(M.rand_befunde(aussen)) == 5


# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------
def test_verdikt_e3_gegner_vorn_auf_beiden_saetzen():
    art, text = ev.verdict_e3(18.0, 17.0, "Bereinigung + k-Medoids (k = 3)", P(0.54, 0.3, 0.77, 47, 143), P(0.5, 0.3, 0.7))
    assert art == "warning" and "„Bereinigung + k-Medoids (k = 3)“** um 1,00 Punkte vorn" in text
    assert "**+0,54 Punkte**" in text and "47-mal besser, 143-mal schlechter" in text and "Zweiter Messsatz (200 weitere Instanzen): +0,50" in text
    assert "Auf beiden Messsätzen liegt der Gegner im Mittel vorn." in text


def test_verdikt_e3_nur_ein_messsatz_wird_so_genannt():
    for reihe, wer in ((P(0.54, 0.3, 0.77), "der Gegner"), (P(-1.0, -1.5, -0.5), "die Überdeckung")):
        art, text = ev.verdict_e3(18.0, 17.0, "X", reihe)
        assert art == "info" and f"nur diesen einen Messsatz; auf ihm liegt {wer} im Mittel vorn" in text and "beiden Messsätzen" not in text
    art, text = ev.verdict_e3(17.0, 17.0, "X", P(0.01, -0.2, 0.22))
    assert art == "info" and "Gleiche Fehlerzahl auf dieser Instanz." in text and "kein Unterschied nachweisbar" in text and "nicht heißt, dass beide gleich gut sind" in text


def test_verdikt_e3_ueberdeckung_vorn_treffer_auf_einem_satz_und_ohne_reihe():
    art, text = ev.verdict_e3(15.0, 17.0, "X", P(-1.0, -1.5, -0.5), P(-0.8, -1.2, -0.4))
    assert art == "success" and "**die Überdeckung** um 2,00 Punkte vorn" in text and "Auf beiden Messsätzen liegt die Überdeckung im Mittel vorn." in text
    art, text = ev.verdict_e3(15.0, 17.0, "X", P(-1.0, -1.5, -0.5), P(-0.2, -0.6, 0.2))
    assert art == "info" and "**Nur auf einem der beiden Messsätze** (dem ersten) liegt die Überdeckung nachweisbar vorn" in text
    art, text = ev.verdict_e3(15.0, 17.0, "X", None)
    assert art == "info" and "keine Reihe" in text and "entscheidet nichts" in text


def test_zweiter_satz_standardwelt_nur_fuer_gemessene_zeilen():
    assert ev.zweiter_satz_standard("w_kmed").n == 200 and ev.zweiter_satz_standard("knn").n == 200
    assert ev.zweiter_satz_standard("w_kmeans") is None and ev.zweiter_satz_standard("ue_gierig_gleich") is None


# --- Experiment 3 -----------------------------------------------------------------------------------------------------------------------
def test_verdikt_e4_alle_zweige():
    vorn, hinten, offen = P(-0.69, -1.23, -0.16, n=100), P(0.63, 0.32, 0.93, n=100), P(-0.01, -0.46, 0.45, n=100)
    art, text = ev.verdict_e4(vorn, "G", "fest", "ring", vorn)
    assert art == "success" and "**-0,69 Punkte**" in text and "100 Instanzen je Satz" in text and "Auf beiden Messsätzen liegt die Überdeckung im Mittel vorn." in text
    art, text = ev.verdict_e4(hinten, "G", "fest", "standard", hinten)
    assert art == "warning" and "Auf beiden Messsätzen liegt der Gegner im Mittel vorn." in text
    art, text = ev.verdict_e4(offen, "G", "kv", "k66", offen)
    assert art == "info" and "Auf keinem der beiden Messsätze ist ein Unterschied nachweisbar; das heißt nicht, dass beide gleich gut sind." in text
    art, text = ev.verdict_e4(offen, "G", "fest", "ring", vorn)
    assert art == "info" and "**Nur auf einem der beiden Messsätze** (dem zweiten) liegt die Überdeckung nachweisbar vorn" in text
    assert "Die Überdeckung liegt im Mittel vorn" not in text and "Auf beiden" not in text
    art, text = ev.verdict_e4(hinten, "G", "fest", "ring", offen)
    assert art == "info" and "(dem ersten) liegt der Gegner nachweisbar vorn" in text
    art, text = ev.verdict_e4(hinten, "G", "fest", "ring", vorn)
    assert art == "info" and "widersprechen sich" in text
    for z in (vorn, hinten, offen):                                                    # ohne zweiten Satz nie „auf beiden“ und keine Erfolgsmeldung
        art, text = ev.verdict_e4(z, "G", "fest", "ring")
        assert art == "info" and "Nur ein Messsatz" in text and "beiden" not in text
    assert "nicht für Mehrfachvergleiche korrigiert" in ev.verdict_e4(vorn, "G", "fest", "ring", vorn)[1]


def test_lage_ueber_beide_saetze():
    vorn, hinten, offen = P(-1.0, -1.5, -0.5), P(1.0, 0.5, 1.5), P(0.0, -0.5, 0.5)
    assert [ev.lage_beide(a, b) for a, b in ((vorn, vorn), (hinten, hinten), (offen, offen))] == ["vorn", "hinten", "offen"]
    assert [ev.lage_beide(a, b) for a, b in ((vorn, offen), (offen, vorn), (hinten, offen), (offen, hinten))] == ["ein_vorn", "ein_vorn", "ein_hinten", "ein_hinten"]
    assert ev.lage_beide(vorn, hinten) == ev.lage_beide(hinten, vorn) == "widerspruch"


def test_verdikt_e4_uebertragen_zusatz_und_nicht_gemessen():
    _, text = ev.verdict_e4(P(-3.0, -4.0, -2.0), "G", "uebertragen", "k66", P(-3.0, -4.0, -2.0))
    assert "mit einer Zahl, die für eine andere Welt gewählt wurde" in text
    _, text = ev.verdict_e4(P(0.5, 0.2, 0.8), "G", "uebertragen", "standard", P(0.5, 0.2, 0.8))
    assert "für eine andere Welt" not in text and "Standardwelt selbst" in text
    _, text = ev.verdict_e4(P(0.5, 0.2, 0.8), "G", "fest", "k66", P(0.5, 0.2, 0.8))
    assert "für eine andere Welt" not in text
    art, text = ev.verdict_e4(None, "", "kv", "p450")
    assert art == "info" and "nicht gemessen" in text


def test_intervall_an_der_null_gilt_als_nicht_nachweisbar():
    assert not P(0.3, 0.0, 0.6).ohne_null and not P(-0.3, -0.6, 0.0).ohne_null
    assert P(0.3, 0.001, 0.6).ohne_null


# --- Experiment 4 -----------------------------------------------------------------------------------------------------------------------
def _ziehung(fehler, mengen, kosten=37.5, anzahl=6):
    return ev.E5Ziehung(tuple(fehler), tuple(mengen), kosten, anzahl)


def test_verdikt_e5_verschiedene_fehler():
    art, text = ev.verdict_e5(_ziehung([17.0, 19.5], [(1, 2), (1, 3)]))
    assert art == "warning" and "2 Lösungen mit denselben Kosten 37,50 und 6 Prototypen" in text
    assert "**17,00 bis 19,50 %** (2 verschiedene Auswahlen)" in text and "Die Kosten unterscheiden sie nicht" in text


def test_verdikt_e5_folgenlos_bei_gleicher_auswahl_oder_gleichem_fehler():
    art, text = ev.verdict_e5(_ziehung([17.0, 17.0], [(1, 2), (1, 2)], kosten=12.0))
    assert art == "info" and "Kosten 12 und" in text and "geben dieselbe Auswahl: Hier ist die Wahl folgenlos." in text
    art, text = ev.verdict_e5(_ziehung([17.0, 17.0], [(1, 2), (1, 3)]))
    assert art == "info" and "denselben Fehler (17,00 %): Hier ist die Wahl folgenlos." in text


# --- Zahlenformat und Zuordnung der Zeilen --------------------------------------------------------------------------------------------
def test_zahlen_mit_komma():
    assert ev.zahl(3.456) == "3,46" and ev.vz(0.5) == "+0,50" and ev.vz(-0.001) == "0,00" and ev.vz(-0.5) == "-0,50"


def test_zeilenschluessel_des_gegners():
    assert ev.e3_schluessel("k-Medoids", True) == "w_kmed" and ev.e3_schluessel("k-Medoids", False) == "kmed"
    assert ev.e3_schluessel("k-Means", True) == "w_kmeans" and ev.e3_schluessel("k-NN", False) == "knn"
    assert ev.e3_schluessel("k-NN", True) == "w_knn"
    assert ev.e3_schluessel("Überdeckung (Variante)", True, False) == "w_ue_gleich"
    assert ev.e3_schluessel("Überdeckung (Variante)", False, True) == "ue_gierig_gleich"
    assert ev.e3_schluessel("Überdeckung (Variante)", True, True) == "w_ue_gierig_gleich"
    assert ev.e3_schluessel("Überdeckung (Variante)", False, False) is None


def test_reihe_gilt_nur_bei_gemessener_einstellung():
    r, lam = ev.abgestimmt("ue")
    k = ev.abgestimmt("w_kmed")
    knn = ev.abgestimmt("knn")
    assert ev.e3_reihe_gilt("standard", r, lam, "1", "k-Medoids", True, k, knn, False)
    assert not ev.e3_reihe_gilt("ring", r, lam, "1", "k-Medoids", True, k, knn, False)
    assert not ev.e3_reihe_gilt("standard", 0.30, lam, "1", "k-Medoids", True, k, knn, False)
    assert not ev.e3_reihe_gilt("standard", r, lam, "1/n", "k-Medoids", True, k, knn, False)
    assert not ev.e3_reihe_gilt("standard", r, lam, "1", "k-Medoids", True, k + 1, knn, False)
    assert ev.e3_reihe_gilt("standard", r, lam, "1", "k-NN", False, k, knn, False)
    assert not ev.e3_reihe_gilt("standard", r, lam, "1", "k-NN", False, k, 45, False)
    assert not ev.e3_reihe_gilt("standard", r, lam, "1", "Überdeckung (Variante)", False, k, knn, False)
    assert ev.e3_reihe_gilt("standard", r, lam, "1", "Überdeckung (Variante)", True, k, knn, False)
