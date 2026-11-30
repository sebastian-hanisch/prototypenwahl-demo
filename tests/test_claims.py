"""Jede Zahl der README und jede Bedingung hinter einem Urteilssatz wird hier aus ptw_tabellen.json nachgerechnet.

Die Zeichenkette wird aus der Tabelle gebildet und muss so in der README stehen (ohne Fettdruck, Minuszeichen vereinheitlicht). Die Tabelle
selbst prüft die letzte Funktion stichprobenweise durch Neurechnen (Fehlerwerte mit Toleranz, damit andere Plattformen und Löserstände nicht
an gleich teuren Lösungen scheitern)."""

from pathlib import Path

import numpy as np
import pytest

import ptw_constants as C
import ptw_evaluation as ev
import ptw_statistik as S
import ptw_texte as T

WURZEL = Path(__file__).resolve().parent.parent
ROH = (WURZEL / "README.md").read_text(encoding="utf-8")
README = ROH.replace("**", "").replace("−", "-")
TAB = ev.tabellen()
Z = ev.zahl


def steht(text):
    assert text.replace("**", "").replace("−", "-") in README, text


def paar_text(p):
    return f"{ev.vz(p.mittel)} ({ev.intervall(p)})"


def kurz(p):
    return f"{ev.vz(p.mittel)}; {ev.intervall(p)}"


def mittel(block):
    return float(np.mean(block))


# --- Kernbotschaft und gemeinsame Texte -------------------------------------------------------------------------------------------
def test_kernbotschaft_und_mitnehmen_stehen_wortgleich_in_der_readme():
    assert ev.kernbotschaft(ev.kernzahlen()) in ROH
    assert ev.MITNEHMEN in ROH


def test_annahmen_wortgleich_in_app_und_readme():
    assert T.ANNAHMEN_MARKDOWN.strip() in ROH


def test_bedingungen_der_kernbotschaft():
    k = ev.kernzahlen()
    assert k["instanzen"] == 200 and k["welten"] == 8 and k["kv_welten"] == 5
    assert Z(k["hart"], 1) == "36,3" and Z(k["weich"], 1) == "19,0"
    assert ev.reihe_e1("standard", 0.18, False)["diff"].lo > 10                    # der robusteste Satz: weit über 10 Punkte Abstand
    assert (Z(k["rueckstand"].mittel), Z(k["rueckstand_zweit"].mittel)) == ("0,56", "0,50")
    assert k["rueckstand"].lo > 0 and k["rueckstand_zweit"].lo > 0                 # „auf beiden Messsätzen vor“
    assert ev.radius_text(k["ue_radius"]) == "0,17" and Z(k["med_punkte"], 1) == "6,0" and Z(k["ue_punkte"], 1) == "7,1"
    # feste Einstellung: auf beiden Sätzen in keiner Welt vorn, in vier dahinter; auf nur einem Satz allein der Ring vorn
    assert k["fest"]["vorn"] == [] and k["fest"]["hinten"] == ["standard", "k11", "ohne_rauschen", "p450"]
    assert k["fest"]["ein_vorn"] == [("ring", "zweit")] and k["fest"]["ein_hinten"] == [] and k["fest"]["widerspruch"] == []
    assert k["fest"]["offen"] == ["k66", "k28", "rauschen20"]
    # Selbstwahl: auf beiden Sätzen nur der Ring vor dem gewählten k-Medoids-Gegner, 2 gegen 8 nur auf einem
    assert k["kv"]["vorn"] == ["ring"] and k["kv"]["ein_vorn"] == [("k28", "zweit")] and k["kv"]["hinten"] == []
    assert k["kv_knn"]["vorn"] == [] and k["kv_knn"]["hinten"] == [] and k["kv_knn"]["ein_vorn"] == [("k28", "zweit")]
    assert all(p.hi < 0 for p in k["ring"]) and [Z(-p.mittel) for p in k["ring"]] == ["0,64", "0,83"]
    for paar in k["ring_knn"] + k["ring_fest"]:                                    # gegen k-NN und gegen feste Zahlen: nichts nachweisbar
        assert not paar.ohne_null
    erst, zweit = k["ring_gegner"]                                                 # die Selbstwahl schadet dem Gegner: nur erster Satz nachweisbar
    assert erst.lo > 0 and not zweit.ohne_null and Z(erst.mittel) == "0,76"
    text = ev.kernbotschaft(k)
    assert "um **0,56** bzw. 0,50 Punkte" in text and "(0,64 bzw. 0,83 Punkte)" in text and "um 0,76 Punkte auf dem ersten Satz" in text
    assert "nicht für Mehrfachvergleiche korrigiert" in text


def test_einleitung_der_app_stimmt():
    """„Auf der Standardwelt macht der Gegner im Mittel etwas weniger Fehler“: auf beiden Messsätzen, unter einem Punkt."""
    for block in (TAB["standard"]["b2"], TAB["frisch"]):
        p = S.paare(block["ue"]["fehler"], block["w_kmed"]["fehler"])
        assert 0 < p.mittel < 1 and p.lo > 0


# --- Deckpflicht ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("r", C.E1_RADIEN)
def test_tabelle_deckpflicht(r):
    s = ev.reihe_e1("standard", r, False)
    steht(f"| {Z(r)} | {Z(s['hart'])} ({Z(s['hart_n'], 1)}) | {Z(s['hart_zufall'])} | {Z(s['weich'])} ({Z(s['weich_n'], 1)}) | "
          f"{Z(s['weich_zufall'])} | {ev.vz(s['diff'].mittel)} | {s['hart_schlechter_als_zufall']} von {s['n']} |")
    assert s["diff"].lo > 0 and s["n"] == 200 and s["hart"] > s["hart_zufall"]      # bei 10 % falschen Labels schlechter als Zufall


def test_ohne_vertauschte_labels_ist_die_deckpflicht_bei_018_besser_als_zufall_bei_008_nicht():
    a, b = ev.reihe_e1("ohne_rauschen", 0.18, False), ev.reihe_e1("ohne_rauschen", 0.08, False)
    steht(f"({Z(a['hart'])} gegen {Z(a['hart_zufall'])} %), nicht aber bei 0,08 ({Z(b['hart'])} gegen {Z(b['hart_zufall'])} %)")
    assert a["hart"] < a["hart_zufall"] and b["hart"] > b["hart_zufall"]


def test_woher_der_schaden_kommt():
    rest = ev.e1_bilanz_ohne_falsche_labels()
    assert (len(rest["auslassen"]), len(rest["offen"]), len(rest["pflicht"])) == (8, 2, 2)
    assert rest["pflicht"] == [("ohne_rauschen", False, 0.25), ("ohne_rauschen", True, 0.25)]
    steht(f"zwischen {ev.vz(rest['kleinste'])} und {ev.vz(rest['groesste'])} Punkten")
    a = ev.reihe_e1("ohne_rauschen", 0.18, False)["diff"]
    b = ev.reihe_e1("standard", 0.18, True)["diff"]
    steht(f"Bei Radius 0,18: ohne vertauschte Labels {ev.vz(a.mittel)}, nach Bereinigung {ev.vz(b.mittel)}.")


# --- Gegner auf der Standardwelt ------------------------------------------------------------------------------------------------
B2_README = {
    "ue": "Überdeckung (Radius 0,17, λ 1,0)", "w_ue": "Bereinigung + Überdeckung (Radius 0,18, λ 0,5)",
    "ue_gierig_gleich": "Überdeckung gierig (gleiche Einstellung)", "ue_n_gleich": "Überdeckung, Grundkosten 1/n (gleiche Einstellung)",
    "kmed": "k-Medoids (k = 3)", "w_kmed": "Bereinigung + k-Medoids (k = 3)", "kmeans": "k-Means (k = 3)",
    "w_kmeans": "Bereinigung + k-Means (k = 3)", "knn": "15-NN", "w_knn": "Bereinigung + 9-NN", "w_1nn": "Bereinigung + 1-NN",
}


@pytest.mark.parametrize("name", list(B2_README))
def test_tabelle_gegner(name):
    z = ev.b2_zeile(name)
    punkte = "150" if name == "knn" else Z(z["punkte"], 1)
    if name == "ue":
        steht(f"| {B2_README[name]} | {Z(z['mittel'])} | {punkte} | | |")
        return
    p = z["paar"]
    steht(f"| {B2_README[name]} | {Z(z['mittel'])} | {punkte} | {paar_text(p)} | {p.besser} / {p.schlechter} |")
    assert z["mittel"] > 0


def test_einstellungen_der_standardwelt_wie_in_der_readme():
    wahl = TAB["abstimmung"]["standard"]["wahl"]
    assert wahl["ue"]["p"] == [0.17, 1.0] and wahl["w_ue"]["p"] == [0.18, 0.5] and wahl["ue_gierig"]["p"] == wahl["ue"]["p"]
    assert wahl["ue_n"]["p"] == [0.18, 1.0] and (wahl["kmed"]["p"], wahl["w_kmed"]["p"], wahl["kmeans"]["p"], wahl["w_kmeans"]["p"]) == (3, 3, 3, 3)
    assert (wahl["knn"]["p"], wahl["w_knn"]["p"]) == (15, 9)


def test_zweiter_satz_standardwelt():
    f = TAB["frisch"]
    pk, pn = S.paare(f["ue"]["fehler"], f["w_kmed"]["fehler"]), S.paare(f["ue"]["fehler"], f["knn"]["fehler"])
    steht(f"Überdeckung {Z(mittel(f['ue']['fehler']))} %, Bereinigung + k-Medoids {Z(mittel(f['w_kmed']['fehler']))} %, 15-NN {Z(mittel(f['knn']['fehler']))} %")
    steht(f"minus k-Medoids {paar_text(pk)}, {pk.besser}-mal besser, {pk.schlechter}-mal schlechter; minus 15-NN {paar_text(pn)}")
    assert pk.lo > 0 and pn.lo > 0 and len(f["ue"]["fehler"]) == 200
    b2 = TAB["standard"]["b2"]
    assert S.paare(b2["ue"]["fehler"], b2["knn"]["fehler"]).lo > 0                # auf beiden 200er-Sätzen auch hinter 15-NN


def test_kmedoids_roh_das_mittel_truegt():
    p = ev.b2_zeile("kmed")["paar"]
    steht(f"{ev.vz(p.mittel)} im Mittel, aber besser nur in {p.besser} Instanzen und schlechter in {p.schlechter}")
    assert p.mittel < 0 and p.besser < p.schlechter


def test_bereinigung_und_gierig():
    lehr = ev.lehrpunkt_bereinigung()
    m, ms, ue = lehr["k-Medoids"][0], lehr["k-Means"][0], lehr["Überdeckung"][0]
    assert all(lehr[n][1] for n in lehr)                                           # gleiche Einstellung vor und nach der Bereinigung
    steht(f"k-Medoids {Z(m.mittel)} Punkte ({ev.intervall(m)}), k-Means {Z(ms.mittel)} ({ev.intervall(ms)}), der Überdeckung nichts Nachweisbares ({kurz(ue)})")
    assert m.lo > 0 and ms.lo > 0 and not ue.ohne_null
    b2 = TAB["standard"]["b2"]
    g = S.paare(b2["ue_gierig_gleich"]["fehler"], b2["ue"]["fehler"])
    steht(f"Gierig macht {Z(g.mittel)} Punkte mehr Fehler ({Z(g.lo)} bis {Z(g.hi)}) und braucht "
          f"{Z(mittel(b2['ue_gierig_gleich']['punkte']), 1)} statt {Z(mittel(b2['ue']['punkte']), 1)} Prototypen")
    gr = S.paare(b2["w_ue_gierig_gleich"]["fehler"], b2["w_ue_gleich"]["fehler"])
    steht(f"nach Bereinigung ist der Abstand nicht nachweisbar ({kurz(gr)})")
    assert g.lo > 0 and not gr.ohne_null


def test_pam_probe():
    pam = TAB["pam"]
    p = S.paare(pam["fehler_pam"], pam["fehler_exakt"])
    steht(f"in {pam['gleich']} von {pam['klassen']} Klassen, sonst höchstens {Z(100 * (pam['max_verhaeltnis'] - 1), 1)} % größer; "
          f"Testfehler {Z(mittel(pam['fehler_pam']))} gegen {Z(mittel(pam['fehler_exakt']))} % (Differenz {kurz(p)})")
    assert pam["klassen"] == 120 and pam["k"] == 3 and not p.ohne_null and len(pam["fehler_pam"]) == 60


def test_kurve():
    k = ev.kurve_b3()
    ue = {r: (p, f) for r, p, f in k["ue"]}
    text = ", ".join(f"{Z(ue[r][0], 1)} Prototypen {Z(ue[r][1])} %" if r == 0.25 else f"{Z(ue[r][0], 1)}: {Z(ue[r][1])}"
                     for r in (0.25, 0.21, 0.18, 0.15, 0.12, 0.08))
    steht(text)
    med = {n: (p, f) for n, p, f in k["w_kmed"]}
    steht("k-Medoids: " + ", ".join(f"{int(med[n][0])} Prototypen {Z(med[n][1])} %" if n == 2 else f"{int(med[n][0])}: {Z(med[n][1])}"
                                    for n in (2, 3, 4, 5, 6, 9, 10)))
    bester = min(ue, key=lambda r: ue[r][1])
    steht(f"Der kleinste Wert dieses Satzes liegt bei Radius {ev.radius_text(bester)} ({Z(ue[bester][1])} %), nicht bei dem auf den Abstimm-Instanzen gewählten 0,17")
    assert len(ue) == 21 and bester != ev.abgestimmt("ue")[0]
    assert med[3][1] < min(ue[0.18][1], ue[0.185][1])                              # rund 6 Prototypen: k-Medoids tiefer
    assert ue[0.12][1] < med[6][1] and ue[0.08][1] < min(med[9][1], med[10][1])    # 12 und 18: Überdeckung tiefer


# --- Je Welt fest, übertragen, Selbstwahl ---------------------------------------------------------------------------------------
NAMEN = {"standard": "Standard", "k11": "1 + 1", "k66": "6 + 6", "k28": "2 gegen 8", "ring": "Ring", "ohne_rauschen": "ohne vertauschte Labels",
         "rauschen20": "20 % vertauschte Labels", "p450": "450 Trainingspunkte"}


@pytest.mark.parametrize("welt", list(C.WELTEN))
def test_tabelle_je_welt_fest(welt):
    wahl = TAB["abstimmung"][welt]["wahl"]
    (r, lam), paar = wahl["ue"]["p"], wahl["paar"]["p"]
    a, b = ev.reihe_e4(welt, "fest"), ev.reihe_e4(welt, "fest", "zweit")
    steht(f"| {NAMEN[welt]} | {ev.radius_text(r)}, {Z(lam, 1)} | ({paar[0]}, {paar[1]}) | {paar_text(a.gegner.paar)} | {paar_text(b.gegner.paar)} |")
    assert a.n == b.n == 100


def test_bilanz_je_welt_fest():
    erst, zweit = ev.paar_bilanz_fest("erst"), ev.paar_bilanz_fest("zweit")
    assert erst["vorn"] == [] and zweit["vorn"] == ["ring"]
    assert [w for w in erst["hinten"] if w in zweit["hinten"]] == ["standard", "k11", "ohne_rauschen", "p450"]
    k1, k2 = ev.knn_bilanz_fest("erst"), ev.knn_bilanz_fest("zweit")
    assert k1["vorn"] == [] and k2["vorn"] == []
    assert (len(k1["hinten"]), len(k1["offen"]), len(k2["hinten"]), len(k2["offen"])) == (4, 4, 6, 2)
    steht("erster Satz: 4 Welten hinten, 4 offen; zweiter: 6 hinten, 2 offen")
    beide = ev.bilanz_beide("fest", "knn")
    assert beide["vorn"] == beide["ein_vorn"] == [] and beide["hinten"] == ["standard", "ohne_rauschen", "p450"] and beide["offen"] == ["k28"]
    assert beide["ein_hinten"] == [("k11", "zweit"), ("k66", "zweit"), ("ring", "erst"), ("rauschen20", "zweit")]
    steht("auf nur einem in vier (1 + 1 und 6 + 6 im zweiten, Ring im ersten, 20 % im zweiten)")
    steht(f"Auf nur einem Satz liegt sie in der Ring-Welt vorn (zweiter Satz, {Z(-ev.reihe_e4('ring', 'fest', 'zweit').gegner.paar.mittel)} Punkte)")
    assert ev.reihe_e4("k11", "fest").gegner.paar.lo == pytest.approx(0.003, abs=5e-4)


def test_gemeinsames_k_liegt_nur_je_einmal_hinten():
    vorn = {}
    for welt in C.WELTEN:
        for satz in ("erst", "zweit"):
            z = next(z for z in ev.reihe_e4(welt, "fest", satz).zeilen if z.schluessel == "w_kmed")
            if ev.lage(z.paar) == "vorn":
                vorn[(welt, satz)] = -z.paar.mittel
    assert set(vorn) == {("k28", "erst"), ("ring", "zweit")}
    steht(f"in 2 gegen 8 (k = {TAB['abstimmung']['k28']['wahl']['w_kmed']['p']}) im ersten um {Z(vorn[('k28', 'erst')])} Punkte, "
          f"im Ring (k = {TAB['abstimmung']['ring']['wahl']['w_kmed']['p']}) im zweiten um {Z(vorn[('ring', 'zweit')])}")
    for welt in C.WELTEN:                                                          # auf den Abstimm-Instanzen nie besser als das Paar
        wahl = TAB["abstimmung"][welt]["wahl"]
        assert wahl["paar"]["fehler"] <= wahl["w_kmed"]["fehler"] + 1e-9


def test_uebertragen():
    teile = []
    for welt, name in (("standard", "Standard"), ("k11", "1 + 1"), ("k66", "6 + 6"), ("k28", "2 gegen 8"), ("ring", "Ring"),
                       ("ohne_rauschen", "ohne vertauschte Labels"), ("rauschen20", "20 %"), ("p450", "450 Punkte")):
        a, b = ev.reihe_e4(welt, "uebertragen"), ev.reihe_e4(welt, "uebertragen", "zweit")
        assert a.gegner.einstellung == "k = 3"
        teile.append(f"{name} {ev.vz(a.gegner.paar.mittel)} / {ev.vz(b.gegner.paar.mittel)}")
        beide_vorn = ev.lage(a.gegner.paar) == ev.lage(b.gegner.paar) == "vorn"
        assert beide_vorn == (welt in ("k11", "k66", "k28", "ring")), welt
    steht(", ".join(teile))


@pytest.mark.parametrize("welt", C.KV_WELTEN)
def test_tabelle_selbstwahl(welt):
    a, b = ev.reihe_e4(welt, "kv"), ev.reihe_e4(welt, "kv", "zweit")
    fassung = "gemeinsames k" if TAB["kv"][welt]["gewaehlt"] == "gemeinsam" else "(k_A, k_B)"
    knn = [next(z for z in r.zeilen if z.schluessel == "knn").paar for r in (a, b)]
    steht(f"| {NAMEN[welt]} | {fassung} | {paar_text(a.gegner.paar)} | {paar_text(b.gegner.paar)} | {paar_text(knn[0])} | {paar_text(knn[1])} |")


def test_aussagen_zur_selbstwahl():
    erst, zweit = ev.selbstwahl_bilanz("erst"), ev.selbstwahl_bilanz("zweit")
    assert erst["schlechter_kmed"] == erst["schlechter_knn"] == zweit["schlechter_kmed"] == zweit["schlechter_knn"] == []
    assert erst["besser_kmed"] == ["ring"] and erst["besser_knn"] == []
    assert zweit["besser_kmed"] == ["k28", "ring"] and zweit["besser_knn"] == ["k28"]
    for welt in ("standard", "k11", "k66"):
        for satz in ("erst", "zweit"):
            r = ev.reihe_e4(welt, "kv", satz)
            assert ev.lage(r.gegner.paar) == "offen" and ev.lage(next(z for z in r.zeilen if z.schluessel == "knn").paar) == "offen"


def test_gegenprobe_gegen_fest_gewaehlte_zahlen():
    b = ev.bilanz_beide("kv", "fest_paar")
    assert b["hinten"] == ["standard", "k11"] and b["ein_hinten"] == [("k66", "zweit")] and b["ein_vorn"] == [("k28", "zweit")]
    assert b["offen"] == ["ring"] and b["vorn"] == []
    for welt, anfang in (("standard", "In Standard"), ("k11", "1 + 1")):
        a, z = ev.paare_e4(welt, "kv", "fest_paar")
        steht(f"{anfang} ({ev.vz(a.mittel)} und {ev.vz(z.mittel)})")
    steht(f"in 6 + 6 nur auf dem zweiten ({ev.vz(ev.paare_e4('k66', 'kv', 'fest_paar')[1].mittel)})")
    k28 = ev.paare_e4("k28", "kv", "fest_paar")[1]
    steht(f"nur auf dem zweiten vorn ({ev.vz(k28.mittel)}; das Intervall endet knapp unter 0)")
    assert -0.01 < k28.hi < 0
    a, z = ev.paare_e4("ring", "kv", "fest_paar")
    steht(f"({ev.vz(a.mittel)}; {ev.intervall(a)} und {ev.vz(z.mittel)}; {ev.intervall(z)})")
    assert TAB["abstimmung"]["ring"]["wahl"]["paar"]["p"] == [5, 9]
    assert "auf keinem Satz nachweisbar" in ev.gegenprobe_text("ring") and "nur auf dem ersten Satz nachweisbar" in ev.gegenprobe_text("ring")


def test_die_selbstwahl_kann_dem_gegner_schaden():
    for welt in ("standard", "k11"):
        a, z = ev.selbstwahl_kosten(welt, "gegner")
        assert a.lo > 0 and z.lo > 0
        steht(f"({ev.vz(a.mittel)} und {ev.vz(z.mittel)})")
    a, z = ev.selbstwahl_kosten("ring", "gegner")
    steht(f"nur auf dem ersten ({ev.vz(a.mittel)}; {ev.intervall(a)}; zweiter {ev.vz(z.mittel)}; {ev.intervall(z)})")
    assert a.lo > 0 and not z.ohne_null
    for welt in ("k66", "k28"):
        assert not any(p.ohne_null for p in ev.selbstwahl_kosten(welt, "gegner"))


def test_selbstwahl_aendert_die_ueberdeckung_selbst_nirgends_nachweisbar():
    for welt in C.KV_WELTEN:
        assert not any(p.ohne_null for p in ev.selbstwahl_kosten(welt, "ue")), welt
    a, z = ev.selbstwahl_kosten("standard", "ue")
    kv, fest = TAB["kv"]["standard"]["mess"]["ue"]["fehler"], TAB["welten"]["standard"]["abgestimmt"]["ue"]["fehler"]
    steht(f"{Z(mittel(kv))} gegen {Z(mittel(fest))} % mit der festen Einstellung (dieselben 100 Instanzen, {kurz(a)}); zweiter Satz {kurz(z)}")
    assert TAB["kv"]["standard"]["lam"] == TAB["abstimmung"]["standard"]["wahl"]["ue"]["p"][1]


def test_randwahlen_der_selbstwahl_in_eins_plus_eins():
    zahlen = []
    for block_ in (TAB["kv"]["k11"]["mess"], TAB["zweit"]["kv"]["k11"]):
        zahlen.append((sum(w[0] == C.RADIEN[-1] for w in block_["ue"]["wahl"]), sum(w[0] == C.KNN[-1] for w in block_["knn"]["wahl"])))
    (ue1, knn1), (ue2, knn2) = zahlen
    assert f"Radius 0,30 in {ue1} und {ue2} von 100 Instanzen je Messsatz; k-NN: k = {C.KNN[-1]} in {knn1} und {knn2}" in T.ANNAHMEN_MARKDOWN


def test_gleich_gute_loesungen():
    z = ev.b6_zusammenfassung()
    steht(f"in {z['verschieden5']} von {z['n']} Instanzen verschiedene Auswahlen")
    steht(f"kleinster {Z(z['min'])}, Mittel {Z(z['mittel'])}, größter {Z(z['max'])} %; Spanne je Instanz im Median {Z(z['spanne_median'])}, höchstens {Z(z['spanne_max'])} Punkte")
    steht(f"dieselbe Auswahl in {z['alle_gleich20']} Instanzen, denselben Fehler in {sum(TAB['b6']['fehler_gleich20'])}")
    steht(f"Die „zentralste“ liegt bei {Z(z['zentral'])} %")
    steht(f"in {z['n'] - sum(TAB['b6']['fehler_gleich20'])} von {z['n']} Instanzen unter 20 gezogenen")
    assert z["n"] - sum(TAB["b6"]["fehler_gleich20"]) > z["n"] / 2          # „meist“


def test_korrekturen_nennen_die_neuen_werte():
    k = ev.kernzahlen()
    steht(f"Deckpflicht gegen Auslassen: {Z(k['hart'], 1)} gegen {Z(k['weich'], 1)} % statt 35,9 gegen 17,9 %")
    steht(f"Bereinigung + k-Medoids {Z(k['rueckstand'].mittel)} statt 0,54 Punkte")
    ring = [ev.reihe_e4("ring", "fest", s).gegner.paar for s in ("erst", "zweit")]
    steht(f"jetzt auf dem ersten offen ({ev.vz(ring[0].mittel)}) und auf dem zweiten nachweisbar vorn ({ev.vz(ring[1].mittel)})")
    steht("Jetzt liegt sie nur auf dem zweiten Satz nachweisbar vorn, auf dem ersten ist nichts nachweisbar")
    assert ev.lage(ring[0]) == "offen" and ev.lage(ring[1]) == "vorn"
    st = [ev.reihe_e4("standard", "kv", s).gegner.paar for s in ("erst", "zweit")]
    steht(f"jetzt nicht nachweisbar anders ({ev.vz(st[0].mittel)} und {ev.vz(st[1].mittel)})")


def test_beispielspur_auf_der_geraden():
    spuren = {name: spur for name, _, spur in ev.beispielspur()}
    assert spuren["Überdeckung (exakt)"] == "r = 2, Strafe 1: A: {2}; B: {9}; die 8 bleibt offen"
    assert spuren["Überdeckung mit Deckpflicht"] == "A: {2, 8}; B: {9}"
    assert spuren["Überdeckung gierig"] == "A: {2}; B: {9}"
    assert spuren["Wilson-Bereinigung"] == "streicht {8}"
    assert spuren["k-Medoids (PAM)"] == "nach Bereinigung, k = 1: A: {2}; B: {9}; roh, Klasse A mit k = 2: {2, 8}"
    assert spuren["k-Means"] == "roh, k = 1: A: 3,50; B: 8,67"          # (1+2+3+8)/4 und (7+9+10)/3
    assert spuren["k-NN"] == "neuer Punkt bei 6,2, k = 3: Nachbarn {7, 8, 9}, Klasse B"


# --- Die Tabelle selbst ----------------------------------------------------------------------------------------------------------
def test_raster_nach_der_regel_und_wahlen_innen():
    """Die gespeicherten Abstimm-Läufe nutzen das Raster aus ptw_constants, und keine Wahl liegt an einem unbegründeten Rand."""
    import ptw_make_tables as M

    assert M.rand_befunde(TAB["abstimmung"]) == []
    for welt, a in TAB["abstimmung"].items():
        assert [e[0] for e in a["wahl"]["ue"]["raster"]] == M.UE_RASTER and len(M.UE_RASTER) == 21 * 3, welt
        assert [e[0] for e in a["wahl"]["knn"]["raster"]] == list(C.KNN), welt
    assert [TAB["abstimmung"][w]["wahl"]["knn"]["p"] for w in ("k11", "p450")] == [45, 45]
    radien = {w: a["wahl"]["ue"]["p"] for w, a in TAB["abstimmung"].items()}
    assert radien == {"standard": [0.17, 1.0], "k11": [0.21, 1.0], "k66": [0.14, 1.0], "k28": [0.21, 1.0], "ring": [0.23, 1.0],
                      "ohne_rauschen": [0.21, 0.5], "rauschen20": [0.155, 1.0], "p450": [0.21, 1.0]}
    assert any("λ" in zeile for zeile in M.lambda_rand(TAB["abstimmung"]))          # λ am Rand kommt vor und steht als Grenze im Text
    a = TAB["abstimmung"]["standard"]["wahl"]["ue"]["raster"]
    mittel_je = {tuple(e[0]): e[1] for e in a}
    steht(f"auf den Abstimm-Instanzen {Z(mittel_je[(0.17, 1.0)], 3)} gegen {Z(mittel_je[(0.18, 1.0)], 3)} %, praktisch gleich")


def test_tabelle_check_stichprobe():
    """--check: eine feste Teilmenge neu rechnen (Fehlerwerte als Band) und die Wahl der Einstellungen aus den Mitteln prüfen."""
    import ptw_make_tables as M

    assert M.check() == []


def test_instanzsaetze_sind_getrennt():
    assert C.ABSTIMM_STANDARD[1] <= C.MESS[0] and C.MESS[1] <= C.FRISCH[0]
    assert C.ABSTIMM_WELT[1] <= C.MESS_WELT[0] and C.MESS_WELT[1] <= C.ZWEIT_WELT[0]
    assert C.PRESET_SUCHE[1] <= C.ABSTIMM_STANDARD[0] and C.SEED_MAX < C.MESS[0]
