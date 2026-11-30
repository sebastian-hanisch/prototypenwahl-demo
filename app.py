# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
"""Lernen als Überdecken: Muss jeder Punkt gedeckt sein? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Prototypenwahl als Mengenüberdeckung je Klasse (exakt mit HiGHS), verglichen mit Bereinigung + k-Medoids, k-Means und k-NN auf erfundenen Daten.
Messreihen stehen vorgerechnet in ptw_tabellen.json (tools/ptw_make_tables.py).

Lauffähig mit: streamlit run app.py
"""

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import numpy as np
import streamlit as st

import ptw_constants as C
import ptw_evaluation as ev
import ptw_pdf
import ptw_ueberdeckung as U
from ptw_daten import erzeuge
from ptw_layout import dunkles_design, kopf_css
from ptw_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from ptw_texte import ANNAHMEN_MARKDOWN, SO_FUNKTIONIERT
from ptw_visualization import (
    ausschnitt,
    build_hist_diff,
    build_hist_fehler,
    build_karte,
    gebiete_knn,
    gebiete_prototypen,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Lernen als Überdecken – Sebastian Hanisch", layout="wide")
PLOT = {"displayModeBar": False}


@st.cache_data(show_spinner=False, max_entries=64)
def _daten(welt, seed):
    return erzeuge(welt, seed)


@st.cache_data(show_spinner=False, max_entries=64)
def _analyse(welt, seed, r, lam, grund):
    return ev.analysiere(welt, seed, r, lam, grund, daten=_daten(welt, seed))


@st.cache_data(show_spinner=False, max_entries=64)
def _e1(welt, seed, r, bereinigt):
    return ev.e1_fall(welt, seed, r, bereinigt, daten=_daten(welt, seed))


@st.cache_data(show_spinner=False, max_entries=64)
def _gegner(welt, seed, verfahren, bereinigt, k, knn_k, gierig, r, lam, grund):
    return ev.e3_gegner(_daten(welt, seed), verfahren, bereinigt, k, knn_k, gierig, r, lam, grund)


@st.cache_data(show_spinner=False, max_entries=32)
def _e4_instanz(welt, seed, art):
    return ev.e4_instanz(_daten(welt, seed), art)


@st.cache_data(show_spinner=False, max_entries=32)
def _e5(welt, seed, r, lam, grund, ziehseed, nummern):
    return ev.e5_ziehen(_daten(welt, seed), r, lam, grund, ziehseed, list(nummern))


def _sicher(funktion, *argumente):
    """Alle Rechnungen mit HiGHS: ohne Beweis im Knotenbudget gibt es eine Meldung statt eines Ergebnisses."""
    try:
        return funktion(*argumente)
    except U.NichtBewiesen as fehler:
        st.error(f"Im Knotenbudget des Lösers nicht bewiesen optimal gelöst, deshalb wird keine Auswahl gezeigt ({fehler}).")
        st.stop()


def _tabelle(kopf, zeilen):
    """Markdown-Tabelle (Zellen ohne senkrechten Strich)."""
    text = "| " + " | ".join(kopf) + " |\n|" + "---|" * len(kopf) + "\n"
    text += "".join("| " + " | ".join(str(z) for z in zeile) + " |\n" for zeile in zeilen)
    st.markdown(text)


def _box(art_text):
    art, text = art_text
    getattr(st, art)(text)


def _welt_name(welt):
    return C.WELTEN[welt]["name"]


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ptw_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎯 Lernen als Überdecken: Muss jeder Punkt gedeckt sein?")
st.markdown(
    """
Wer zwei Klassen mit wenigen **Prototypen** beschreiben will (gespeicherten Beispielpunkten, nach denen neue Punkte eingeordnet werden), kann deren Auswahl als **Mengenüberdeckung** formulieren: Jeder Prototyp deckt die Punkte seiner Klasse in einem Radius, gesucht ist die billigste Auswahl.
Auf den **erfundenen Daten** dieser Demo wird diese Auswahl dadurch **nicht verlässlich besser**: Auf der Standardwelt macht ein einfacher Gegner mit derselben Grundidee (auffällige Punkte streichen, dann **k-Medoids**) im Mittel etwas weniger Fehler.
Lehrreich ist sie trotzdem, weil an ihr sichtbar wird, was der Löser **nicht** weiß: Er optimiert die Kosten des Modells, nicht den Testfehler.

Weiter unten: vier Experimente, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert die Prototypenwahl als Überdeckung", expanded=True):
    st.markdown(SO_FUNKTIONIERT)

with st.expander("Die Verfahren: wer macht was?", expanded=True):
    st.caption("Beispielspur auf einer Zahlengeraden: Klasse A bei 1, 2, 3 und (falsch beschriftet) 8, Klasse B bei 7, 9, 10. Alle Ergebnisse rechnet derselbe Kern wie die Experimente.")
    _tabelle(("Verfahren", "Was es tut", "Auf der Zahlengeraden"), ev.beispielspur())

kern = ev.kernzahlen()
st.markdown("### Die Kernbotschaft")
st.markdown("> " + ev.kernbotschaft(kern))
st.markdown("**Zum Mitnehmen:**\n\n" + ev.MITNEHMEN)

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Daten**")
    welt = st.selectbox("Welt (Bauart der erfundenen Daten)", list(C.WELTEN), format_func=_welt_name, key="welt")
    spec = C.WELTEN[welt]
    st.caption(f"{spec['train']} Trainingspunkte, {C.N_TEST} Testpunkte, {int(round(100 * spec['rauschen']))} % der Labels vertauscht.")
    seed = int(st.number_input("Zufalls-Seed der Instanz", *bounds("seed"), key="seed", step=1))
    st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed)
    st.markdown("**Überdeckung (Hauptbild, Experimente 2 und 4)**")
    radius = st.select_slider("Radius r", options=list(C.RADIEN), format_func=ev.radius_text, key="radius",
                              help="Ein Prototyp deckt die Punkte seiner Klasse in diesem Abstand.")
    lam = st.radio("Strafe λ je fremdem Punkt im Radius", list(C.LAMBDAS), format_func=lambda v: ev.zahl(v, 1), horizontal=True, key="lam")
    grund = st.radio("Grundkosten je Prototyp", list(C.GRUND), horizontal=True, key="grund",
                     help="1 ist der Standard. Mit 1/n (n = Zahl der Trainingspunkte) und λ = 1 sind die Kosten je Prototyp wie bei Bien/Tibshirani; anders als dort sind hier nur Punkte der eigenen Klasse Kandidaten, und gelöst wird exakt. Es ist nicht deren Verfahren.")

werte = {"welt": welt, "seed": seed, "radius": radius, "lam": lam, "grund": grund}
analyse = _sicher(_analyse, welt, seed, radius, lam, grund)
if not U.check_feasible(analyse.loesung, analyse.daten.y):
    st.error("Die Lösung verletzt eine Regel des Modells (Prototypen sind Punkte ihrer Klasse, ohne Wiederholung).")
    st.stop()
daten = analyse.daten
bereich = ausschnitt(daten)
proto = analyse.loesung.prototypen
gebiete_haupt = gebiete_prototypen(bereich, daten.x[proto], daten.y[proto])

# --- Hauptbild -------------------------------------------------------------------------------------------------------------------------------
st.markdown("## Die Überdeckung auf dieser Instanz")
st.plotly_chart(build_karte(daten, gebiete_haupt, daten.x[proto], daten.y[proto], radius=radius, offen=analyse.loesung.offene_punkte,
                            height=520), width="stretch", key="haupt_karte", config=PLOT)
st.caption("Rauten: Prototypen, Kreise: ihr Radius, Ringe: eigene Punkte, die kein Prototyp ihrer Klasse deckt. Die Fläche zeigt, welche Klasse der nächste Prototyp gibt (nicht, in welchem Kreis ein Punkt liegt).")
je_a, je_b = analyse.loesung.je_klasse()
m1, m2, m3 = st.columns(3)
m1.metric("Testfehler", f"{ev.zahl(analyse.fehler)} %", help=f"Anteil falsch eingeordneter Testpunkte ({C.N_TEST} Punkte).")
m2.metric("Prototypen", f"{je_a + je_b}", delta=f"Klasse A: {je_a}, Klasse B: {je_b}", delta_color="off")
m3.metric("Kosten laut Modell (minimal)", ev.zahl(analyse.loesung.kosten), help="Optimum der Überdeckung laut HiGHS (Status 0, relative Lücke 0).")
st.markdown(
    f"Kostenzerlegung: Grundkosten **{ev.zahl(analyse.grundkosten)}** + Strafe **{ev.zahl(analyse.strafe)}** ({analyse.fremde} fremde Punkte in den Kreisen) "
    f"+ offene Punkte **{ev.zahl(analyse.offen_kosten)}** ({analyse.offen} Punkte)."
)
if any(analyse.medoid_ersatz):
    namen = ", ".join(C.KLASSEN[i] for i in range(2) if analyse.medoid_ersatz[i])
    st.info(f"Klasse {namen} bekam keinen Prototyp (Auslassen war nicht teurer). Damit sie eingeordnet werden kann, erhält sie ihren Medoid; er zählt nicht in den Kosten.")
reihe = ev.reihe_hauptbild(welt, radius, lam, grund)
_box(ev.verdict_ergebnis(analyse.fehler, je_a + je_b, _welt_name(welt), reihe))

signatur = (welt, seed, radius, lam, grund)
if st.button("📄 PDF-Bericht erstellen", key="pdf_erstellen"):
    st.session_state["pdf"] = (signatur, ptw_pdf.bericht(analyse, welt, seed, radius, lam, grund))
if st.session_state.get("pdf", (None, None))[0] == signatur:
    st.download_button("⬇️ PDF herunterladen", st.session_state["pdf"][1], file_name="prototypenwahl-bericht.pdf", mime="application/pdf", key="pdf_download")

with st.expander("Eingefrorene Kurve: Fehler gegen Zahl der Prototypen (Standardwelt, 200 Instanzen)"):
    kurve = ev.kurve_b3()
    st.markdown(f"Überdeckung über den Radius (λ = {ev.zahl(ev.abgestimmt('ue')[1], 1)}) und Bereinigung + k-Medoids über k; je 200 Instanzen, erfundene Daten. Diese Kurve ist beschreibend: Aus ihr wird keine Einstellung gewählt.")
    links, rechts = st.columns(2)
    with links:
        _tabelle(("Radius", "Prototypen (Mittel)", "Fehler"), [(ev.radius_text(r), ev.zahl(p, 1), f"{ev.zahl(f)} %") for r, p, f in kurve["ue"]])
    with rechts:
        _tabelle(("k je Klasse", "Prototypen (Mittel)", "Fehler"), [(k, ev.zahl(p, 1), f"{ev.zahl(f)} %") for k, p, f in kurve["w_kmed"]])

st.markdown("---")

# --- Experiment 1: Deckpflicht ----------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 1: Muss jeder Punkt gedeckt sein?")
st.markdown("Gleicher Radius, Strafe λ = 1 und gleicher Löser; nur **eine** Regel ändert sich: Entweder muss jeder eigene Punkt in einem Kreis liegen, oder ein Punkt darf für Kosten 1 offen bleiben. Dieses Experiment nutzt den Zufalls-Seed der Seitenleiste.")
c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 1])
e1_welt = c1.radio("Daten", list(C.E1_WELTEN), format_func=_welt_name, key="e1_welt")
e1_pflicht = c2.toggle("Jeder Punkt muss gedeckt sein", key="e1_pflicht", help="Bestimmt, welche Fassung die Bilder zeigen. Aus: Auslassen für Kosten 1 erlaubt.")
e1_radius = c3.select_slider("Radius in Experiment 1", options=list(C.E1_RADIEN), format_func=lambda v: ev.zahl(v), key="e1_radius")
e1_rein = c4.checkbox("vorher bereinigen (Wilson)", key="e1_rein", help="Vorher jeden Punkt streichen, dessen Label die Mehrheit seiner 3 nächsten Nachbarn nicht hat.")
fall = _sicher(_e1, e1_welt, seed, e1_radius, e1_rein)
loesung = fall.hart if e1_pflicht else fall.weich
zufall = fall.zufall_hart if e1_pflicht else fall.zufall_weich
bereich1 = ausschnitt(fall.daten)
idx1 = loesung.prototypen
voll_offen = np.flatnonzero(~fall.entfernt)[loesung.offene_punkte]
links, rechts = st.columns(2)
with links:
    st.markdown("**" + ("Jeder Punkt gedeckt" if e1_pflicht else "Auslassen für Kosten 1") + f"** ({len(idx1)} Prototypen)")
    st.plotly_chart(build_karte(fall.daten, gebiete_prototypen(bereich1, fall.x[idx1], fall.y[idx1]), fall.x[idx1], fall.y[idx1], radius=e1_radius,
                                offen=voll_offen, entfernt=fall.entfernt), width="stretch", key="e1_karte", config=PLOT)
with rechts:
    st.markdown(f"**Gleich viele Zufallsprototypen** ({len(zufall)})")
    st.plotly_chart(build_karte(fall.daten, gebiete_prototypen(bereich1, fall.x[zufall], fall.y[zufall]), fall.x[zufall], fall.y[zufall],
                                entfernt=fall.entfernt), width="stretch", key="e1_zufall", config=PLOT)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Jeder Punkt gedeckt", f"{ev.zahl(fall.f_hart)} %", delta=f"{len(fall.hart.prototypen)} Prototypen", delta_color="off")
m2.metric("gleich viele zufällige", f"{ev.zahl(fall.f_zufall_hart)} %")
m3.metric("Auslassen für Kosten 1", f"{ev.zahl(fall.f_weich)} %", delta=f"{len(fall.weich.prototypen)} Prototypen", delta_color="off")
m4.metric("gleich viele zufällige", f"{ev.zahl(fall.f_zufall_weich)} %")
serie1 = ev.reihe_e1(e1_welt, e1_radius, e1_rein)
_box(ev.verdict_e1(fall.f_hart, len(fall.hart.prototypen), fall.f_weich, len(fall.weich.prototypen), fall.mehrheit_anders, e1_pflicht,
                   fall.f_zufall_hart if e1_pflicht else fall.f_zufall_weich, serie1["diff"]))
if e1_rein:
    st.caption("Mit Bereinigung ist die Zahl der Prototypen mit abweichendem Label (in den Rohdaten gezählt) bauartbedingt 0: Genau diese Punkte sind gestrichen.")

with st.expander("Eingefrorene Reihen zu Experiment 1 (je 200 Instanzen, λ = 1, erfundene Daten)", expanded=True):
    zeilen = []
    for w in C.E1_WELTEN:
        for rein in (False, True):
            for r in C.E1_RADIEN:
                s = ev.reihe_e1(w, r, rein)
                datenname = ("3 + 3, 10 % vertauscht" if w == "standard" else "3 + 3, ohne vertauschte") + (", bereinigt" if rein else "")
                zeilen.append((datenname, ev.zahl(r), f"{ev.zahl(s['hart'])} % ({ev.zahl(s['hart_n'], 1)})", f"{ev.zahl(s['hart_zufall'])} %",
                               f"{ev.zahl(s['weich'])} % ({ev.zahl(s['weich_n'], 1)})", f"{ev.zahl(s['weich_zufall'])} %",
                               f"{ev.vz(s['diff'].mittel)} ({ev.intervall(s['diff'])})", f"{s['hart_schlechter_als_zufall']} von {s['n']}"))
    _tabelle(("Daten", "Radius", "Deckpflicht: Fehler (Prototypen)", "gleich viele zufällige", "Auslassen: Fehler (Prototypen)", "gleich viele zufällige",
              "Pflicht minus Auslassen, Punkte (95 %)", "Pflicht schlechter als Zufall"), zeilen)
    rest = ev.e1_bilanz_ohne_falsche_labels()
    pflicht_radien = ", ".join(sorted({ev.radius_text(r) for _, _, r in rest["pflicht"]}))
    st.caption(
        "Die Welten mit und ohne vertauschte Labels haben verschiedene Instanzen; die Spalte „Pflicht minus Auslassen“ vergleicht innerhalb derselben Instanzen. "
        "Je Zeile gibt es einen Messsatz; für die Intervalle zugleich ist nicht korrigiert. "
        f"In den {len(rest['auslassen']) + len(rest['offen']) + len(rest['pflicht'])} Zeilen ohne falsche Labels oder nach Bereinigung liegt der Abstand zwischen {ev.vz(rest['kleinste'])} und {ev.vz(rest['groesste'])} Punkten: "
        f"Das Auslassen liegt in {len(rest['auslassen'])} nachweisbar vorn, in {len(rest['offen'])} ist nichts nachweisbar, in {len(rest['pflicht'])} (Radius {pflicht_radien}) liegt die vollständige Deckung vorn."
    )

st.markdown("---")

# --- Experiment 2: Gegner mit derselben Idee --------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 2: Der Gegner mit derselben Idee")
st.markdown("Links die Überdeckung mit den Einstellungen der Seitenleiste, rechts ein Gegner auf derselben Instanz. **Bereinigung** streicht auffällige Punkte (Wilson), bevor der Gegner rechnet.")
std = ev.tabellen()["abstimmung"]["standard"]["wahl"]
c1, c2, c3 = st.columns([2, 1, 1.6])
verfahren = c1.radio("Gegner", list(C.E3_VERFAHREN), horizontal=True, key="e3_verfahren")
rein = c2.checkbox("vorher bereinigen", value=C.DEFAULT_E3_BEREINIGT, key="e3_rein")
k_wert, knn_wert, gierig = std["w_kmed"]["p"], std["knn"]["p"], False
if verfahren in ("k-Medoids", "k-Means"):
    k_wert = c3.slider("k (Prototypen je Klasse)", C.KS[0], C.KS[-1], value=std["w_kmed"]["p"], key="e3_k")
elif verfahren == "k-NN":
    knn_wert = c3.select_slider("k von k-NN", options=list(C.KNN), value=std["knn"]["p"], key="e3_knn")
else:
    gierig = c3.radio("Überdeckung rechnen", ["exakt", "gierig"], horizontal=True, key="e3_rechnung", help="Gleicher Radius, gleiche Strafe, nur der Rechenweg ändert sich.") == "gierig"
gegner = _sicher(_gegner, welt, seed, verfahren, rein, k_wert, knn_wert, gierig, radius, lam, grund)
links, rechts = st.columns(2)
with links:
    st.markdown(f"**Überdeckung** ({je_a + je_b} Prototypen): {ev.zahl(analyse.fehler)} % Fehler")
    st.plotly_chart(build_karte(daten, gebiete_haupt, daten.x[proto], daten.y[proto], radius=radius, offen=analyse.loesung.offene_punkte),
                    width="stretch", key="e3_links", config=PLOT)
with rechts:
    gespeichert = "" if verfahren == "k-NN" else f" ({len(gegner.yp)} Prototypen)"
    st.markdown(f"**{gegner.name}**{gespeichert}: {ev.zahl(gegner.fehler)} % Fehler")
    if verfahren == "k-NN":
        voll = np.flatnonzero(~gegner.entfernt)
        karte = build_karte(daten, gebiete_knn(bereich, daten.x[voll], daten.y[voll], knn_wert), entfernt=gegner.entfernt)
    else:
        ist_ue = verfahren == "Überdeckung (Variante)"
        offen2 = np.flatnonzero(~gegner.entfernt)[gegner.loesung.offene_punkte] if ist_ue else ()
        karte = build_karte(daten, gebiete_prototypen(bereich, gegner.xp, gegner.yp), gegner.xp, gegner.yp, radius=radius if ist_ue else None,
                            offen=offen2, entfernt=gegner.entfernt, symbol="diamond" if gegner.echte_punkte else "square",
                            protoname="Prototyp" if gegner.echte_punkte else "Mittelwert")
    st.plotly_chart(karte, width="stretch", key="e3_rechts", config=PLOT)
if verfahren == "k-Means":
    st.caption("Bei k-Means sind die gespeicherten Punkte Mittelwerte (Quadrate), meist keine Trainingspunkte.")
zeilen_name = ev.e3_schluessel(verfahren, rein, gierig)
gilt = ev.e3_reihe_gilt(welt, radius, lam, grund, verfahren, rein, k_wert, knn_wert, gierig)
if zeilen_name is None:
    st.info("Diese Auswahl ist dieselbe wie im linken Bild. Wählen Sie die Bereinigung oder die gierige Rechnung.")
else:
    paar = ev.b2_zeile(zeilen_name)["paar"] if gilt else None
    _box(ev.verdict_e3(analyse.fehler, gegner.fehler, gegner.name, paar, ev.zweiter_satz_standard(zeilen_name) if gilt else None))
    b2 = ev.tabellen()["standard"]["b2"]
    diffs = np.subtract(b2["ue"]["fehler"], b2[zeilen_name]["fehler"])
    st.markdown(f"**Verteilung der gepaarten Differenzen** über 200 Instanzen (abgestimmte Einstellung dieser Zeile: {ev.B2_NAMEN[zeilen_name]}, {ev.einstellung_text(zeilen_name, ev.b2_einstellung(zeilen_name))}).")
    st.plotly_chart(build_hist_diff(diffs, analyse.fehler - gegner.fehler if gilt else None), width="stretch", key="e3_hist", config=PLOT)
    st.caption("Histogramm der Differenzen: Mittelwert und Zahl der besseren Instanzen können auseinanderlaufen."
               + (" Gestrichelt: diese Instanz." if gilt else " Diese Instanz wird nicht eingezeichnet, weil die gezeigte Einstellung von der Reihe abweicht."))

with st.expander("Eingefrorene Tabelle: Standardwelt, 200 Instanzen, Einstellungen auf 100 getrennten Instanzen gewählt", expanded=True):
    zeilen = []
    for name, _ in ev.B2_ZEILEN:
        z = ev.b2_zeile(name)
        paar = z["paar"]
        zeilen.append((z["titel"], ev.einstellung_text(name, ev.b2_einstellung(name)), f"{ev.zahl(z['mittel'])} %", f"{ev.zahl(z['median'])} %",
                       ev.zahl(z["punkte"], 1), "" if paar is None else f"{ev.vz(paar.mittel)} ({ev.intervall(paar)})",
                       "" if paar is None else f"{paar.besser} / {paar.schlechter}"))
    _tabelle(("Verfahren", "Einstellung", "Fehler (Mittel)", "Median", "gespeicherte Punkte", "Überdeckung minus dieses, Punkte (95 %)", "Überdeckung besser / schlechter"), zeilen)
    st.caption("Negative Differenz: Die Überdeckung macht weniger Fehler. Erfundene Daten; 95-%-Intervalle aus den gepaarten Differenzen (Mittel ± 1,96 Standardfehler). Ein Intervall mit 0 ist kein Nachweis von Gleichheit; für die vielen Intervalle zugleich ist nicht korrigiert. Die Tabelle stammt von einem Messsatz; einen zweiten gibt es für Bereinigung + k-Medoids und k-NN (unten). Die übrigen Zeilen sind Ergebnisse auf nur einem Satz.")
    st.markdown("**Was bringt die Bereinigung?** Fehler ohne minus mit Bereinigung, bei jeweils gleicher Einstellung vor und nach (positive Werte: weniger Fehler mit Bereinigung; ein Messsatz):")
    lehr = ev.lehrpunkt_bereinigung()
    _tabelle(("Verfahren", "Punkte (95 %)", "gleiche Einstellung?"),
             [(t, f"{ev.vz(p.mittel)} ({ev.intervall(p)})", "ja" if gleich else f"nein: {ev.einstellung_text(t, a)} gegen {ev.einstellung_text(t, b)}")
              for t, (p, gleich, a, b) in lehr.items()])
    frisch = ev.tabellen()["frisch"]
    pu, pk = ev.S.paare(frisch["ue"]["fehler"], frisch["w_kmed"]["fehler"]), ev.S.paare(frisch["ue"]["fehler"], frisch["knn"]["fehler"])
    st.markdown(
        f"**Zweiter Instanzsatz** (200 weitere, nie zum Abstimmen benutzte Instanzen, gleiche Einstellungen): Überdeckung {ev.zahl(float(np.mean(frisch['ue']['fehler'])))} %, "
        f"Bereinigung + k-Medoids {ev.zahl(float(np.mean(frisch['w_kmed']['fehler'])))} %, k-NN {ev.zahl(float(np.mean(frisch['knn']['fehler'])))} %. "
        f"Überdeckung minus k-Medoids {ev.vz(pu.mittel)} ({ev.intervall(pu)}); minus k-NN {ev.vz(pk.mittel)} ({ev.intervall(pk)})."
    )
    pam = ev.tabellen()["pam"]
    pam_diff = ev.S.paare(pam["fehler_pam"], pam["fehler_exakt"])
    st.markdown(
        f"**Probe auf den Gegner:** PAM gegen die exakte k-Medoids-Lösung nach Bereinigung (k = {pam['k']}, 60 Instanzen): gleiches Abstandsziel in {pam['gleich']} von {pam['klassen']} Klassen, "
        f"sonst höchstens {ev.zahl(100 * (pam['max_verhaeltnis'] - 1), 1)} % größer; Testfehler PAM minus exakt {ev.vz(pam_diff.mittel)} ({ev.intervall(pam_diff)}) Punkte."
    )

st.markdown("---")

# --- Experiment 3: Woher kommt die Einstellung? -----------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 3: Woher kommt die Einstellung?")
st.markdown("Die Überdeckung bestimmt selbst, wie viele Prototypen jede Klasse bekommt; k-Medoids braucht eine Zahl. Wie der Vergleich ausgeht, hängt davon ab, woher diese Zahl kommt.")
c1, c2 = st.columns([1.3, 2])
e4_welt = c1.selectbox("Welt in Experiment 3", list(C.WELTEN), format_func=_welt_name, key="e4_welt")
e4_art = c2.radio("Art der Einstellung", list(C.ARTEN), format_func=lambda a: C.ART_NAMEN[a], horizontal=True, key="e4_art")
st.caption({"uebertragen": "Alle Verfahren laufen mit den Einstellungen, die auf der Standardwelt gewählt wurden.",
            "fest": "Jedes Verfahren bekommt je Welt eine eigene, auf getrennten Instanzen gewählte Einstellung; hervorgehoben ist k-Medoids mit eigener Zahl je Klasse (die Fassung mit gemeinsamem k ist darin enthalten).",
            "kv": "Jede Instanz wählt ihre Einstellung selbst durch 5-fache Kreuzvalidierung auf den Trainingspunkten; die k-Medoids-Fassung (gemeinsames k oder je Klasse) wurde je Welt auf getrennten Instanzen ausgewählt."}[e4_art])

reihe4 = ev.reihe_e4(e4_welt, e4_art)
st.markdown(f"**Diese Instanz** (Welt „{_welt_name(e4_welt)}“, Zufalls-Seed {seed}):")
zeige_instanz = True
if e4_art == "kv" and e4_welt not in C.KV_WELTEN:
    st.info("Für diese Welt ist die Kreuzvalidierung je Instanz nicht gemessen.")
    zeige_instanz = False
elif e4_art == "kv":
    if st.button("Kreuzvalidierung für diese Instanz rechnen (etwa 3 Sekunden)", key="e4_kv_knopf"):
        st.session_state["e4_kv_signatur"] = (e4_welt, seed)
    zeige_instanz = st.session_state.get("e4_kv_signatur") == (e4_welt, seed)
if zeige_instanz:
    with st.spinner("Rechne die Verfahren auf dieser Instanz (bei Kreuzvalidierung etwa 3 Sekunden) ..."):
        instanzzeilen = _sicher(_e4_instanz, e4_welt, seed, e4_art)
    _tabelle(("Verfahren", "Einstellung", "Testfehler", "Prototypen Klasse A / B"),
             [(z["titel"], z["einstellung"], f"{ev.zahl(z['fehler'])} %",
               f"{z['je_klasse'][0]} / {z['je_klasse'][1]}" + (" (alle Punkte)" if z["titel"] == "k-NN" else "")) for z in instanzzeilen])

if reihe4 is not None:
    st.markdown(f"**Eingefrorene Reihe** (erster Messsatz: {reihe4.n} andere Instanzen dieser Welt, erfundene Daten):")
    zeilen = [("**Überdeckung**", reihe4.ue_einstellung, f"{ev.zahl(reihe4.ue_fehler)} %", ev.zahl(reihe4.ue_punkte, 1), "")]
    for z in reihe4.zeilen:
        titel = f"**▶ {z.titel}**" if z.rolle == "gegner" else (f":gray[{z.titel} (andere Fassung)]" if z.rolle == "andere Fassung" else z.titel)
        diff = f"{ev.vz(z.paar.mittel)} ({ev.intervall(z.paar)})"
        zeilen.append((titel, z.einstellung, f"{ev.zahl(z.fehler)} %", ev.zahl(z.punkte, 1), f":gray[{diff}]" if z.rolle == "andere Fassung" else diff))
    _tabelle(("Verfahren", "Einstellung", "Fehler (Mittel)", "gespeicherte Punkte", "Überdeckung minus dieses, Punkte (95 %)"), zeilen)
    st.caption("▶ = der Gegner, auf den sich das Verdikt bezieht. Die Tabelle zeigt den ersten Messsatz; das Verdikt nimmt den zweiten dazu.")
    _box(ev.verdict_e4(reihe4.gegner.paar, reihe4.gegner.titel, e4_art, e4_welt, ev.reihe_e4(e4_welt, e4_art, "zweit").gegner.paar))
    if e4_art == "kv":
        st.markdown(ev.gegenprobe_text(e4_welt))
else:
    _box(ev.verdict_e4(None, "", e4_art, e4_welt))

with st.expander("Alle Welten im Überblick (gewählte Art der Einstellung)", expanded=False):
    zeilen = []
    for w in C.WELTEN:
        r4 = ev.reihe_e4(w, e4_art)
        if r4 is None:
            zeilen.append((_welt_name(w), "nicht gemessen", "", "", "", "", ""))
            continue
        g, g2 = ev.paare_e4(w, e4_art)
        knn, knn2 = ev.paare_e4(w, e4_art, "knn")
        zeilen.append((_welt_name(w), f"{ev.zahl(r4.ue_fehler)} % ({ev.zahl(r4.ue_punkte, 1)})", r4.gegner.titel, f"{ev.vz(g.mittel)} ({ev.intervall(g)})",
                       f"{ev.vz(g2.mittel)} ({ev.intervall(g2)})", f"{ev.vz(knn.mittel)} ({ev.intervall(knn)})",
                       f"{ev.vz(knn2.mittel)} ({ev.intervall(knn2)})"))
    _tabelle(("Welt", "Überdeckung: Fehler (Prototypen)", "hervorgehobener Gegner", "Überdeckung minus Gegner (95 %)", "dasselbe, zweiter Satz",
              "Überdeckung minus k-NN (95 %)", "minus k-NN, zweiter Satz"), zeilen)
    welten_zahl = len(C.KV_WELTEN) if e4_art == "kv" else len(C.WELTEN)
    for schluessel, titel in (("gegner", "gegen den hervorgehobenen Gegner"), ("knn", "gegen k-NN")):
        st.markdown(f"**Bilanz {titel}** ({welten_zahl} Welten, beide Messsätze): {ev.bilanz_text(ev.bilanz_beide(e4_art, schluessel))}.")
    if e4_art == "kv":
        st.markdown(f"**Gegenprobe gegen k-Medoids mit je Welt fest gewählten Zahlen** (Überdeckung mit Selbstwahl, beide Messsätze): {ev.bilanz_text(ev.bilanz_beide('kv', 'fest_paar'))}.")
    st.caption("Die Intervalle sind nicht für Mehrfachvergleiche korrigiert (acht Welten, zwei Messsätze, mehrere Gegner): Ein einzelnes, knapp neben 0 liegendes Intervall kann Zufall sein. „Vorn“ oder „dahinter“ ohne Zusatz heißt: auf beiden Sätzen.")

st.markdown("---")

# --- Experiment 4: gleich gute Lösungen (die Falle) ------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 4: Gleich gut, anders klassifiziert (die Falle)")
st.markdown("**„Bewiesen optimal, also die richtigen Prototypen.“** Optimal ist die Auswahl nur für die Kosten. Von der Lage eines Prototyps zählt dort nur, welche eigenen Punkte er deckt und wie viele fremde in seinem Radius liegen, nicht *wo* er unter ihnen sitzt. Hier werden andere Lösungen **mit denselben Kosten und derselben Anzahl** gezogen (über zufällige Zweitziele, also **nicht gleichverteilt** über alle gleich guten Lösungen). Einstellungen: Seitenleiste.")
c1, c2, c3 = st.columns([1.1, 1, 1])
ziehseed = int(c1.number_input("Zufalls-Seed der Ziehungen", 0, C.ZIEHSEED_MAX, 0, step=1, key="e5_ziehseed"))
sig5 = signatur + (ziehseed,)
if st.session_state.get("e5_sig") != sig5:
    st.session_state["e5_sig"], st.session_state["e5_nummer"], st.session_state["e5_zwanzig"] = sig5, 0, False
if c2.button("🔀 Andere gleich gute Lösung", key="e5_andere"):
    st.session_state["e5_nummer"] += 1
if c3.button(f"{C.ZIEHUNGEN} Lösungen ziehen", key="e5_knopf"):
    st.session_state["e5_zwanzig"] = True
nummer = st.session_state["e5_nummer"]
if nummer:
    with st.spinner("Ziehe eine gleich gute Lösung ..."):
        eine = _sicher(_e5, welt, seed, radius, lam, grund, ziehseed, (nummer - 1,))
    andere = list(eine.mengen[0])
    g2 = gebiete_prototypen(bereich, daten.x[andere], daten.y[andere])
    kippt = g2 != gebiete_haupt
    links, rechts = st.columns(2)
    with links:
        st.markdown(f"**Zentralste Lösung** ({ev.zahl(analyse.fehler)} % Fehler)")
        st.plotly_chart(build_karte(daten, gebiete_haupt, daten.x[proto], daten.y[proto], radius=radius), width="stretch", key="e5_links", config=PLOT)
    with rechts:
        st.markdown(f"**Ziehung {nummer}** ({ev.zahl(eine.fehler[0])} % Fehler)")
        st.plotly_chart(build_karte(daten, g2, daten.x[andere], daten.y[andere], radius=radius, kippt=kippt), width="stretch", key="e5_rechts", config=PLOT)
    gleich = sorted(andere) == sorted(int(i) for i in proto)
    st.caption(f"Kosten {ev.zahl(eine.kosten)} wie die zentralste ({ev.zahl(analyse.loesung.kosten)}), je {eine.anzahl} Prototypen. "
               + ("Diese Ziehung ist dieselbe Auswahl." if gleich else f"Auf {ev.zahl(100 * float(kippt.mean()), 1)} % der gezeigten Fläche ändert sich die Einordnung (violett)."))
if st.session_state["e5_zwanzig"]:
    with st.spinner(f"Ziehe {C.ZIEHUNGEN} gleich gute Lösungen (etwa 1 Sekunde, bei 450 Trainingspunkten etwa 2 Sekunden) ..."):
        zw = _sicher(_e5, welt, seed, radius, lam, grund, ziehseed, tuple(range(C.ZIEHUNGEN)))
    st.plotly_chart(build_hist_fehler(zw.fehler, analyse.fehler), width="stretch", key="e5_hist", config=PLOT)
    _box(ev.verdict_e5(zw))
else:
    st.info("Erst eine Ziehung auslösen: Die Zahlen unten gelten für die Reihe, nicht für diese Instanz.")
b6 = ev.b6_zusammenfassung()
st.markdown(
    f"**Reihe** (Standardwelt, abgestimmte Einstellung, {b6['n']} Instanzen, je {C.ZIEHUNGEN} Ziehungen, erfundene Daten): Schon 5 Ziehungen liefern in {b6['verschieden5']} Instanzen verschiedene Lösungen. "
    f"Testfehler im Mittel über die Instanzen: kleinster {ev.zahl(b6['min'])} %, Mittel {ev.zahl(b6['mittel'])} %, größter {ev.zahl(b6['max'])} %; Spanne je Instanz im Median {ev.zahl(b6['spanne_median'])}, höchstens {ev.zahl(b6['spanne_max'])} Punkte. "
    f"Die zentralste Lösung liegt bei {ev.zahl(b6['zentral'])} % (ob sie sich vom Mittel der Ziehungen unterscheidet, ist nicht getestet). Den kleinsten Wert kann niemand wählen: Dafür braucht man die Testdaten. "
    "Kleinster und größter Wert aus 20 Ziehungen hängen an der Zahl der Ziehungen und lassen sich nicht mit den gepaarten Abständen aus Experiment 2 verrechnen."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist oder wegfällt | Wer setzt an |
|---|---|---|
| **Optimiert werden die Kosten des Modells**, nicht der Testfehler | Mehrere Lösungen mit gleichen Kosten ordnen verschieden ein (Experiment 4). | [mengenueberdeckung-demo](https://github.com/sebastian-hanisch/mengenueberdeckung-demo) zeigt die Mengenüberdeckung selbst, gierig gegen exakt |
| **Das Programm wird bewiesen gelöst** | Bei großen Mengenüberdeckungen kann der Beweis teuer werden oder ausbleiben. Was eine Schranke aus dem relaxierten Programm dann aussagt, zeigt die verlinkte Demo. | [mengenueberdeckung-schranke-demo](https://github.com/sebastian-hanisch/mengenueberdeckung-schranke-demo) |
| **Prototypen und Radius genügen** als Beschreibung | Andere Wege, bei denen wenige Punkte die Grenze festlegen: Stützvektoren. | [weiche-marge-demo](https://github.com/sebastian-hanisch/weiche-marge-demo) |
| **Labels sind bekannt** | Ohne Labels sucht man Gruppen; dort sind Mittelwert und Medoid das Thema. | [kmeans-demo](https://github.com/sebastian-hanisch/kmeans-demo) |
| **Radius fest, Zahl gesucht** | Ist die Zahl fest und der Radius klein zu machen, ist es ein anderes Problem. | [p-center-demo](https://github.com/sebastian-hanisch/p-center-demo) |
| **Radius und λ aus einem festen Raster** | Die Messreihen gelten für dieses Raster: Mit dem früheren, gröberen Radiusraster fiel das Urteil in der Ring-Welt mit fester Einstellung auf beiden Messsätzen anders aus (Experiment 3). Ein feineres λ ist nicht gemessen. | - |
| **Zwei Klassen in zwei Dimensionen, erfundene Daten** | Über andere Dimensionen, mehr Klassen, schiefe Klassenanteile oder echte Daten sagt die Demo nichts. | - |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(ANNAHMEN_MARKDOWN)

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben** je Klasse $c$: ihre Trainingspunkte $E_c$, ein Radius $r$ und die Strafe $\lambda$. **Gesucht** ist eine Menge von Prototypen unter den Punkten der Klasse.

| Symbol | Bedeutung |
|---|---|
| $d_{ij}$ | Abstand der Punkte $i$ und $j$ |
| $a_{ij}$ | 1, wenn $d_{ij} \le r$, sonst 0 (Prototyp $j$ deckt Punkt $i$) |
| $f_j$ | Zahl der Trainingspunkte der anderen Klasse im Radius um $j$ |
| $g$ | Grundkosten je Prototyp: 1 (Standard) oder $1/n$ mit $n$ = Zahl aller Trainingspunkte |
| $x_j$ | 1, wenn $j$ Prototyp ist |
| $u_i$ | 1, wenn Punkt $i$ offen bleibt (kostet 1) |
"""
    )
    st.markdown(
        r"""
$$\min \; \sum_{j \in E_c} (g + \lambda f_j)\, x_j + \sum_{i \in E_c} u_i$$

$$\sum_{j \in E_c} a_{ij}\, x_j + u_i \ge 1 \quad \text{für alle } i \in E_c$$

$$x_j \in \{0, 1\}, \qquad u_i \in \{0, 1\}$$

**Deckpflicht** (Experiment 1): zusätzlich $u_i = 0$ für alle $i$. Beide Fassungen unterscheiden sich nur in dieser Bedingung.

**Zweites Ziel.** Unter allen Lösungen mit kleinsten Kosten werden die mit den wenigsten Prototypen genommen, unter diesen die mit der kleinsten Abstandssumme

$$\sum_{j} x_j \sum_{i \in E_c,\, a_{ij} = 1} d_{ij}$$

Exakte Gleichstände dieser Summe (bei Summen, die sich um weniger als etwa $10^{-5}$ unterscheiden) entscheidet eine feste Rangfolge der Listenplätze. Für Experiment 4 ersetzt ein zufälliges Gewicht je Kandidat die Abstandssumme.

**Einordnen.** Ein neuer Punkt bekommt die Klasse seines nächsten Prototyps (bei gleichem Abstand den kleineren Listenplatz, Klasse A zuerst). Bekommt eine Klasse keinen Prototyp, erhält sie ihren Medoid.

**Herkunft.** Die Idee, Prototypenwahl als Überdeckung je Klasse zu formulieren, stammt aus J. Bien und R. Tibshirani, *Prototype Selection for Interpretable Classification*, Annals of Applied Statistics 5(4), 2011 (arXiv 1202.5933; Einleitung und Abschnitte zu Modell und Lösungsverfahren im Volltext gelesen). Die Fassung hier ist eine eigene: Dort kann **jeder** Trainingspunkt Prototyp einer Klasse sein, hier nur ein Punkt der eigenen Klasse. Die Kosten je Prototyp sind dort eine Grundgebühr (meist 1/n) plus die Zahl der fremden Punkte im Radius, je offenem Punkt 1; so rechnet diese Demo nur mit „Grundkosten 1/n“ und λ = 1. Dort wird gierig oder über ein gerundetes lineares Programm gelöst, der Radius lässt sich per Kreuzvalidierung wählen, und die Stärke des Verfahrens sehen die Autoren vor allem in der Deutbarkeit. Hier wird exakt gelöst.
"""
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)

sync_query_params({**werte, "e1_welt": e1_welt, "e1_pflicht": e1_pflicht, "e1_radius": e1_radius, "e1_rein": e1_rein,
                   "e4_welt": e4_welt, "e4_art": e4_art})
