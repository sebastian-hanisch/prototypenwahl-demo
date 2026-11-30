"""AppTest: Standard, jedes Preset mit seinem Verdikt, jeder Button, Regler an den Rändern, Permalink und die Experimente."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import ptw_constants as C
import ptw_evaluation as ev
import ptw_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen


def _fresh_app(**query) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _boxen(at) -> list[tuple[str, str]]:
    return [(art, e.value) for art in ("success", "info", "warning", "error") for e in getattr(at, art)]


def _text(at) -> str:
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [v for _, v in _boxen(at)])


def _box(at, stueck) -> tuple[str, str]:
    treffer = [(a, t) for a, t in _boxen(at) if stueck in t]
    assert len(treffer) == 1, (stueck, _boxen(at))
    return treffer[0]


def test_app_laedt_ohne_fehler_und_zeigt_die_kernbotschaft():
    at = _fresh_app()
    assert "Muss jeder Punkt gedeckt sein?" in at.title[0].value
    assert ev.kernbotschaft(ev.kernzahlen()) in _text(at)
    assert not at.error


def test_jede_verfahrensbeschreibung_steht_auf_der_seite():
    text = _text(_fresh_app())
    for name, beschreibung, spur in ev.beispielspur():
        assert name in text and beschreibung in text and spur in text


def test_jeder_button_laeuft_ohne_fehler():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run()
        assert not at.exception, (label, [str(e) for e in at.exception])


# --- Presets mit erwarteten Verdikten ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_laeuft_und_setzt_alle_regler(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    preset = C.PRESETS[name]
    for key, state_key in P.PRESET_KEYS.items():
        assert at.session_state[state_key] == preset[key], (name, key)


def _verdikt_e1(at):
    return next(t for _, t in _boxen(at) if "mit vollständiger Deckung" in t)


def _verdikt_e4(at):
    return next(((a, t) for a, t in _boxen(at) if "mit dieser Art der Einstellung" in t))


def test_presets_zeigen_die_beschriebenen_befunde():
    verdikte = {}
    for name in C.PRESETS:
        at = _fresh_app()
        at.sidebar.button(key=f"preset_{name}").click().run()
        verdikte[name] = (_verdikt_e1(at), _verdikt_e4(at))
    pflicht = verdikte["Jeder Punkt gedeckt"][0]
    assert "das Auslassen um" in pflicht                                   # mit falschen Labels: die Deckpflicht schadet auf dieser Instanz
    ohne = verdikte["Derselbe Zwang ohne falsche Labels"][0]
    reihe_ohne = ev.reihe_e1("ohne_rauschen", C.DEFAULT_E1_RADIUS, False)["diff"]
    assert f"**{ev.zahl(reihe_ohne.mittel)} Punkte** zugunsten des Auslassens" in ohne
    uebertragen = verdikte["Je ein Klumpen"][1]
    assert "für eine andere Welt gewählt wurde" in uebertragen[1] and "Auf beiden Messsätzen liegt die Überdeckung im Mittel vorn." in uebertragen[1]
    assert verdikte["Ring"][1][0] == "success"                                       # auf beiden Messsätzen vorn
    assert "Auf beiden Messsätzen liegt die Überdeckung im Mittel vorn." in verdikte["Ring"][1][1]
    zwei = verdikte["Zwei gegen acht"][1]
    assert zwei[0] == "info" and "Auf keinem der beiden Messsätze ist ein Unterschied nachweisbar" in zwei[1]
    # die Merkmale der Instanzen selbst: mit falschen Labels großer, ohne sie kleiner Abstand der Deckpflicht
    assert "ändert das Auslassen wenig" in ohne


def test_selbstwahl_zeigt_die_gegenprobe_und_die_bilanz_ueber_beide_saetze():
    at = _fresh_app()
    assert "Gegenprobe" not in _text(at)
    at.sidebar.button(key="preset_Ring").click().run()
    assert not at.exception
    text = _text(at)
    assert ev.gegenprobe_text("ring") in text
    assert ev.bilanz_text(ev.bilanz_beide("kv", "fest_paar")) in text and ev.bilanz_text(ev.bilanz_beide("kv", "knn")) in text
    assert "minus k-NN, zweiter Satz" in text


def test_feste_einstellung_ring_ist_nur_ein_treffer_auf_einem_satz():
    at = _fresh_app()
    at.selectbox(key="e4_welt").set_value("ring").run()
    art, text = _verdikt_e4(at)
    assert art == "info" and "**Nur auf einem der beiden Messsätze** (dem zweiten) liegt die Überdeckung nachweisbar vorn" in text


def test_radiusschieber_zeigt_jeden_radius_mit_eigener_beschriftung():
    optionen = list(_fresh_app().sidebar.select_slider(key="radius").options)
    assert optionen == [ev.radius_text(r) for r in C.RADIEN] and len(set(optionen)) == 21


def test_e3_reihe_bei_standardeinstellung_und_abweichende_einstellung():
    at = _fresh_app()
    assert "Über 200 Instanzen mit dieser Einstellung" in _text(at)
    at.sidebar.select_slider(key="radius").set_value(0.30).run()
    assert not at.exception
    assert "Für diese Einstellung gibt es keine Reihe; eine einzelne Instanz entscheidet nichts." in _text(at)


@pytest.mark.parametrize("verfahren", C.E3_VERFAHREN)
@pytest.mark.parametrize("rein", [True, False])
def test_experiment2_alle_gegner(verfahren, rein):
    at = _fresh_app()
    at.radio(key="e3_verfahren").set_value(verfahren).run()
    at.checkbox(key="e3_rein").set_value(rein).run()
    assert not at.exception, [str(e) for e in at.exception]
    if verfahren == "Überdeckung (Variante)":
        if not rein:
            assert "dieselbe wie im linken Bild" in _text(at)
            at.radio(key="e3_rechnung").set_value("gierig").run()
            assert not at.exception and "Über 200 Instanzen" in _text(at)
    else:
        assert "Über 200 Instanzen mit dieser Einstellung" in _text(at)


def test_experiment2_andere_zahl_hat_keine_reihe():
    at = _fresh_app()
    at.slider(key="e3_k").set_value(C.KS[-1]).run()
    assert not at.exception and "Für diese Einstellung gibt es keine Reihe" in _text(at)


def test_experiment3_kreuzvalidierung_auf_knopfdruck():
    at = _fresh_app()
    at.radio(key="e4_art").set_value("kv").run()
    assert "Radius je Instanz" in _text(at)                       # Reihe sofort, die Instanz erst auf Knopfdruck
    assert "(gewählt)" not in _text(at)
    at.button(key="e4_kv_knopf").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "(gewählt)" in _text(at)


def test_experiment3_nicht_gemessene_welt():
    at = _fresh_app()
    at.selectbox(key="e4_welt").set_value("p450").run()
    at.radio(key="e4_art").set_value("kv").run()
    assert not at.exception and "nicht gemessen" in _text(at)
    with pytest.raises(KeyError):
        at.button(key="e4_kv_knopf")


@pytest.mark.parametrize("welt", list(C.WELTEN))
def test_experiment3_alle_welten_feste_und_uebertragene_einstellung(welt):
    at = _fresh_app()
    at.selectbox(key="e4_welt").set_value(welt).run()
    for art in ("uebertragen", "fest"):
        at.radio(key="e4_art").set_value(art).run()
        assert not at.exception, (welt, art, [str(e) for e in at.exception])
        assert _verdikt_e4(at)


def test_experiment4_eine_und_zwanzig_ziehungen():
    at = _fresh_app()
    assert "Erst eine Ziehung auslösen" in _text(at)
    at.button(key="e5_andere").click().run()
    assert not at.exception and "Ziehung 1" in _text(at)
    at.button(key="e5_andere").click().run()
    assert "Ziehung 2" in _text(at)
    at.button(key="e5_knopf").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "20 Lösungen mit denselben Kosten" in _text(at)
    at.sidebar.number_input(key="seed").set_value(3).run()        # neue Instanz: die Ziehungen werden zurückgesetzt
    assert "Ziehung 2" not in _text(at) and "Erst eine Ziehung auslösen" in _text(at)


def test_pdf_erst_auf_klick():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button(key="pdf_erstellen").click().run()
    assert not at.exception and at.get("download_button")


# --- Ränder ------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("radius", [C.RADIEN[0], C.RADIEN[-1]])
@pytest.mark.parametrize("lam", [C.LAMBDAS[0], C.LAMBDAS[-1]])
@pytest.mark.parametrize("grund", C.GRUND)
def test_alle_reglerraender(radius, lam, grund):
    at = _fresh_app(r=str(radius), lam=str(lam), grund=grund)
    assert at.session_state["radius"] == radius and at.session_state["grund"] == grund
    assert not at.error


def test_grosse_welt_mit_allen_experimenten():
    at = _fresh_app(welt="p450", e1r="0.08", e1pflicht="1", e1rein="1", e3welt="p450", e3art="fest")
    at.button(key="e5_knopf").click().run()
    assert not at.exception and "Lösungen mit denselben Kosten" in _text(at)


def test_seed_an_den_raendern():
    for seed in (0, C.SEED_MAX):
        at = _fresh_app(seed=str(seed))
        assert at.session_state["seed"] == seed


def test_permalink_wird_begrenzt_und_geprueft():
    at = _fresh_app(seed="999999", r="0.5", welt="gibtsnicht", lam="abc", e1pflicht="1")
    assert at.session_state["seed"] == C.SEED_MAX                  # begrenzt
    assert at.session_state["radius"] == C.DEFAULT_RADIUS          # nicht zugelassener Wert: Standard
    assert at.session_state["welt"] == C.DEFAULT_WELT
    assert at.session_state["lam"] == C.DEFAULT_LAMBDA
    assert at.session_state["e1_pflicht"] is True


def test_permalink_spiegelt_die_einstellung():
    at = _fresh_app()
    at.sidebar.number_input(key="seed").set_value(7).run()
    wert = at.query_params["seed"]
    assert (wert[0] if isinstance(wert, list) else wert) == "7"


def test_nicht_bewiesen_zeigt_eine_meldung_statt_eines_optimums(monkeypatch):
    import streamlit as st

    import ptw_ueberdeckung as U

    def streik(*a, **k):
        raise U.NichtBewiesen("Test")

    monkeypatch.setattr(ev, "analysiere", streik)
    st.cache_data.clear()                              # sonst käme die Lösung aus dem Cache eines früheren Tests
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception and any("nicht bewiesen" in e.value for e in at.error)
    assert not at.metric
    st.cache_data.clear()
