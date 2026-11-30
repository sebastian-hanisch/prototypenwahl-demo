"""Presets: Vollständigkeit, gültige Werte, Zufalls-Seeds nach der Regel „am nächsten am Median“, Standardwerte aus der Abstimmung."""

import numpy as np

import ptw_constants as C
import ptw_evaluation as ev
import ptw_presets as P


def test_jedes_preset_hat_hilfe_und_alle_schluessel():
    assert list(C.PRESETS) == list(C.PRESET_HELP) and len(C.PRESETS) == 6
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_sind_zugelassen():
    for name, preset in C.PRESETS.items():
        for schluessel, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[schluessel]]
            if spec.optionen is not None:
                assert wert in spec.optionen, (name, schluessel)
            else:
                assert spec.lo <= wert <= spec.hi, (name, schluessel)


def test_standardpreset_gleich_standardwerte():
    erstes = next(iter(C.PRESETS.values()))
    for key, state_key in P.PRESET_KEYS.items():
        assert erstes[key] == P.SETTING_SPECS[state_key].default, key


def test_setting_specs_decken_alle_preset_schluessel():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_presets_sind_paarweise_verschieden():
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


def test_standardregler_sind_die_abgestimmte_einstellung_der_standardwelt():
    assert [C.DEFAULT_RADIUS, C.DEFAULT_LAMBDA] == ev.abgestimmt("ue")
    assert C.DEFAULT_GRUND == "1" and C.DEFAULT_E1_RADIUS == 0.18


def test_preset_seeds_kommen_aus_der_regel_und_liegen_ausserhalb_der_abstimmung():
    """Die Seeds stehen in der Tabelle (Regel: kleinster Seed unter 0 bis 99 mit gepaarter Differenz am nächsten am Median der Reihe)."""
    eingefroren = ev.tabellen()["presets"]
    assert {k: v["seed"] for k, v in eingefroren.items()} == C.PRESET_SEEDS
    for eintrag in eingefroren.values():
        assert C.PRESET_SUCHE[0] <= eintrag["seed"] < C.PRESET_SUCHE[1] <= C.ABSTIMM_STANDARD[0]
        assert abs(eintrag["differenz"] - eintrag["median"]) <= 0.3


def test_preset_regel_fuer_zwei_faelle_nachgerechnet():
    """Für zwei Presets die Regel selbst nachrechnen: kein kleinerer Seed liegt näher am Median."""
    import ptw_make_tables as M

    faelle = M.preset_faelle(ev.tabellen())
    for name in ("standard", "ring"):
        _, funktion, median = faelle[name]
        eintrag = ev.tabellen()["presets"][name]
        assert abs(median - eintrag["median"]) < 1e-3
        ziel = abs(funktion(eintrag["seed"]) - median)
        assert ziel <= 0.3
        for seed in range(0, eintrag["seed"]):
            assert abs(funktion(seed) - median) > ziel - 1e-6


def test_reihe_im_hauptbild_nur_bei_passender_einstellung():
    r, lam = ev.abgestimmt("ue")
    assert ev.reihe_hauptbild("standard", r, lam, "1") == np.mean(ev.tabellen()["standard"]["b2"]["ue"]["fehler"])
    assert ev.reihe_hauptbild("ring", r, lam, "1") is None
    assert ev.reihe_hauptbild("standard", r, 2.0, "1") is None
    assert ev.reihe_hauptbild("standard", 0.30, lam, "1") is not None            # Kurve B3: gleicher λ, anderer Radius
    assert ev.reihe_hauptbild("standard", r, lam, "1/n") is not None             # Zeile „Grundkosten 1/n, Einstellung der Überdeckung“
