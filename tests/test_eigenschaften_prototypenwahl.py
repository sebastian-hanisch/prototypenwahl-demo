"""Eigenschaften, die ohne Kenntnis der richtigen Lösung gelten müssen: Umordnen, Umbenennen, Verschieben, Skalieren; Alternativlösungen."""

import numpy as np
import pytest

import ptw_auswahl as A
import ptw_gegner as G
import ptw_ueberdeckung as U
from ptw_daten import erzeuge
from ptw_rng import SplitMix64


def _daten(seed, welt="standard", n=70):
    d = erzeuge(welt, seed, train=n, test=300)
    return d


def _kosten_anzahl(loesung):
    return [(k.kosten, len(k.wahl)) for k in loesung.klassen]


@pytest.mark.parametrize("seed", range(12))
def test_punkte_umordnen_aendert_kosten_und_anzahl_nicht(seed):
    d = _daten(seed)
    perm = list(range(len(d.y)))
    SplitMix64(seed).shuffle(perm)
    a = U.ueberdeckung(d.x, d.y, 0.18, 1.0)
    b = U.ueberdeckung(d.x[perm], d.y[perm], 0.18, 1.0)
    assert _kosten_anzahl(a) == _kosten_anzahl(b)


@pytest.mark.parametrize("seed", range(12))
def test_klassen_umbenennen_vertauscht_nur_die_klassen(seed):
    d = _daten(seed)
    a = U.ueberdeckung(d.x, d.y, 0.18, 1.0)
    b = U.ueberdeckung(d.x, 1 - d.y, 0.18, 1.0)
    assert _kosten_anzahl(a) == list(reversed(_kosten_anzahl(b)))


@pytest.mark.parametrize("seed", range(8))
def test_verschieben_und_skalieren_mit_radius_aendert_nichts(seed):
    d = _daten(seed)
    a = U.ueberdeckung(d.x, d.y, 0.18, 1.0)
    for faktor, schub in ((4.0, 2.0), (0.25, -1.0)):           # Zweierpotenzen: die Abstände skalieren ohne Rundung im Radiusvergleich
        b = U.ueberdeckung(d.x * faktor + schub, d.y, 0.18 * faktor, 1.0)
        assert _kosten_anzahl(a) == _kosten_anzahl(b)


@pytest.mark.parametrize("welt", ["standard", "ring", "k28"])
def test_alternativloesungen_haben_dieselben_kosten_und_anzahl(welt):
    verschieden = 0
    for seed in range(4):
        d = _daten(seed, welt)
        zentral = U.ueberdeckung(d.x, d.y, 0.18, 1.0)
        for alt in A.alternativen(d.x, d.y, 0.18, 1.0, "1", welt, seed, 0, 6):
            assert _kosten_anzahl(alt) == _kosten_anzahl(zentral)
            assert U.check_feasible(alt, d.y)
            verschieden += sorted(alt.prototypen.tolist()) != sorted(zentral.prototypen.tolist())
    assert verschieden > 0


def test_ziehungen_sind_wiederholbar_und_einzeln_abrufbar():
    d = _daten(3)
    alle = A.alternativen(d.x, d.y, 0.18, 1.0, "1", "standard", 3, 7, 5)
    einzeln = A.alternativen(d.x, d.y, 0.18, 1.0, "1", "standard", 3, 7, [3])
    assert sorted(einzeln[0].prototypen.tolist()) == sorted(alle[3].prototypen.tolist())
    anderer_seed = A.alternativen(d.x, d.y, 0.18, 1.0, "1", "standard", 3, 8, 5)
    assert [sorted(a.prototypen.tolist()) for a in alle] != [sorted(a.prototypen.tolist()) for a in anderer_seed]


def test_zentralste_hat_die_kleinste_abstandssumme_unter_den_ziehungen():
    for seed in range(6):
        d = _daten(seed)
        zentral = U.ueberdeckung(d.x, d.y, 0.18, 1.0)
        for alt in A.alternativen(d.x, d.y, 0.18, 1.0, "1", "standard", seed, 0, 8):
            for z, a in zip(zentral.klassen, alt.klassen):
                assert U.loesungswert(z.modell, z.wahl)["summe"] <= U.loesungswert(a.modell, a.wahl)["summe"] + 2e-5


@pytest.mark.parametrize("seed", range(8))
def test_knn_und_wilson_haengen_nur_an_den_punkten(seed):
    d = _daten(seed)
    perm = list(range(len(d.y)))
    SplitMix64(100 + seed).shuffle(perm)
    assert np.array_equal(G.wilson_maske(d.x, d.y)[perm], G.wilson_maske(d.x[perm], d.y[perm]))
    assert np.array_equal(G.knn(d.x, d.y, d.xt, 5), G.knn(d.x[perm], d.y[perm], d.xt, 5))


def test_pam_abstandsziel_haengt_nicht_an_der_reihenfolge_kleiner_faelle():
    """Auf getrennten Haufen ist das Optimum eindeutig und PAM findet es in jeder Reihenfolge."""
    p = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [5.0, 0.0], [5.1, 0.0], [5.2, 0.0], [9.0, 0.0], [9.1, 0.0], [9.2, 0.0]])
    for seed in range(20):
        perm = list(range(len(p)))
        SplitMix64(seed).shuffle(perm)
        q = p[perm]
        med = G.pam(U.abstaende(q, q), 3)
        assert sorted(q[med, 0].tolist()) == [0.1, 5.1, 9.1]
