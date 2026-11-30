"""Orakel: ein anderer Rechenweg als der der Demo. Die Überdeckung gegen das Aufzählen aller Prototypmengen (Kosten, Anzahl, Abstandssumme),
direkt aus der Definition in Python-Schleifen mit exakten Brüchen; k-Medoids gegen Aufzählung und ein eigenes ganzzahliges Programm;
k-NN, Wilson und der nächste Prototyp gegen Schleifenfassungen (k-NN zusätzlich gegen scikit-learn, falls vorhanden)."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import optimize, sparse

import ptw_gegner as G
import ptw_ueberdeckung as U
from ptw_rng import SplitMix64


def _zufallsfall(seed, n=14):
    rng = SplitMix64(990_000 + seed)
    x = np.array([[rng.random(), rng.random()] for _ in range(n)])
    y = np.array([rng.below(2) for _ in range(n)])
    y[:2] = (0, 1)
    return x, y


def _dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _aufzaehlen(x, y, klasse, r, lam, grund, deckpflicht):
    """Alle Prototypmengen der Klasse: (Kosten als Bruch, Anzahl, Abstandssumme) der besten in dieser Reihenfolge."""
    eigen = [i for i in range(len(y)) if y[i] == klasse]
    fremd = [i for i in range(len(y)) if y[i] != klasse]
    grundkosten = Fraction(1) if grund == "1" else Fraction(1, len(y))
    beste = None
    for groesse in range(len(eigen) + 1):
        for menge in itertools.combinations(eigen, groesse):
            offen = sum(1 for i in eigen if not any(_dist(x[i], x[j]) <= r for j in menge))
            if deckpflicht and offen:
                continue
            kosten = sum((grundkosten + Fraction(lam) * sum(1 for f in fremd if _dist(x[f], x[j]) <= r) for j in menge), Fraction(0)) + offen
            summe = sum(_dist(x[i], x[j]) for j in menge for i in eigen if _dist(x[i], x[j]) <= r)
            wert = (kosten, groesse, summe)
            if beste is None or (kosten, groesse) < beste[:2] or ((kosten, groesse) == beste[:2] and summe < beste[2]):
                beste = wert
    return beste


@pytest.mark.parametrize("grund, deckpflicht", [("1", False), ("1", True), ("1/n", False)])
def test_exakte_loesung_gleich_aufzaehlung(grund, deckpflicht):
    faelle = 0
    for seed in range(40):
        x, y = _zufallsfall(seed)
        r = (0.2, 0.3, 0.45)[seed % 3]
        lam = (0.5, 1.0, 2.0)[(seed // 3) % 3]
        for klasse in (0, 1):
            if (y == klasse).sum() > 11:
                continue
            modell = U.klassenmodell(x, y, klasse, r, lam, grund)
            loesung = U.loese_klasse(modell, deckpflicht=deckpflicht)
            kosten, anzahl, summe = _aufzaehlen(x, y, klasse, r, lam, grund, deckpflicht)
            wert = U.loesungswert(modell, loesung.wahl)
            assert Fraction(wert["kosten"], modell.einheit) == kosten, (seed, klasse)
            assert wert["anzahl"] == anzahl, (seed, klasse)
            assert wert["summe"] == pytest.approx(summe, abs=2e-5), (seed, klasse)
            assert loesung.kosten == pytest.approx(float(kosten))
            faelle += 1
    assert faelle >= 40


def test_gierig_ist_nie_billiger_und_nicht_immer_gleich_teuer():
    teurer = 0
    for seed in range(60):
        x, y = _zufallsfall(seed)
        for klasse in (0, 1):
            modell = U.klassenmodell(x, y, klasse, 0.35, 1.0)
            gierig = U.loesungswert(modell, U.loese_gierig(modell))["kosten"]
            exakt = U.loesungswert(modell, U.loese_klasse(modell).wahl)["kosten"]
            assert gierig >= exakt
            teurer += gierig > exakt
    assert teurer > 0          # sonst wäre der gierige Zweig nie verschieden


def test_harte_kosten_sind_nie_kleiner_als_weiche():
    strikt = 0
    for seed in range(40):
        x, y = _zufallsfall(seed, 20)
        hart = U.ueberdeckung(x, y, 0.25, 1.0, deckpflicht=True).kosten
        weich = U.ueberdeckung(x, y, 0.25, 1.0).kosten
        assert hart >= weich
        strikt += hart > weich
    assert strikt > 0


def _kmedoids_aufzaehlen(d, k):
    return min(sum(min(d[i][j] for j in s) for i in range(len(d))) for s in itertools.combinations(range(len(d)), k))


def _kmedoids_milp(d, k):
    n = len(d)
    kosten = np.concatenate([np.asarray(d).ravel() * 1e4, np.zeros(n)])
    zuordnen = sparse.hstack([sparse.kron(sparse.identity(n), np.ones((1, n))), sparse.csr_matrix((n, n))])
    nur_offene = sparse.hstack([sparse.identity(n * n), -sparse.kron(np.ones((n, 1)), sparse.identity(n))])
    anzahl = sparse.csr_matrix(np.concatenate([np.zeros(n * n), np.ones(n)])[None, :])
    res = optimize.milp(kosten, constraints=[optimize.LinearConstraint(zuordnen, 1, 1), optimize.LinearConstraint(nur_offene, -np.inf, 0),
                                             optimize.LinearConstraint(anzahl, k, k)],
                        integrality=np.concatenate([np.zeros(n * n), np.ones(n)]), bounds=optimize.Bounds(0, 1), options={"mip_rel_gap": 0.0})
    assert res.status == 0
    medoide = np.flatnonzero(res.x[n * n:] > 0.5)
    return sum(min(d[i][j] for j in medoide) for i in range(n))


def test_pam_nie_unter_der_aufzaehlung():
    """PAM ist eine Lokalsuche: nie besser als das Optimum, aber nicht immer optimal."""
    optimal, schlechter = 0, 0
    for seed in range(80):
        x, _ = _zufallsfall(seed, 12)
        d = U.abstaende(x, x)
        k = 2 + seed % 3
        wert = d[:, G.pam(d, k)].min(axis=1).sum()
        opt = _kmedoids_aufzaehlen(d, k)
        assert wert >= opt - 1e-9
        optimal += wert <= opt + 1e-9
        schlechter += wert > opt + 1e-9
    assert optimal > 50 and schlechter + optimal == 80


def test_kmedoids_milp_gleich_aufzaehlung():
    for seed in range(15):
        x, _ = _zufallsfall(seed, 11)
        d = U.abstaende(x, x)
        assert _kmedoids_milp(d, 3) == pytest.approx(_kmedoids_aufzaehlen(d, 3), rel=1e-6)


def _knn_schleife(x, y, punkt, k):
    reihenfolge = sorted(range(len(y)), key=lambda i: (_dist(x[i], punkt), i))[:k]
    stimmen = sum(y[i] for i in reihenfolge)
    return 1 if 2 * stimmen > len(reihenfolge) else 0


def test_knn_gegen_schleife():
    for seed in range(25):
        x, y = _zufallsfall(seed, 30)
        xt, _ = _zufallsfall(seed + 500, 12)
        for k in (1, 3, 9):
            assert G.knn(x, y, xt, k).tolist() == [_knn_schleife(x, y, p, k) for p in xt]


def test_knn_gegen_scikit_learn():
    sk = pytest.importorskip("sklearn.neighbors")
    for seed in range(10):
        x, y = _zufallsfall(seed, 40)
        xt, _ = _zufallsfall(seed + 700, 50)
        for k in (1, 5, 15):
            referenz = sk.KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(x, y).predict(xt)
            assert np.array_equal(G.knn(x, y, xt, k), referenz)


def test_wilson_gegen_schleife():
    for seed in range(30):
        x, y = _zufallsfall(seed, 25)
        erwartet = []
        for i in range(len(y)):
            nachbarn = sorted((j for j in range(len(y)) if j != i), key=lambda j: (_dist(x[i], x[j]), j))[:3]
            erwartet.append(sum(y[j] == y[i] for j in nachbarn) >= 2)
        assert G.wilson_maske(x, y).tolist() == erwartet


def test_naechster_prototyp_gegen_schleife():
    for seed in range(20):
        x, y = _zufallsfall(seed, 8)
        xt, _ = _zufallsfall(seed + 300, 20)
        erwartet = [y[min(range(8), key=lambda j: (_dist(p, x[j]), j))] for p in xt]
        assert G.naechster_prototyp(x, y, xt).tolist() == erwartet
