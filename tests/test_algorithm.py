"""Mini-Tests je Einheit an der Zahlengeraden aus conftest.py; alle Erwartungswerte sind von Hand gerechnet."""

from fractions import Fraction

import numpy as np
import pytest

import ptw_auswahl as A
import ptw_constants as C
import ptw_gegner as G
import ptw_statistik as S
import ptw_ueberdeckung as U
from ptw_daten import erzeuge, zufallsstrom
from ptw_rng import SplitMix64, exact_cos

R = 2.0


def _modell(gerade, klasse, grund="1", r=R, lam=1.0):
    x, y = gerade
    return U.klassenmodell(x, y, klasse, r, lam, grund)


def _positionen(x, idx):
    return sorted(int(v) for v in x[idx, 0])


def test_deckmatrix_schliesst_den_rand_ein():
    d = np.array([[0.0, 2.0, 2.1]])
    assert U.deckmatrix(d, 2.0).tolist() == [[True, True, False]]


def test_fremde_im_radius(gerade):
    assert _modell(gerade, 0).fremde.tolist() == [0, 0, 0, 3]      # nur die 8 hat die B-Punkte 7, 9, 10 im Radius
    assert _modell(gerade, 1).fremde.tolist() == [1, 1, 1]         # jeder B-Punkt hat die 8 im Radius


def test_kosten_in_ganzen_einheiten():
    k, offen, einheit = U.kosten(np.array([0, 3]), 1.0, 7, "1")
    assert (k.tolist(), offen, einheit) == ([2, 8], 2, 2)          # 1 und 1 + 3 in Halben
    k, offen, einheit = U.kosten(np.array([0, 3]), 0.5, 7, "1/n")
    assert einheit == 14 and offen == 14 and k.tolist() == [2, 23]  # 1/7 = 2/14 und 1/7 + 3 * 0,5 = 23/14
    assert Fraction(int(k[1]), einheit) == Fraction(1, 7) + Fraction(3, 2)


def test_deckungsbedingung_mit_und_ohne_auslassspalten(gerade):
    modell = _modell(gerade, 0)
    _, schranken = U.add_deckung(modell, deckpflicht=False)
    assert np.asarray(schranken.ub).tolist() == [1] * 8
    _, schranken = U.add_deckung(modell, deckpflicht=True)
    assert np.asarray(schranken.ub).tolist() == [1] * 4 + [0] * 4


def test_stufe1_hart_und_weich(gerade):
    modell = _modell(gerade, 0)
    assert U.loese_stufe1(modell, deckpflicht=True) == (10, 2)     # Kosten 5 (Halbe), zwei Prototypen: {1, 2 oder 3} + {8}
    assert U.loese_stufe1(modell, deckpflicht=False) == (4, 1)     # Kosten 2: ein Prototyp, die 8 offen
    assert U.loese_stufe1(_modell(gerade, 1)) == (4, 1)            # B: nur die 9, Kosten 2 (eine Einheit Strafe)


def test_stufe2_waehlt_die_zentralste(gerade):
    modell = _modell(gerade, 0)
    wahl = U.loese_stufe2(modell, 4, 1, U.ziel_zentralste(modell))
    assert _positionen(gerade[0], modell.eigen[wahl]) == [2]
    assert modell.summe.tolist() == [3.0, 2.0, 3.0, 0.0]           # Abstandssummen 3, 2, 3, 0


def test_drei_gleich_gute_loesungen(gerade):
    modell = _modell(gerade, 0)
    werte = [U.loesungswert(modell, [j]) for j in range(4)]
    assert [w["kosten"] for w in werte] == [4, 4, 4, 14]           # 1, 2 oder 3 kosten je 2, die 8 kostet 1 + 3 + 3 offene


def test_exakte_gleichstaende_gehen_zum_kleineren_platz():
    x = np.array([[0.0, 0.0], [0.5, 0.0], [9.0, 0.0]])
    y = np.array([0, 0, 1])
    # zwei Punkte decken einander: als Prototyp gleichwertig (Kosten, Anzahl und Abstandssumme); der kleinere Platz gewinnt
    loesung = U.ueberdeckung(x, y, 1.0, 1.0)
    assert loesung.klassen[0].wahl.tolist() == [0]


def test_gierig_schritt_und_abbruch(gerade):
    modell = _modell(gerade, 0)
    offen = np.ones(4, dtype=bool)
    assert U.gierig_schritt(modell, offen) == 1                    # 1, 2, 3 haben Verhältnis 2/3; die 2 ist zentralste
    offen = np.array([False, False, False, True])                  # nur die 8 offen: Prototyp 8 kostet 4, Auslassen 1
    assert U.gierig_schritt(modell, offen) is None


def test_streichen_auch_bei_kostengleichstand():
    # Prototyp 0 deckt nur sich selbst: ihn zu streichen kostet 1 offenen Punkt und spart Kosten 1 (Gleichstand): streichen
    x = np.array([[0.0, 0.0], [10.0, 0.0]])
    modell = U.klassenmodell(x, np.array([0, 1]), 0, 1.0, 1.0)
    assert U.streiche_ueberfluessige(modell, [0]) == []


def test_medoid_ersatz_ohne_prototyp(gerade):
    x, y = gerade
    loesung = U.ueberdeckung(x, y, 0.5, 1.0)                       # r = 0,5: in B lohnt kein Prototyp (Kosten 3 = alle offen)
    b = loesung.klassen[1]
    assert b.wahl.tolist() == [] and b.kosten == 3.0
    assert _positionen(x, b.prototypen) == [9]                     # Medoid von {7, 9, 10}
    assert U.medoid_ersatz(np.array([[0.0, 1.0], [1.0, 0.0]])) == 0


def test_radius_anderthalb_laesst_die_sieben_offen(gerade):
    x, y = gerade
    loesung = U.ueberdeckung(x, y, 1.5, 1.0)
    assert _positionen(x, loesung.klassen[1].prototypen) == [10]
    assert _positionen(x, loesung.klassen[1].modell.eigen[loesung.klassen[1].offen]) == [7]


def test_harte_und_weiche_ueberdeckung_der_geraden(gerade):
    x, y = gerade
    weich = U.ueberdeckung(x, y, R, 1.0)
    hart = U.ueberdeckung(x, y, R, 1.0, deckpflicht=True)
    assert _positionen(x, weich.prototypen) == [2, 9] and weich.kosten == 4.0
    assert _positionen(x, hart.prototypen) == [2, 8, 9] and hart.kosten == 7.0
    assert U.check_feasible(weich, y) and U.check_feasible(hart, y)
    assert _positionen(x, weich.offene_punkte) == [8] and len(hart.offene_punkte) == 0


def test_grundkosten_eins_durch_n_aendert_den_einzelnen_fehlpunkt():
    x = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 0.0], [9.0, 0.0], [9.1, 0.0]])
    y = np.array([0, 0, 0, 1, 1])
    eins = U.ueberdeckung(x, y, 0.5, 1.0, grund="1").klassen[0]
    n_tel = U.ueberdeckung(x, y, 0.5, 1.0, grund="1/n").klassen[0]
    assert eins.wahl.tolist() == [0]                               # Punkt 5.0: Prototyp und Auslassen kosten je 1, das zweite Ziel lässt ihn offen
    assert sorted(n_tel.wahl.tolist()) == [0, 2]                   # bei 1/n ist ein eigener Prototyp billiger als offen lassen


def test_check_feasible_erkennt_falsche_loesungen(gerade):
    x, y = gerade
    loesung = U.ueberdeckung(x, y, R, 1.0)
    assert not U.check_feasible(loesung, 1 - y)                    # Prototypen gehören dann zur falschen Klasse
    hart_verlangt = U.Ueberdeckung(loesung.klassen, R, 1.0, "1", True, "exakt")
    assert not U.check_feasible(hart_verlangt, y)                  # die 8 ist offen


def test_nicht_bewiesen_wird_nicht_als_optimum_ausgegeben(gerade, monkeypatch):
    class Ergebnis:
        status, x, message = 1, None, "Knotengrenze"

    monkeypatch.setattr(U.optimize, "milp", lambda *a, **k: Ergebnis())
    with pytest.raises(U.NichtBewiesen):
        U.ueberdeckung(*gerade, R, 1.0)


# --- Gegner ------------------------------------------------------------------------------------------------------------------------
def test_wilson_streicht_genau_die_acht(gerade):
    x, y = gerade
    assert _positionen(x, np.flatnonzero(~G.wilson_maske(x, y))) == [8]


def test_wilson_mit_wenigen_punkten():
    x = np.array([[0.0, 0.0]])
    assert G.wilson_maske(x, np.array([0])).tolist() == [True]
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert G.wilson_maske(x, np.array([0, 0, 1])).tolist() == [False, False, False]   # k = 2: Mehrheit braucht 2 von 2


def test_pam_auf_der_geraden(gerade):
    x, _ = gerade
    d = U.abstaende(x[:4], x[:4])
    assert G.pam_build(d, 1) == [1]                                # Gleichstand 2 und 3 (Summe 8): kleinerer Platz
    assert sorted(x[:4, 0][G.pam(d, 2)].tolist()) == [2.0, 8.0]    # die falsch beschriftete 8 bekommt einen eigenen Medoid
    assert sorted(G.pam_swap(d, [0, 1])) == [1, 3]                 # Tausch aus schlechtem Start: {1, 2} wird zu {2, 8}
    assert G.pam(d, 9) and sorted(G.pam(d, 9)) == [0, 1, 2, 3]     # k größer als die Klasse: alle Punkte


def test_naechster_prototyp_und_grenzen(gerade):
    # Grenze zwischen A und B je nach Prototyp bei 5, 5,5 oder 6; mit {2, 8} gegen {9} reicht A bis 8,5
    for pa, grenze in ((1, 5.0), (2, 5.5), (3, 6.0)):
        xp, yp = np.array([[float(pa), 0.0], [9.0, 0.0]]), np.array([0, 1])
        links, rechts = np.array([[grenze - 0.01, 0.0]]), np.array([[grenze + 0.01, 0.0]])
        assert G.naechster_prototyp(xp, yp, links)[0] == 0 and G.naechster_prototyp(xp, yp, rechts)[0] == 1
        assert G.naechster_prototyp(xp, yp, np.array([[grenze, 0.0]]))[0] == 0   # gleicher Abstand: kleinerer Listenplatz
    xp, yp = np.array([[2.0, 0.0], [8.0, 0.0], [9.0, 0.0]]), np.array([0, 0, 1])
    assert G.naechster_prototyp(xp, yp, np.array([[8.49, 0.0], [8.51, 0.0]])).tolist() == [0, 1]
    with pytest.raises(ValueError):
        G.naechster_prototyp(np.zeros((0, 2)), np.zeros(0, dtype=int), xp)


def test_knn_von_hand(gerade):
    x, y = gerade
    # Punkt 6: nächste Nachbarn 7 (B, Abstand 1), 8 (A, 2), dann Gleichstand 3 (A) und 9 (B) mit Abstand 3: kleinerer Index (die 3)
    assert G.knn(x, y, np.array([[6.0, 0.0]]), 1)[0] == 1
    assert G.knn(x, y, np.array([[6.0, 0.0]]), 3)[0] == 0
    assert G.knn(x, y, np.array([[6.0, 0.0]]), 99)[0] == 0        # k > n: alle 7 zählen, 4 von 7 sind A


def test_kmeans_ein_mittelwert_und_zwei_haufen():
    p = np.array([[0.0, 0.0], [0.2, 0.0], [5.0, 0.0], [5.2, 0.0]])
    assert np.allclose(G.kmeans(p, 1, SplitMix64(1)), [[2.6, 0.0]])
    zentren = G.kmeans(p, 2, SplitMix64(1))
    assert np.allclose(sorted(zentren[:, 0]), [0.1, 5.1])
    assert np.allclose(G.kmeans(p, 9, SplitMix64(1)), p)           # höchstens k Punkte: die Punkte selbst


def test_medoide_je_klasse_und_leere_klasse(gerade):
    x, y = gerade
    maske = G.wilson_maske(x, y)
    idx, kl = G.medoide_je_klasse(x[maske], y[maske], 1)
    assert _positionen(x[maske], idx) == [2, 9] and kl.tolist() == [0, 1]
    idx, kl = G.medoide_je_klasse(x[:4], y[:4], 2)                # nur Klasse A vorhanden
    assert set(kl.tolist()) == {0} and len(idx) == 2


# --- Kreuzvalidierung ------------------------------------------------------------------------------------------------------------
def test_falten_nach_index():
    assert A.falten(10).tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]


def test_kv_wahl_gleichstand_nach_rang():
    assert A.kv_wahl([3, 1, 1], [0, 5, 2]) == 2                    # zwei mit 1 Fehler, der kleinere Rang gewinnt
    assert A.kv_wahl([1, 1, 2], [2, 2, 0]) == 0                    # gleicher Rang: der erste


def test_kv_auf_zehn_getrennten_punkten():
    x = np.array([[0.1 * i, 0.0] for i in range(5)] + [[10 + 0.1 * i, 0.0] for i in range(5)])
    x = x[[0, 5, 1, 6, 2, 7, 3, 8, 4, 9]]
    y = np.array([0, 1] * 5)
    assert A.kv_knn(x, y, ks=(1, 3)) == 3                          # beide fehlerfrei: das größere k
    r, fehler = A.kv_radius(x, y, 1.0, radien=(0.3, 0.6))
    assert fehler.tolist() == [0, 0] and r == 0.6                  # beide fehlerfrei: der größere Radius
    gemeinsam, paar, matrix = A.kv_medoide(x, y, ks=(1, 2))
    assert matrix[0, 0] == 0 and gemeinsam == 1 and paar == (1, 1)


def test_paar_fehler_stimmt_mit_direktem_einordnen():
    d = erzeuge("standard", 3, train=60, test=200)
    ks = (1, 2, 3)
    tafel = A.medoid_tafel(d.x, d.y, ks)
    m = A.paar_fehler(tafel, d.xt, d.yt, ks)
    for i, k0 in enumerate(ks):
        for j, k1 in enumerate(ks):
            idx, kl = G.medoide_je_klasse(d.x, d.y, (k0, k1))
            assert m[i, j] == int((G.naechster_prototyp(d.x[idx], kl, d.xt) != d.yt).sum())


def test_medoid_tafel_gleich_pam():
    d = erzeuge("k66", 5, train=80, test=5)
    tafel = A.medoid_tafel(d.x, d.y, (1, 3, 6))
    for klasse in (0, 1):
        p = d.x[d.y == klasse]
        for k in (1, 3, 6):
            assert np.allclose(tafel[klasse][k], p[G.pam(U.abstaende(p, p), k)])


# --- Datenerzeuger ----------------------------------------------------------------------------------------------------------------
def test_gleicher_seed_gleiche_punkte():
    a, b = erzeuge("standard", 11, train=20, test=10), erzeuge("standard", 11, train=20, test=10)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.yt, b.yt)
    assert not np.array_equal(a.x, erzeuge("standard", 12, train=20, test=10).x)
    assert zufallsstrom("k11", 7).state == 10_000 * C.WELT_NUMMER["k11"] + 7


def test_erzeuger_gegen_handrechnung_fuer_drei_punkte():
    """Zentren (Klasse 0, dann 1; je Klumpen x, y), dann je Punkt Klasse, Klumpen, zwei Normalzahlen, Labelziehung."""
    rng = SplitMix64(10_000 * C.WELT_NUMMER["standard"] + 4)
    zentren = [[(rng.random(), rng.random()) for _ in range(3)] for _ in range(2)]
    erwartet = []
    for _ in range(3):
        klasse = rng.below(2)
        mitte = zentren[klasse][rng.below(3)]
        x1 = mitte[0] + 0.08 * rng.normal()
        x2 = mitte[1] + 0.08 * rng.normal()
        label = 1 - klasse if rng.random() < 0.1 else klasse
        erwartet.append((x1, x2, label))
    d = erzeuge("standard", 4, train=3, test=0)
    assert d.x.tolist() == [[a, b] for a, b, _ in erwartet] and d.y.tolist() == [k for _, _, k in erwartet]


def test_ringwelt_von_hand():
    import math

    rng = SplitMix64(10_000 * C.WELT_NUMMER["ring"] + 2)
    mitte = (0.3 + 0.4 * rng.random(), 0.3 + 0.4 * rng.random())
    klasse = rng.below(2)
    w = 2.0 * math.pi * rng.random()
    radius = 0.32 if klasse else 0.0
    streu = 0.06 if klasse else 0.12
    x1 = mitte[0] + radius * exact_cos(w) + streu * rng.normal()
    x2 = mitte[1] + radius * exact_cos(w - math.pi / 2) + streu * rng.normal()
    label = 1 - klasse if rng.random() < 0.1 else klasse
    d = erzeuge("ring", 2, train=1, test=0)
    assert d.x.tolist() == [[x1, x2]] and d.y.tolist() == [label]


def test_welten_haben_die_beschriebenen_groessen():
    for welt, spec in C.WELTEN.items():
        d = erzeuge(welt, 0, test=1)
        assert len(d.x) == spec["train"] and set(d.y.tolist()) <= {0, 1}
    ohne = erzeuge("ohne_rauschen", 1)
    assert len(ohne.xt) == C.N_TEST == 2000


# --- Statistik ---------------------------------------------------------------------------------------------------------------------
def test_gepaarte_kennzahlen_von_hand():
    p = S.paare([1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0])
    assert p.mittel == pytest.approx(0.5)
    halb = 1.96 * np.std([-1, 0, 1, 2], ddof=1) / 2
    assert (p.lo, p.hi) == pytest.approx((0.5 - halb, 0.5 + halb))
    assert (p.besser, p.schlechter, p.gleich) == (1, 2, 1) and not p.ohne_null
    assert S.paare([1.0, 1.0], [3.0, 3.0]).ohne_null


def test_zufallsprototypen_gleich_viele_je_klasse(gerade):
    _, y = gerade
    idx = S.zufallsprototypen(y, (2, 1), SplitMix64(5))
    assert len(set(idx.tolist())) == 3 and (y[idx] == [0, 0, 1]).all()
    assert sorted(S.zufallsprototypen(y, (9, 9), SplitMix64(5)).tolist()) == list(range(7))


# --- Randfälle -----------------------------------------------------------------------------------------------------------------------
def test_leere_klasse():
    x = np.array([[0.0, 0.0], [0.1, 0.0]])
    loesung = U.ueberdeckung(x, np.array([0, 0]), 0.5, 1.0)
    assert loesung.klassen[1] is None and loesung.je_klasse() == (1, 0) and U.check_feasible(loesung, np.array([0, 0]))


def test_doppelte_punkte_und_radius_null():
    x = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [3.0, 3.0]])
    y = np.array([0, 0, 0, 1])
    hart = U.ueberdeckung(x, y, 0.0, 1.0, deckpflicht=True)
    assert hart.je_klasse() == (2, 1)                              # die Doppelten brauchen nur einen Prototyp
    weich = U.ueberdeckung(x, y, 0.0, 1.0)
    assert weich.kosten <= hart.kosten
    assert weich.klassen[0].wahl.tolist() == [0]                   # der Doppelpunkt deckt zwei: Prototyp statt zweimal offen


def test_ganz_bereinigte_klasse_hat_keine_medoide():
    x = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.15, 0.01]])
    y = np.array([0, 0, 0, 0, 1])
    maske = G.wilson_maske(x, y)
    assert not maske[4]
    idx, kl = G.medoide_je_klasse(x[maske], y[maske], 3)
    assert set(kl.tolist()) == {0}
    assert A.paar_fehler(A.medoid_tafel(x[maske], y[maske], (1,)), x, y, (1,))[0, 0] == 1
