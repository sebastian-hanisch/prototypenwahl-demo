"""Einstellung je Instanz selbst wählen (Kreuzvalidierung auf den Trainingspunkten) und gleich gute Lösungen ziehen."""

import numpy as np

import ptw_constants as C
import ptw_gegner as G
import ptw_ueberdeckung as U
from ptw_rng import SplitMix64


def falten(n: int, anzahl: int = C.FALTEN) -> np.ndarray:
    """Falte je Trainingspunkt nach dem Index modulo der Faltenzahl (die Punkte sind unabhängig gezogen)."""
    return np.arange(n) % anzahl


def kv_wahl(fehler, rang) -> int:
    """Kandidat mit den wenigsten Validierungsfehlern; bei Gleichstand der mit dem kleinsten Rang (Rang: je kleiner, desto weniger Prototypen)."""
    fehler = np.asarray(fehler)
    kandidaten = np.flatnonzero(fehler == fehler.min())
    return int(min(kandidaten, key=lambda i: (rang[i], i)))


def kv_radius(x, y, lam: float, radien=C.RADIEN) -> tuple[float, np.ndarray]:
    """Radius der Überdeckung per Kreuzvalidierung; bei Gleichstand der größere Radius (in der Regel weniger Prototypen)."""
    falt = falten(len(x))
    fehler = np.zeros(len(radien), dtype=int)
    for f in range(C.FALTEN):
        tr, va = falt != f, falt == f
        for i, r in enumerate(radien):
            p = U.ueberdeckung(x[tr], y[tr], r, lam).prototypen
            fehler[i] += int((G.naechster_prototyp(x[tr][p], y[tr][p], x[va]) != y[va]).sum())
    return radien[kv_wahl(fehler, [-r for r in radien])], fehler


def medoid_tafel(x, y, ks=C.KS) -> list:
    """Je Klasse und k die Medoid-Koordinaten. BUILD läuft einmal bis zum größten k (jedes kleinere k ist dessen Anfang), SWAP je k."""
    tafel = []
    for klasse in (0, 1):
        p = x[y == klasse]
        if not len(p):
            tafel.append({k: np.zeros((0, 2)) for k in ks})
            continue
        d = U.abstaende(p, p)
        start = G.pam_build(d, max(ks))
        tafel.append({k: p[G.pam_swap(d, start[: min(k, len(p))])] for k in ks})
    return tafel


def paar_fehler(tafel, xt, yt, ks=C.KS) -> np.ndarray:
    """Fehlerzahl für jedes (k0, k1) als Matrix len(ks) x len(ks); bei gleichem Abstand gewinnt Klasse 0 (steht zuerst in der Liste)."""
    naechst = []
    for klasse in (0, 1):
        spalten = [G.quadratabstaende(xt, tafel[klasse][k]).min(axis=1) if len(tafel[klasse][k]) else np.full(len(xt), np.inf) for k in ks]
        naechst.append(np.array(spalten))
    klasse1 = naechst[1][None, :, :] < naechst[0][:, None, :]
    return (klasse1 != yt.astype(bool)[None, None, :]).sum(axis=2)


def bereinigte_tafel(x, y, ks=C.KS) -> list:
    bleibt = G.wilson_maske(x, y)
    return medoid_tafel(x[bleibt], y[bleibt], ks)


def kv_medoide(x, y, ks=C.KS) -> tuple[int, tuple[int, int], np.ndarray]:
    """Zahl der Medoide nach Bereinigung per Kreuzvalidierung: (gemeinsames k, Paar (k0, k1), Fehlermatrix).

    In jeder Falte wird nur der Trainingsteil bereinigt. Gleichstand: kleineres k bzw. kleinere Summe k0 + k1 (dann das kleinere k0)."""
    falt = falten(len(x))
    summe = np.zeros((len(ks), len(ks)), dtype=int)
    for f in range(C.FALTEN):
        tr, va = falt != f, falt == f
        summe += paar_fehler(bereinigte_tafel(x[tr], y[tr], ks), x[va], y[va], ks)
    gemeinsam = ks[kv_wahl(np.diag(summe), list(ks))]
    paare = [(i, j) for i in range(len(ks)) for j in range(len(ks))]
    wahl = kv_wahl([summe[i, j] for i, j in paare], [(ks[i] + ks[j], ks[i]) for i, j in paare])
    i, j = paare[wahl]
    return gemeinsam, (ks[i], ks[j]), summe


def kv_knn(x, y, ks=C.KNN) -> int:
    """k von k-NN per Kreuzvalidierung; bei Gleichstand das größere k (glattere Grenze)."""
    falt = falten(len(x))
    fehler = np.zeros(len(ks), dtype=int)
    for f in range(C.FALTEN):
        tr, va = falt != f, falt == f
        ordnung = G.nachbarordnung(x[tr], x[va])
        for i, k in enumerate(ks):
            fehler[i] += int((G.knn_aus_ordnung(y[tr], ordnung, k) != y[va]).sum())
    return ks[kv_wahl(fehler, [-k for k in ks])]


def ziehungs_seed(welt: str, seed: int, ziehseed: int, nummer: int) -> int:
    """Fester Zufalls-Seed je Ziehung einer gleich guten Lösung."""
    return 1_000_000_000 * (C.WELT_NUMMER[welt] + 1) + 1_000_000 * seed + 1000 * ziehseed + nummer


def alternativen(x, y, r: float, lam: float, grund: str, welt: str, seed: int, ziehseed: int, anzahl) -> list:
    """Überdeckungen mit denselben Kosten und derselben Prototypenzahl wie die zentralste, über zufällige Zweitziele.

    `anzahl` ist eine Zahl (Ziehungen 0 bis anzahl - 1) oder eine Folge von Ziehungsnummern. Nicht gleichverteilt über alle gleich guten
    Lösungen. Stufe 1 wird je Klasse einmal gelöst."""
    modelle, stufe1 = [], []
    for klasse in (0, 1):
        if not (y == klasse).any():
            modelle.append(None)
            stufe1.append(None)
            continue
        modell = U.klassenmodell(x, y, klasse, r, lam, grund)
        modelle.append(modell)
        stufe1.append(U.loese_stufe1(modell))
    ergebnis = []
    for nummer in (range(anzahl) if isinstance(anzahl, int) else anzahl):
        rng = SplitMix64(ziehungs_seed(welt, seed, ziehseed, nummer))
        teile = []
        for modell, s1 in zip(modelle, stufe1):
            if modell is None:
                teile.append(None)
                continue
            wahl = U.loese_stufe2(modell, s1[0], s1[1], U.zufallsgewichte(rng, modell.m))
            teile.append(U._fertig(modell, wahl))
        ergebnis.append(U.Ueberdeckung(tuple(teile), r, lam, grund, False, "exakt"))
    return ergebnis
