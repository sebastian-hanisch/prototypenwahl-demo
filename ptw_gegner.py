"""Gegner mit und ohne dieselbe Grundidee: Wilson-Bereinigung, k-Medoids (PAM), k-Means, k-NN. Eigene schlichte Fassungen (kein scikit-learn).

Gleichstände sind festgelegt: nächster Prototyp = kleinster Listenplatz; Nachbarn nach Abstand, dann Index; PAM nimmt jeweils den kleinsten Index."""

import numpy as np

import ptw_constants as C
from ptw_rng import SplitMix64
from ptw_ueberdeckung import abstaende


def quadratabstaende(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)


def naechster_prototyp(xp: np.ndarray, yp: np.ndarray, xt: np.ndarray) -> np.ndarray:
    """Klasse des nächsten Prototyps je Testpunkt; bei gleichem Abstand gewinnt der kleinere Listenplatz."""
    if len(yp) == 0:
        raise ValueError("ohne Prototypen lässt sich nichts einordnen")
    return yp[quadratabstaende(xt, xp).argmin(axis=1)]


def fehler_prozent(vorhersage: np.ndarray, yt: np.ndarray) -> float:
    """Testfehler in Prozent der Testpunkte."""
    return 100.0 * float((vorhersage != yt).sum()) / len(yt)


def wilson_maske(x: np.ndarray, y: np.ndarray, nachbarn: int = C.WILSON_NACHBARN) -> np.ndarray:
    """Bleibt-Maske nach Wilson: Ein Punkt bleibt, wenn die Mehrheit seiner nächsten Nachbarn (ohne ihn selbst) sein Label hat."""
    n = len(y)
    k = min(nachbarn, n - 1)
    if k <= 0:
        return np.ones(n, dtype=bool)
    d = quadratabstaende(x, x)
    np.fill_diagonal(d, np.inf)
    nah = np.argsort(d, axis=1, kind="stable")[:, :k]
    return 2 * (y[nah] == y[:, None]).sum(axis=1) > k


def pam_build(d: np.ndarray, k: int) -> list[int]:
    """BUILD: erster Medoid mit kleinster Abstandssumme, danach je Schritt der Punkt mit der größten Senkung. `d` = Abstandsmatrix."""
    n = len(d)
    if n == 0 or k <= 0:
        return []
    med = [int(d.sum(axis=1).argmin())]
    while len(med) < min(k, n):
        jetzt = d[:, med].min(axis=1)
        wert = np.minimum(jetzt[:, None], d).sum(axis=0)
        wert[med] = np.inf
        med.append(int(wert.argmin()))
    return med


def pam_swap(d: np.ndarray, med: list[int]) -> list[int]:
    """SWAP: immer den besten Tausch (Medoid gegen Nichtmedoid) ausführen, bis keiner die Abstandssumme mehr senkt."""
    med = list(med)
    n = len(d)
    if not med or len(med) >= n:
        return med
    while True:
        wert_jetzt = d[:, med].min(axis=1).sum()
        bester = (wert_jetzt - 1e-12, None, None)
        for platz in range(len(med)):
            rest = med[:platz] + med[platz + 1:]
            ohne = d[:, rest].min(axis=1) if rest else np.full(n, np.inf)
            wert = np.minimum(ohne[:, None], d).sum(axis=0)
            wert[med] = np.inf
            j = int(wert.argmin())
            if wert[j] < bester[0]:
                bester = (wert[j], platz, j)
        if bester[1] is None:
            return med
        med[bester[1]] = bester[2]


def pam(d: np.ndarray, k: int) -> list[int]:
    return pam_swap(d, pam_build(d, k))


def kzahl(k, klasse: int) -> int:
    """k darf eine Zahl (für beide Klassen gleich) oder ein Paar (k0, k1) sein."""
    return int(k[klasse]) if isinstance(k, (tuple, list)) else int(k)


def medoide_je_klasse(x: np.ndarray, y: np.ndarray, k) -> tuple[np.ndarray, np.ndarray]:
    """k-Medoids je Klasse. Rückgabe: (Indizes der Prototypen, ihre Klassen). Eine Klasse mit weniger Punkten als k gibt alle ihre Punkte."""
    idx, kl = [], []
    for klasse in (0, 1):
        eigen = np.flatnonzero(y == klasse)
        if not len(eigen):
            continue
        med = pam(abstaende(x[eigen], x[eigen]), kzahl(k, klasse))
        idx += list(eigen[med])
        kl += [klasse] * len(med)
    return np.array(idx, dtype=int), np.array(kl, dtype=int)


def kmeans_start(p: np.ndarray, k: int, rng: SplitMix64) -> np.ndarray:
    """Start nach k-means++: erster Mittelpunkt gleichverteilt, die weiteren mit Wahrscheinlichkeit proportional zum quadrierten Abstand."""
    z = [p[rng.below(len(p))]]
    while len(z) < k:
        d = quadratabstaende(p, np.array(z)).min(axis=1)
        gesamt = float(d.sum())
        if gesamt <= 0:
            z.append(p[rng.below(len(p))])
            continue
        u = rng.random() * gesamt
        z.append(p[min(int(np.searchsorted(np.cumsum(d), u, side="right")), len(p) - 1)])
    return np.array(z)


def kmeans_lloyd(p: np.ndarray, z: np.ndarray, schritte: int = C.KMEANS_SCHRITTE) -> tuple[np.ndarray, float]:
    """Lloyd-Schritte bis die Zuordnung gleich bleibt; ein leerer Mittelpunkt bleibt stehen. Rückgabe: Mittelpunkte, Summe der Abstandsquadrate."""
    z = z.copy()
    zuordnung = None
    for _ in range(schritte):
        neu = quadratabstaende(p, z).argmin(axis=1)
        if zuordnung is not None and np.array_equal(neu, zuordnung):
            break
        zuordnung = neu
        for j in range(len(z)):
            if (zuordnung == j).any():
                z[j] = p[zuordnung == j].mean(axis=0)
    return z, float(quadratabstaende(p, z).min(axis=1).sum())


def kmeans(p: np.ndarray, k: int, rng: SplitMix64, starts: int = C.KMEANS_STARTS) -> np.ndarray:
    """Bestes von mehreren Starts (kleinste Summe der Abstandsquadrate); bei höchstens k Punkten sind die Punkte selbst die Mittelpunkte."""
    if len(p) <= k:
        return p.copy()
    beste, wert = None, np.inf
    for _ in range(starts):
        z, w = kmeans_lloyd(p, kmeans_start(p, k, rng))
        if w < wert:
            beste, wert = z, w
    return beste


def mittelwerte_je_klasse(x: np.ndarray, y: np.ndarray, k, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """k-Means je Klasse: (Mittelpunkte, ihre Klassen). Mittelpunkte sind keine Trainingspunkte. Der Zufallsstrom hängt an Seed, k und Klasse."""
    punkte, kl = [], []
    for klasse in (0, 1):
        p = x[y == klasse]
        if not len(p):
            continue
        k_kl = kzahl(k, klasse)
        z = kmeans(p, k_kl, SplitMix64(C.KMEANS_SEEDBASIS + 1000 * seed + 10 * k_kl + klasse))
        punkte.append(z)
        kl += [klasse] * len(z)
    return np.vstack(punkte), np.array(kl, dtype=int)


def nachbarordnung(x: np.ndarray, xt: np.ndarray) -> np.ndarray:
    """Je Testpunkt die Trainingsindizes nach Abstand (stabil: bei gleichem Abstand kleinerer Index zuerst)."""
    return np.argsort(quadratabstaende(xt, x), axis=1, kind="stable")


def knn_aus_ordnung(y: np.ndarray, ordnung: np.ndarray, k: int) -> np.ndarray:
    """Mehrheit der k nächsten Nachbarn; ist k größer als die Menge, zählen alle. Bei gleich vielen Stimmen gilt Klasse 0."""
    k = min(k, len(y))
    return (2 * y[ordnung[:, :k]].sum(axis=1) > k).astype(int)


def knn(x: np.ndarray, y: np.ndarray, xt: np.ndarray, k: int) -> np.ndarray:
    return knn_aus_ordnung(y, nachbarordnung(x, xt), k)
