"""Erfundene Daten: zwei Klassen in der Ebene. Zufall nur aus SplitMix64 (gleiche Folgen auf jeder Plattform).

Je Instanz gibt es einen Datensatz aus Trainings- und Testpunkten. Eine „Welt“ ist die Bauart des Erzeugers (Zahl der Klumpen je Klasse, Anteil
vertauschter Klassenlabels, Zahl der Trainingspunkte, oder die Ring-Form). Zugreihenfolge: zuerst die Klumpenzentren (Klasse 0, dann Klasse 1, je
Klumpen x und y; in der Ring-Welt stattdessen die Ringmitte), dann alle Trainingspunkte, dann alle Testpunkte; je Punkt Klasse, Lage und zuletzt eine
Ziehung, die entscheidet, ob das Label vertauscht wird."""

import math
from dataclasses import dataclass

import numpy as np

import ptw_constants as C
from ptw_rng import SplitMix64, exact_cos


@dataclass(frozen=True)
class Datensatz:
    x: np.ndarray       # Trainingspunkte, Form (n, 2)
    y: np.ndarray       # Label der Trainingspunkte (0 oder 1)
    xt: np.ndarray      # Testpunkte
    yt: np.ndarray      # Label der Testpunkte
    welt: str
    seed: int


def zufallsstrom(welt: str, seed: int) -> SplitMix64:
    """Ein eigener Strom je Welt und Zufalls-Seed der Instanz: 10 000 mal Weltnummer plus Seed."""
    return SplitMix64(10_000 * C.WELT_NUMMER[welt] + seed)


def zieh_zentren(rng: SplitMix64, klumpen: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Klumpenzentren gleichverteilt im Einheitsquadrat: erst alle der Klasse 0, dann alle der Klasse 1."""
    return tuple(np.array([[rng.random(), rng.random()] for _ in range(anzahl)]) for anzahl in klumpen)


def zieh_ringmitte(rng: SplitMix64) -> tuple[float, float]:
    """Mitte der Ring-Welt, so gewählt, dass der Ring weitgehend im Einheitsquadrat liegt."""
    return 0.3 + 0.4 * rng.random(), 0.3 + 0.4 * rng.random()


def zieh_punkt_gauss(rng: SplitMix64, zentren, rauschen: float) -> tuple[float, float, int]:
    """Ein Punkt: Klasse, Klumpen der Klasse, Lage (Gauß-Streuung um das Zentrum), dann die Ziehung für das vertauschte Label."""
    klasse = rng.below(2)
    mitte = zentren[klasse][rng.below(len(zentren[klasse]))]
    a = mitte[0] + C.SIGMA * rng.normal()
    b = mitte[1] + C.SIGMA * rng.normal()
    label = 1 - klasse if rng.random() < rauschen else klasse
    return a, b, label


def zieh_punkt_ring(rng: SplitMix64, mitte, rauschen: float) -> tuple[float, float, int]:
    """Ring-Welt: Klasse 1 liegt auf einem Ring (Radius 0,32), Klasse 0 als Klumpen in der Mitte (Radius 0), je mit Gauß-Streuung."""
    klasse = rng.below(2)
    winkel = 2.0 * math.pi * rng.random()
    radius = C.RING_RADIUS if klasse == 1 else 0.0
    streu = C.RING_SIGMA[klasse]
    a = mitte[0] + radius * exact_cos(winkel) + streu * rng.normal()
    b = mitte[1] + radius * exact_cos(winkel - math.pi / 2.0) + streu * rng.normal()
    label = 1 - klasse if rng.random() < rauschen else klasse
    return a, b, label


def _als_felder(punkte):
    feld = np.array([(a, b) for a, b, _ in punkte], dtype=float).reshape(-1, 2)
    return feld, np.array([k for _, _, k in punkte], dtype=int)


def erzeuge(welt: str, seed: int, train: int | None = None, test: int = C.N_TEST) -> Datensatz:
    """Deterministisch aus (Welt, Zufalls-Seed). `train` und `test` dürfen für kleine Prüfungen abweichen."""
    spec = C.WELTEN[welt]
    n_train = spec["train"] if train is None else train
    rng = zufallsstrom(welt, seed)
    if spec["ring"]:
        mitte = zieh_ringmitte(rng)
        zug = lambda: zieh_punkt_ring(rng, mitte, spec["rauschen"])  # noqa: E731
    else:
        zentren = zieh_zentren(rng, spec["klumpen"])
        zug = lambda: zieh_punkt_gauss(rng, zentren, spec["rauschen"])  # noqa: E731
    x, y = _als_felder([zug() for _ in range(n_train)])
    xt, yt = _als_felder([zug() for _ in range(test)])
    return Datensatz(x, y, xt, yt, welt, seed)
