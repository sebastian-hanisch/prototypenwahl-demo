"""Kennzahlen über Messreihen (gepaarte Differenzen) und Zufallsprototypen als Kontrolle."""

from dataclasses import dataclass

import numpy as np

import ptw_constants as C
from ptw_rng import SplitMix64


@dataclass(frozen=True)
class Paarung:
    """Gepaarte Differenz „erstes minus zweites“ über dieselben Instanzen, in Fehlerpunkten."""

    mittel: float
    lo: float
    hi: float
    besser: int       # Instanzen, in denen das erste weniger Fehler hat
    schlechter: int
    gleich: int
    n: int

    @property
    def ohne_null(self) -> bool:
        """Liegt das 95-%-Intervall ganz auf einer Seite der Null?"""
        return self.lo > 0 or self.hi < 0


def paare(erstes, zweites) -> Paarung:
    """Mittel der Differenzen mit 95-%-Intervall (Mittel ± 1,96 Standardfehler) und Zählung besser/schlechter/gleich."""
    d = np.asarray(erstes, dtype=float) - np.asarray(zweites, dtype=float)
    n = len(d)
    mittel = float(d.mean())
    halb = 1.96 * float(d.std(ddof=1)) / np.sqrt(n) if n > 1 else 0.0
    return Paarung(mittel, mittel - halb, mittel + halb, int((d < -1e-9).sum()), int((d > 1e-9).sum()),
                   int((np.abs(d) <= 1e-9).sum()), n)


def zufall_seed(welt: str, seed: int, r: float, deckpflicht: bool, bereinigt: bool) -> int:
    """Fester Zufalls-Seed für die Zufallsprototypen eines Falls."""
    return 3_000_000_000_000 + 100_000_000 * C.WELT_NUMMER[welt] + 10_000 * seed + 10 * int(round(100 * r)) + 2 * int(deckpflicht) + int(bereinigt)


def zufallsprototypen(y: np.ndarray, je_klasse, rng: SplitMix64) -> np.ndarray:
    """Je Klasse so viele verschiedene Trainingspunkte der Klasse zufällig wie vorgegeben (höchstens alle)."""
    wahl = []
    for klasse in (0, 1):
        eigen = list(np.flatnonzero(y == klasse))
        rng.shuffle(eigen)
        wahl += eigen[: je_klasse[klasse]]
    return np.array(wahl, dtype=int)
