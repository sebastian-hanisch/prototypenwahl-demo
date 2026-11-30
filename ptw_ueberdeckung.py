"""Prototypenwahl als Mengenüberdeckung, je Klasse ein eigenes ganzzahliges Programm (eigene schlichte Fassung nach der Idee von Bien und Tibshirani).

Kandidat ist jeder Trainingspunkt der Klasse; er deckt die eigenen Punkte im Radius r. Ein Prototyp kostet die Grundkosten (1 oder 1/n) plus die Strafe
lambda je fremdem Punkt in seinem Radius. Ein eigener Punkt darf für Kosten 1 offen bleiben (bei Deckpflicht nicht). Zweites Ziel, in dieser
Reihenfolge: (1) kleinste Kosten, (2) wenigste Prototypen, (3) kleinste Summe der Abstände von jedem Prototyp zu den eigenen Punkten, die er deckt
(„zentralste“). Alle Kosten werden als ganze Zahlen in der Einheit 1/2 (bei Grundkosten 1/n: 1/(2n)) gerechnet, damit Gleichheit exakt ist.

Klassifiziert wird mit dem nächsten Prototyp (siehe ptw_gegner.naechster_prototyp)."""

from dataclasses import dataclass

import numpy as np
from scipy import optimize, sparse

import ptw_constants as C
from ptw_rng import SplitMix64


class NichtBewiesen(RuntimeError):
    """HiGHS hat das Programm im Knotenbudget nicht bewiesen gelöst; die Lösung wird dann nicht als Optimum ausgegeben."""


def abstaende(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euklidische Abstände zwischen allen Zeilen von a und b."""
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))


def deckmatrix(d_eigen: np.ndarray, r: float) -> np.ndarray:
    """deckmatrix[i, j] ist wahr, wenn Kandidat j den eigenen Punkt i im Radius r (einschließlich Rand) deckt."""
    return d_eigen <= r


def fremde_je_kandidat(d_fremd: np.ndarray, r: float) -> np.ndarray:
    """Zahl der fremden Punkte im Radius je Kandidat; d_fremd hat die Form (Kandidaten, fremde Punkte)."""
    return (d_fremd <= r).sum(axis=1)


def kosten(fremde: np.ndarray, lam: float, n_gesamt: int, grund: str) -> tuple[np.ndarray, int, int]:
    """Kosten als ganze Zahlen: (Kosten je Prototyp, Kosten je offenem Punkt, Einheit). Wahre Kosten = ganze Zahl / Einheit.

    Grundkosten „1“: Einheit 2, Prototyp 2 + 2 lambda je fremdem Punkt, offener Punkt 2.
    Grundkosten „1/n“ (n = Zahl aller Trainingspunkte): Einheit 2n, Prototyp 2 + 2 lambda n je fremdem Punkt, offener Punkt 2n."""
    zwei_lam = int(round(2 * lam))
    assert abs(2 * lam - zwei_lam) < 1e-9, "lambda muss ein Vielfaches von 0,5 sein"
    if grund == "1":
        return 2 + zwei_lam * fremde.astype(np.int64), 2, 2
    return 2 + zwei_lam * n_gesamt * fremde.astype(np.int64), 2 * n_gesamt, 2 * n_gesamt


@dataclass(frozen=True)
class Klassenmodell:
    """Eine Klasse als Mengenüberdeckung. Indizes `eigen` zeigen in die Trainingsmenge."""

    eigen: np.ndarray
    deckt: np.ndarray          # bool, (eigene Punkte, Kandidaten)
    d_eigen: np.ndarray        # Abstände der eigenen Punkte untereinander
    kosten: np.ndarray         # ganzzahlig je Kandidat (Einheit siehe `einheit`)
    offen_kosten: int
    einheit: int
    summe: np.ndarray          # je Kandidat: Summe der Abstände zu den gedeckten eigenen Punkten
    fremde: np.ndarray
    grund: str

    @property
    def m(self) -> int:
        return len(self.eigen)


def klassenmodell(x: np.ndarray, y: np.ndarray, klasse: int, r: float, lam: float, grund: str = "1") -> Klassenmodell:
    eigen = np.flatnonzero(y == klasse)
    d_eigen = abstaende(x[eigen], x[eigen])
    d_fremd = abstaende(x[eigen], x[y != klasse])
    deckt = deckmatrix(d_eigen, r)
    fremde = fremde_je_kandidat(d_fremd, r)
    k, offen, einheit = kosten(fremde, lam, len(x), grund)
    summe = np.where(deckt, d_eigen, 0.0).sum(axis=0)
    return Klassenmodell(eigen, deckt, d_eigen, k, offen, einheit, summe, fremde, grund)


def add_deckung(modell: Klassenmodell, deckpflicht: bool):
    """Nebenbedingung je eigenem Punkt: mindestens ein deckender Prototyp oder die Auslass-Spalte.

    Spalten: m Prototypen, dann m Auslass-Spalten. Bei Deckpflicht sind die Auslass-Spalten auf 0 begrenzt."""
    m = modell.m
    a = sparse.hstack([sparse.csr_matrix(modell.deckt.astype(float)), sparse.identity(m)])
    schranken = optimize.Bounds(0.0, np.concatenate([np.ones(m), np.zeros(m) if deckpflicht else np.ones(m)]))
    return optimize.LinearConstraint(a, lb=1), schranken


def _milp(ziel, nebenbedingungen, schranken):
    res = optimize.milp(ziel, constraints=nebenbedingungen, integrality=np.ones(len(ziel)), bounds=schranken,
                        options={"mip_rel_gap": 0.0, "node_limit": C.KNOTENBUDGET})
    if res.status != 0 or res.x is None:
        raise NichtBewiesen(f"HiGHS: Status {res.status} ({res.message})")
    return res.x > 0.5


def kostenvektor(modell: Klassenmodell) -> np.ndarray:
    return np.concatenate([modell.kosten, np.full(modell.m, modell.offen_kosten, dtype=np.int64)])


def anzahlvektor(modell: Klassenmodell) -> np.ndarray:
    return np.concatenate([np.ones(modell.m), np.zeros(modell.m)])


def loese_stufe1(modell: Klassenmodell, deckpflicht: bool = False) -> tuple[int, int]:
    """Stufe 1: kleinste Kosten, danach wenigste Prototypen (ein zusammengesetztes ganzzahliges Ziel).

    Bei Grundkosten 1/n steckt die Anzahl schon in den Kosten (Rest modulo n), deshalb entfällt dort der Zusatz. Rückgabe: (Kosten, Anzahl)."""
    c, anz = kostenvektor(modell), anzahlvektor(modell)
    deckung, schranken = add_deckung(modell, deckpflicht)
    gewicht = modell.m + 1 if modell.grund == "1" else 1
    zusatz = anz if modell.grund == "1" else 0.0
    wahl = _milp(gewicht * c.astype(float) + zusatz, [deckung], schranken)
    return int(c[wahl].sum()), int(anz[wahl].sum())


def ziel_zentralste(modell: Klassenmodell) -> np.ndarray:
    """Zweites Ziel: Abstandssumme (mal 1e6); ein kleiner Zusatz je Listenplatz legt exakte Gleichstände fest (kleinere Plätze zuerst)."""
    rang = (np.arange(1, modell.m + 1) / (modell.m + 1)) ** 2
    return modell.summe * 1e6 + 0.1 * rang


def zufallsgewichte(rng: SplitMix64, m: int) -> np.ndarray:
    """Gewichte für eine zufällige andere Lösung gleicher Kosten und Anzahl (eine Ziehung je Kandidat)."""
    return np.array([rng.random() for _ in range(m)])


def loese_stufe2(modell: Klassenmodell, kosten_opt: int, anzahl_opt: int, zweitziel: np.ndarray, deckpflicht: bool = False) -> np.ndarray:
    """Stufe 2: unter allen Lösungen mit den Kosten und der Anzahl aus Stufe 1 die mit dem kleinsten Zweitziel (je Kandidat). Rückgabe: Kandidatenplätze."""
    c, anz = kostenvektor(modell), anzahlvektor(modell)
    deckung, schranken = add_deckung(modell, deckpflicht)
    fest = [deckung, optimize.LinearConstraint(c[None, :].astype(float), ub=kosten_opt + 0.5),
            optimize.LinearConstraint(anz[None, :], ub=anzahl_opt + 0.5)]
    wahl = _milp(np.concatenate([zweitziel, np.zeros(modell.m)]), fest, schranken)
    return np.flatnonzero(wahl[: modell.m])


def gierig_schritt(modell: Klassenmodell, offen: np.ndarray) -> int | None:
    """Ein gieriger Schritt: kleinste Kosten je neu gedecktem Punkt; Gleichstand: zentralste, dann kleinster Platz.

    Ist das Auslassen (Verhältnis „offene Kosten je Punkt“) mindestens gleich gut, endet das Verfahren (None)."""
    neu = modell.deckt[offen].sum(axis=0)
    q = np.where(neu > 0, modell.kosten / np.maximum(neu, 1), np.inf)
    if q.min() >= modell.offen_kosten - 1e-9:
        return None
    kand = np.flatnonzero(q <= q.min() + 1e-9)
    return int(kand[np.argmin(modell.summe[kand])])


def streiche_ueberfluessige(modell: Klassenmodell, wahl: list[int]) -> list[int]:
    """Nachbesserung: teuerste zuerst streichen, wenn die allein von ihm gedeckten Punkte offen zu lassen nicht teurer ist (bei Gleichstand: weniger Prototypen)."""
    wahl = list(wahl)
    zahl = modell.deckt[:, wahl].sum(axis=1) if wahl else np.zeros(modell.m, dtype=int)
    for j in sorted(wahl, key=lambda j: (-int(modell.kosten[j]), j)):
        allein = int((modell.deckt[:, j] & (zahl == 1)).sum())
        if allein * modell.offen_kosten <= modell.kosten[j]:
            wahl.remove(j)
            zahl = zahl - modell.deckt[:, j]
    return sorted(wahl)


def loese_gierig(modell: Klassenmodell) -> np.ndarray:
    offen = np.ones(modell.m, dtype=bool)
    wahl: list[int] = []
    while offen.any():
        j = gierig_schritt(modell, offen)
        if j is None:
            break
        wahl.append(j)
        offen &= ~modell.deckt[:, j]
    return np.array(streiche_ueberfluessige(modell, wahl), dtype=int)


def medoid_ersatz(d_eigen: np.ndarray) -> int:
    """Hat eine Klasse keinen Prototyp, bekommt sie ihren Medoid: den eigenen Punkt mit der kleinsten Abstandssumme (bei Gleichstand der erste)."""
    return int(d_eigen.sum(axis=1).argmin())


def loesungswert(modell: Klassenmodell, wahl) -> dict:
    """Unabhängige Bewertung einer Auswahl nach der Definition: Kosten (ganzzahlig), Anzahl, offene Punkte, Fremde und Abstandssumme."""
    wahl = [int(j) for j in wahl]
    offen = int((~modell.deckt[:, wahl].any(axis=1)).sum()) if wahl else modell.m
    return {
        "kosten": int(sum(int(modell.kosten[j]) for j in wahl)) + offen * modell.offen_kosten,
        "anzahl": len(wahl),
        "offen": offen,
        "fremde": int(sum(int(modell.fremde[j]) for j in wahl)),
        "summe": float(sum(modell.summe[j] for j in wahl)),
    }


@dataclass(frozen=True)
class Klassenloesung:
    modell: Klassenmodell
    wahl: np.ndarray          # Kandidatenplätze laut Optimierung bzw. gierig (ohne Medoid-Ersatz)
    medoid: int | None        # Platz des Medoids, falls die Klasse sonst keinen Prototyp hätte
    kosten: float             # wahre Kosten der Auswahl nach dem Modell (ohne Medoid-Ersatz)
    offen: np.ndarray         # bool je eigenem Punkt: von keinem gewählten Prototyp gedeckt

    @property
    def prototypen(self) -> np.ndarray:
        """Indizes in der Trainingsmenge (mit Medoid-Ersatz)."""
        plaetze = self.wahl if self.medoid is None else np.array([self.medoid], dtype=int)
        return self.modell.eigen[plaetze]


@dataclass(frozen=True)
class Ueberdeckung:
    klassen: tuple[Klassenloesung | None, ...]
    r: float
    lam: float
    grund: str
    deckpflicht: bool
    verfahren: str           # „exakt“ oder „gierig“

    @property
    def prototypen(self) -> np.ndarray:
        teile = [k.prototypen for k in self.klassen if k is not None]
        return np.concatenate(teile).astype(int) if teile else np.zeros(0, dtype=int)

    @property
    def kosten(self) -> float:
        return sum(k.kosten for k in self.klassen if k is not None)

    def je_klasse(self) -> tuple[int, int]:
        return tuple(0 if k is None else len(k.prototypen) for k in self.klassen)

    @property
    def offene_punkte(self) -> np.ndarray:
        """Trainingsindizes, die von keinem Prototyp ihrer Klasse gedeckt werden (laut Modell)."""
        teile = [k.modell.eigen[k.offen] for k in self.klassen if k is not None]
        return np.concatenate(teile).astype(int) if teile else np.zeros(0, dtype=int)


def _fertig(modell: Klassenmodell, wahl: np.ndarray) -> Klassenloesung:
    offen = ~modell.deckt[:, wahl].any(axis=1) if len(wahl) else np.ones(modell.m, dtype=bool)
    wert = loesungswert(modell, wahl)["kosten"] / modell.einheit
    medoid = medoid_ersatz(modell.d_eigen) if len(wahl) == 0 else None
    return Klassenloesung(modell, wahl, medoid, wert, offen)


def loese_klasse(modell: Klassenmodell, deckpflicht: bool = False, verfahren: str = "exakt", rng: SplitMix64 | None = None) -> Klassenloesung:
    """Eine Klasse lösen. Mit `rng` wird statt der zentralsten eine zufällige andere Lösung gleicher Kosten und Anzahl geliefert."""
    if verfahren == "gierig":
        assert not deckpflicht and rng is None, "gierig gibt es nur mit Auslassen"
        return _fertig(modell, loese_gierig(modell))
    kosten_opt, anzahl_opt = loese_stufe1(modell, deckpflicht)
    zweit = ziel_zentralste(modell) if rng is None else zufallsgewichte(rng, modell.m)
    return _fertig(modell, loese_stufe2(modell, kosten_opt, anzahl_opt, zweit, deckpflicht))


def ueberdeckung(x, y, r: float, lam: float, grund: str = "1", deckpflicht: bool = False, verfahren: str = "exakt",
                 rng: SplitMix64 | None = None) -> Ueberdeckung:
    """Beide Klassen nacheinander (Klasse 0, dann 1). Eine Klasse ohne Punkte bekommt keinen Eintrag."""
    teile = []
    for klasse in (0, 1):
        if not (y == klasse).any():
            teile.append(None)
            continue
        teile.append(loese_klasse(klassenmodell(x, y, klasse, r, lam, grund), deckpflicht, verfahren, rng))
    return Ueberdeckung(tuple(teile), r, lam, grund, deckpflicht, verfahren)


def check_feasible(loesung: Ueberdeckung, y: np.ndarray) -> bool:
    """Unabhängiger Zulässigkeitsprüfer: Prototypen sind Trainingspunkte ihrer Klasse, ohne Wiederholung; bei Deckpflicht ist kein Punkt offen."""
    for klasse, k in enumerate(loesung.klassen):
        if k is None:
            continue
        p = k.prototypen
        if len(set(p.tolist())) != len(p) or not (y[p] == klasse).all() or len(p) == 0:
            return False
        if loesung.deckpflicht and k.offen.any():
            return False
    return True
