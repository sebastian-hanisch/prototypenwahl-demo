"""Auswertung: Kennzahlen einer Instanz, eingefrorene Messreihen (ptw_tabellen.json) und die Verdikte als reine Funktionen (Art, Text)."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import ptw_auswahl as A
import ptw_constants as C
import ptw_gegner as G
import ptw_statistik as S
import ptw_ueberdeckung as U
from ptw_daten import Datensatz, erzeuge
from ptw_rng import SplitMix64

TABELLEN_PFAD = Path(__file__).resolve().parent / "ptw_tabellen.json"


@lru_cache(maxsize=1)
def tabellen() -> dict:
    return json.loads(TABELLEN_PFAD.read_text(encoding="utf-8"))


def abgestimmt(verfahren: str, welt: str = "standard"):
    """Auf den Abstimm-Instanzen gewählte Einstellung (bei der Überdeckung [r, lambda], sonst k bzw. [k0, k1])."""
    return tabellen()["abstimmung"][welt]["wahl"][verfahren]["p"]


def zahl(wert: float, stellen: int = 2) -> str:
    """Deutsche Schreibweise mit Dezimalkomma."""
    return f"{wert:.{stellen}f}".replace(".", ",")


def vz(wert: float, stellen: int = 2) -> str:
    """Mit Vorzeichen (Differenzen); was auf null gerundet wird, steht ohne Vorzeichen."""
    text = f"{wert:+.{stellen}f}".replace(".", ",")
    return text[1:] if float(text.replace(",", ".")) == 0 else text


def intervall(p: S.Paarung) -> str:
    return f"{vz(p.lo)} bis {vz(p.hi)}"


def radius_text(r: float) -> str:
    """Radius mit Dezimalkomma: zwei Stellen, drei nur, wo das Raster sie braucht (0,095)."""
    text = f"{r:.3f}"
    return (text[:-1] if text.endswith("0") else text).replace(".", ",")


def einstellung_text(verfahren: str, p) -> str:
    kern = verfahren[2:] if verfahren.startswith("w_") else verfahren
    if kern.startswith("ue"):
        return f"Radius {radius_text(p[0])}, λ {zahl(p[1], 1)}"
    if verfahren == "w_1nn":
        return "k = 1"
    if isinstance(p, (list, tuple)):
        return f"(k_A, k_B) = ({p[0]}, {p[1]})"
    return f"k = {p}"


# --- Eine Instanz -------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Analyse:
    daten: Datensatz
    loesung: U.Ueberdeckung
    fehler: float
    grundkosten: float          # Summe der Grundkosten der gewählten Prototypen
    strafe: float               # Strafe für fremde Punkte in den Radien
    offen_kosten: float         # Kosten der offen gelassenen eigenen Punkte
    offen: int
    fremde: int
    medoid_ersatz: tuple[bool, bool]
    gewaehlt: tuple[int, int]   # vom Programm gewählte Prototypen je Klasse (ohne Medoid-Ersatz)


def fehler_von(daten: Datensatz, xp, yp) -> float:
    return G.fehler_prozent(G.naechster_prototyp(xp, yp, daten.xt), daten.yt)


def analysiere(welt: str, seed: int, r: float, lam: float, grund: str = "1", daten: Datensatz | None = None) -> Analyse:
    daten = daten or erzeuge(welt, seed)
    loesung = U.ueberdeckung(daten.x, daten.y, r, lam, grund)
    idx = loesung.prototypen
    n = len(daten.y)
    grundkosten = strafe = offen_kosten = 0.0
    offen = fremde = 0
    ersatz, gewaehlt = [False, False], [0, 0]
    for klasse, k in enumerate(loesung.klassen):
        if k is None:
            continue
        anzahl = len(k.wahl)
        grundkosten += anzahl * (1.0 if grund == "1" else 1.0 / n)
        f = int(k.modell.fremde[k.wahl].sum()) if anzahl else 0
        fremde += f
        strafe += lam * f
        offen += int(k.offen.sum())
        offen_kosten += float(k.offen.sum())
        ersatz[klasse] = k.medoid is not None
        gewaehlt[klasse] = anzahl
    return Analyse(daten, loesung, fehler_von(daten, daten.x[idx], daten.y[idx]), grundkosten, strafe, offen_kosten, offen, fremde,
                   tuple(ersatz), tuple(gewaehlt))


def verdict_ergebnis(fehler: float, anzahl: int, welt_name: str, reihe_mittel: float | None) -> tuple[str, str]:
    """Zeile unter dem Hauptbild: diese eine Instanz und, falls vorhanden, die eingefrorene Reihe derselben Einstellung."""
    text = f"Auf dieser einen Instanz (Welt „{welt_name}“, erfundene Daten): **{zahl(fehler)} %** Testfehler mit {anzahl} Prototypen."
    if reihe_mittel is None:
        return "info", text + " Für diese Einstellung gibt es keine Reihe; eine einzelne Instanz entscheidet nichts."
    return "info", text + f" Reihe über 200 andere Instanzen derselben Einstellung: im Mittel {zahl(reihe_mittel)} %."


def reihe_hauptbild(welt: str, r: float, lam: float, grund: str) -> float | None:
    """Mittlerer Testfehler der Reihe, falls Welt und Einstellung genau zu einer eingefrorenen Zeile passen (nur Standardwelt, 200 Instanzen)."""
    if welt != "standard":
        return None
    for name in ("ue", "ue_n_gleich"):
        verfahren_grund = "1/n" if name == "ue_n_gleich" else "1"
        if grund == verfahren_grund and [r, lam] == list(abgestimmt("ue")):
            return float(np.mean(tabellen()["standard"]["b2"][name]["fehler"]))
    if grund == "1/n" and [r, lam] == list(abgestimmt("ue_n")):
        return float(np.mean(tabellen()["standard"]["b2"]["ue_n"]["fehler"]))
    if grund == "1" and lam == abgestimmt("ue")[1] and f"ue|{r}" in tabellen()["standard"]["b3"]:
        return float(np.mean(tabellen()["standard"]["b3"][f"ue|{r}"]["fehler"]))
    return None


def kurve_b3() -> dict:
    """Eingefrorene Kurve (Standardwelt, 200 Instanzen): Fehler und Zahl der Prototypen über den Radius bzw. über k."""
    b3 = tabellen()["standard"]["b3"]
    ue = [(r, float(np.mean(b3[f"ue|{r}"]["punkte"])), float(np.mean(b3[f"ue|{r}"]["fehler"]))) for r in C.RADIEN]
    med = [(k, float(np.mean(b3[f"w_kmed|{k}"]["punkte"])), float(np.mean(b3[f"w_kmed|{k}"]["fehler"]))) for k in range(1, 11)]
    return {"ue": ue, "w_kmed": med}


# --- Experiment 1: Deckpflicht --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class E1Fall:
    daten: Datensatz
    x: np.ndarray                 # verwendete Trainingsmenge (ggf. bereinigt)
    y: np.ndarray
    entfernt: np.ndarray          # Maske auf der vollen Trainingsmenge: von der Bereinigung gestrichen
    hart: U.Ueberdeckung
    weich: U.Ueberdeckung
    zufall_hart: np.ndarray
    zufall_weich: np.ndarray
    f_hart: float
    f_weich: float
    f_zufall_hart: float
    f_zufall_weich: float
    mehrheit_anders: int          # Prototypen der vollständigen Deckung, deren Label die Mehrheit ihrer 3 Nachbarn (Rohdaten) nicht hat


def e1_fall(welt: str, seed: int, r: float, bereinigt: bool, daten: Datensatz | None = None) -> E1Fall:
    daten = daten or erzeuge(welt, seed)
    maske = G.wilson_maske(daten.x, daten.y)
    bleibt = maske if bereinigt else np.ones(len(daten.y), dtype=bool)
    x, y = daten.x[bleibt], daten.y[bleibt]
    teile = {}
    for pflicht in (True, False):
        loesung = U.ueberdeckung(x, y, r, C.E1_LAMBDA, deckpflicht=pflicht)
        zufall = S.zufallsprototypen(y, loesung.je_klasse(), SplitMix64(S.zufall_seed(welt, seed, r, pflicht, bereinigt)))
        idx = loesung.prototypen
        teile[pflicht] = (loesung, zufall, fehler_von(daten, x[idx], y[idx]), fehler_von(daten, x[zufall], y[zufall]))
    original = np.flatnonzero(bleibt)[teile[True][0].prototypen]
    anders = int((~maske[original]).sum())
    return E1Fall(daten, x, y, ~bleibt, teile[True][0], teile[False][0], teile[True][1], teile[False][1],
                  teile[True][2], teile[False][2], teile[True][3], teile[False][3], anders)


def reihe_e1(welt: str, r: float, bereinigt: bool) -> dict:
    """Eingefrorene Zeile (200 Instanzen) zu Welt, Radius und Bereinigung."""
    z = tabellen()["b1"][f"{welt}|{int(bereinigt)}|{r}"]
    return {
        "hart": float(np.mean(z["hart"])), "hart_n": float(np.mean(z["hart_n"])), "hart_zufall": float(np.mean(z["hart_zufall"])),
        "weich": float(np.mean(z["weich"])), "weich_n": float(np.mean(z["weich_n"])), "weich_zufall": float(np.mean(z["weich_zufall"])),
        "diff": S.paare(z["hart"], z["weich"]),
        "hart_schlechter_als_zufall": int(np.sum(np.array(z["hart"]) > np.array(z["hart_zufall"]) + 1e-9)),
        "n": len(z["hart"]),
    }


def e1_bilanz_ohne_falsche_labels() -> dict:
    """Die 12 Zeilen ohne falsche Labels oder nach Bereinigung: Abstand „Pflicht minus Auslassen“ und Lage je Zeile."""
    erg = {"auslassen": [], "offen": [], "pflicht": [], "kleinste": None, "groesste": None}
    werte = []
    for welt in C.E1_WELTEN:
        for rein in (False, True):
            if welt == "standard" and not rein:
                continue
            for r in C.E1_RADIEN:
                p = reihe_e1(welt, r, rein)["diff"]
                werte.append(p.mittel)
                erg["offen" if not p.ohne_null else ("auslassen" if p.mittel > 0 else "pflicht")].append((welt, rein, r))
    erg["kleinste"], erg["groesste"] = min(werte), max(werte)
    return erg


def verdict_e1(f_hart: float, n_hart: int, f_weich: float, n_weich: int, mehrheit_anders: int, zeigt_pflicht: bool, f_zufall: float,
               reihe: S.Paarung | None) -> tuple[str, str]:
    """Verdikt des Experiments 1. Unter 1 Fehlerpunkt Abstand meldet es „ändert wenig“; der Zufallsvergleich bleibt eine Zahl zu dieser Instanz."""
    erster = f"Auf dieser Instanz: **{zahl(f_hart)} %** Fehler mit vollständiger Deckung ({n_hart} Prototypen), **{zahl(f_weich)} %** mit Auslassen ({n_weich})."
    wer = "1 Prototyp der vollständigen Deckung hat" if mehrheit_anders == 1 else f"{mehrheit_anders} Prototypen der vollständigen Deckung haben"
    zweiter = f"{wer} ein anderes Label als die Mehrheit der drei nächsten Nachbarn (gezählt in den Rohdaten)."
    if abs(f_hart - f_weich) < C.SCHWELLE_KEIN_EFFEKT:
        art, kern = "info", "Auf dieser Instanz ändert das Auslassen wenig."
    elif f_hart > f_weich:
        art, kern = "warning", f"Hier ist das Auslassen um {zahl(f_hart - f_weich)} Punkte besser."
    else:
        art, kern = "info", f"Hier liegt die vollständige Deckung um {zahl(f_weich - f_hart)} Punkte vorn."
    gezeigt, f_gezeigt = ("vollständige Deckung", f_hart) if zeigt_pflicht else ("Fassung mit Auslassen", f_weich)
    if abs(f_zufall - f_gezeigt) < 1e-9:
        lage = "gleich viele Fehler"
    else:
        lage = "weniger Fehler als die" if f_gezeigt > f_zufall else "mehr Fehler als die"
    if lage == "gleich viele Fehler":
        vergleich = f"{zahl(f_zufall)} % mit gleich vielen Zufallspunkten: hier gleich viele wie die {gezeigt}."
    else:
        besser = "besser" if f_gezeigt < f_zufall else "schlechter"
        vergleich = f"{zahl(f_zufall)} % mit gleich vielen Zufallspunkten: Die {gezeigt} ist hier {besser} als diese."
    if reihe is None:
        serie = "Für diese Einstellung gibt es keine Reihe."
    elif reihe.mittel >= 0:
        serie = (f"Über {reihe.n} Instanzen mit dieser Einstellung im Mittel **{zahl(reihe.mittel)} Punkte** zugunsten des Auslassens "
                 f"(95 %, vollständig minus Auslassen: {intervall(reihe)}, erfundene Daten).")
    else:
        serie = (f"Über {reihe.n} Instanzen mit dieser Einstellung im Mittel **{zahl(-reihe.mittel)} Punkte** zugunsten der vollständigen Deckung "
                 f"(95 %, vollständig minus Auslassen: {intervall(reihe)}, erfundene Daten).")
    if reihe is not None and not reihe.ohne_null:
        serie += " Das Intervall enthält 0: Kein nachweisbarer Unterschied; das heißt nicht, dass beide gleich gut sind."
    return art, " ".join([erster, zweiter, kern, vergleich, serie])


# --- Experiment 2: Gegner mit derselben Idee --------------------------------------------------------------------------------------------
B2_ZEILEN = (
    ("ue", "Überdeckung"),
    ("w_ue", "Bereinigung + Überdeckung (eigene Abstimmung)"),
    ("w_ue_gleich", "Bereinigung + Überdeckung (Einstellung der Überdeckung)"),
    ("ue_gierig", "Überdeckung gierig (eigene Abstimmung)"),
    ("ue_gierig_gleich", "Überdeckung gierig (Einstellung der Überdeckung)"),
    ("w_ue_gierig_gleich", "Bereinigung + gierig (Einstellung der Überdeckung)"),
    ("ue_n", "Überdeckung, Grundkosten 1/n (eigene Abstimmung)"),
    ("ue_n_gleich", "Überdeckung, Grundkosten 1/n (Einstellung der Überdeckung)"),
    ("kmed", "k-Medoids"),
    ("w_kmed", "Bereinigung + k-Medoids"),
    ("kmeans", "k-Means"),
    ("w_kmeans", "Bereinigung + k-Means"),
    ("knn", "k-NN"),
    ("w_knn", "Bereinigung + k-NN"),
    ("w_1nn", "Bereinigung + 1-NN"),
)
B2_NAMEN = dict(B2_ZEILEN)


def b2_einstellung(name: str):
    std = tabellen()["abstimmung"]["standard"]["wahl"]
    if name.endswith("_gleich"):
        return std["ue"]["p"]
    return std[name]["p"]


def b2_zeile(name: str) -> dict:
    b2 = tabellen()["standard"]["b2"]
    f = np.array(b2[name]["fehler"])
    return {"name": name, "titel": B2_NAMEN[name], "mittel": float(f.mean()), "median": float(np.median(f)),
            "punkte": float(np.mean(b2[name]["punkte"])), "paar": None if name == "ue" else S.paare(b2["ue"]["fehler"], f)}


def e3_schluessel(verfahren: str, bereinigt: bool, gierig: bool = False) -> str | None:
    """Zeile der Messreihe zum gewählten Gegner; None, wenn die Auswahl dieselbe wie im Hauptbild ist."""
    if verfahren == "k-Medoids":
        return "w_kmed" if bereinigt else "kmed"
    if verfahren == "k-Means":
        return "w_kmeans" if bereinigt else "kmeans"
    if verfahren == "k-NN":
        return "w_knn" if bereinigt else "knn"
    if gierig:
        return "w_ue_gierig_gleich" if bereinigt else "ue_gierig_gleich"
    return "w_ue_gleich" if bereinigt else None


@dataclass(frozen=True)
class E3Gegner:
    name: str
    xp: np.ndarray | None        # gespeicherte Punkte (bei k-NN die Trainingsmenge)
    yp: np.ndarray | None
    entfernt: np.ndarray         # Maske der von der Bereinigung gestrichenen Punkte
    fehler: float
    knn_k: int | None
    loesung: U.Ueberdeckung | None
    echte_punkte: bool           # sind die gespeicherten Punkte Trainingspunkte?


def e3_gegner(daten: Datensatz, verfahren: str, bereinigt: bool, k: int = 3, knn_k: int = 15, gierig: bool = False,
              r: float = C.DEFAULT_RADIUS, lam: float = C.DEFAULT_LAMBDA, grund: str = "1") -> E3Gegner:
    maske = G.wilson_maske(daten.x, daten.y) if bereinigt else np.ones(len(daten.y), dtype=bool)
    x, y = daten.x[maske], daten.y[maske]
    vorn = "Bereinigung + " if bereinigt else ""
    loesung, knn_wert, echt = None, None, True
    if verfahren == "k-Medoids":
        idx, yp = G.medoide_je_klasse(x, y, k)
        xp, name = x[idx], f"{vorn}k-Medoids (k = {k})"
    elif verfahren == "k-Means":
        xp, yp = G.mittelwerte_je_klasse(x, y, k, daten.seed)
        name, echt = f"{vorn}k-Means (k = {k})", False
    elif verfahren == "k-NN":
        xp, yp, knn_wert, name = x, y, knn_k, f"{vorn}{knn_k}-NN"
    else:
        loesung = U.ueberdeckung(x, y, r, lam, grund, verfahren="gierig" if gierig else "exakt")
        idx = loesung.prototypen
        xp, yp = x[idx], y[idx]
        name = f"{vorn}Überdeckung {'gierig' if gierig else 'exakt'}"
    if verfahren == "k-NN":
        vorhersage = G.knn(x, y, daten.xt, knn_k)
        fehler = G.fehler_prozent(vorhersage, daten.yt)
    else:
        fehler = fehler_von(daten, xp, yp)
    return E3Gegner(name, xp, yp, ~maske, fehler, knn_wert, loesung, echt)


def e3_reihe_gilt(welt: str, r: float, lam: float, grund: str, verfahren: str, bereinigt: bool, k: int, knn_k: int, gierig: bool) -> bool:
    """Eine eingefrorene Reihe gilt nur, wenn Welt, Überdeckung und Gegner genau die gemessene Einstellung haben."""
    name = e3_schluessel(verfahren, bereinigt, gierig)
    if name is None or welt != "standard" or grund != "1" or [r, lam] != list(abgestimmt("ue")):
        return False
    if verfahren in ("k-Medoids", "k-Means"):
        return k == b2_einstellung(name)
    if verfahren == "k-NN":
        return knn_k == b2_einstellung(name)
    return True


def urteil_beide(erst: S.Paarung, zweit: S.Paarung) -> tuple[str, str]:
    """Verdikt-Schluss aus zwei Messsätzen: „vorn“ ohne Zusatz nur, wenn beide Sätze dasselbe nachweisen. Rückgabe: (Art der Box, Satz)."""
    fall = lage_beide(erst, zweit)
    if fall == "vorn":
        return "success", "Auf beiden Messsätzen liegt die Überdeckung im Mittel vorn."
    if fall == "hinten":
        return "warning", "Auf beiden Messsätzen liegt der Gegner im Mittel vorn."
    if fall == "offen":
        return "info", "Auf keinem der beiden Messsätze ist ein Unterschied nachweisbar; das heißt nicht, dass beide gleich gut sind."
    if fall in ("ein_vorn", "ein_hinten"):
        wer = "die Überdeckung" if fall == "ein_vorn" else "der Gegner"
        satz = "ersten" if lage(erst) != "offen" else "zweiten"
        return "info", f"**Nur auf einem der beiden Messsätze** (dem {satz}) liegt {wer} nachweisbar vorn, auf dem anderen ist nichts nachweisbar."
    return "info", "**Die beiden Messsätze widersprechen sich:** Auf einem liegt die Überdeckung nachweisbar vorn, auf dem anderen der Gegner."


def verdict_e3(f_ue: float, f_gegner: float, gegner_name: str, reihe: S.Paarung | None, zweit: S.Paarung | None = None) -> tuple[str, str]:
    """Verdikt des Experiments 2: erst diese Instanz, dann die Reihe (nur bei der gemessenen Einstellung).

    `zweit` ist dieselbe Paarung auf dem zweiten Messsatz der Standardwelt (nur für Bereinigung + k-Medoids und k-NN gemessen)."""
    if abs(f_ue - f_gegner) < 1e-9:
        erster = "Gleiche Fehlerzahl auf dieser Instanz."
    else:
        vorn = "die Überdeckung" if f_ue < f_gegner else f"„{gegner_name}“"
        erster = f"Auf dieser Instanz liegt **{vorn}** um {zahl(abs(f_ue - f_gegner))} Punkte vorn."
    if reihe is None:
        return "info", erster + " Für diese Einstellung gibt es keine Reihe; eine einzelne Instanz entscheidet nichts."
    zweiter = (f" Über {reihe.n} Instanzen mit dieser Einstellung (erfundene Daten): Überdeckung minus Gegner im Mittel **{vz(reihe.mittel)} Punkte** "
               f"(95 %: {intervall(reihe)}), die Überdeckung {reihe.besser}-mal besser, {reihe.schlechter}-mal schlechter.")
    if zweit is not None:
        art, schluss = urteil_beide(reihe, zweit)
        return art, erster + zweiter + f" Zweiter Messsatz ({zweit.n} weitere Instanzen): {vz(zweit.mittel)} (95 %: {intervall(zweit)}). " + schluss
    if not reihe.ohne_null:
        art, schluss = "info", " Für diesen Gegner gibt es nur diesen einen Messsatz; auf ihm ist kein Unterschied nachweisbar, was nicht heißt, dass beide gleich gut sind."
    elif reihe.mittel > 0:
        art, schluss = "info", " Für diesen Gegner gibt es nur diesen einen Messsatz; auf ihm liegt der Gegner im Mittel vorn."
    else:
        art, schluss = "info", " Für diesen Gegner gibt es nur diesen einen Messsatz; auf ihm liegt die Überdeckung im Mittel vorn."
    return art, erster + zweiter + schluss


def zweiter_satz_standard(name: str) -> S.Paarung | None:
    """Paarung „Überdeckung minus Zeile“ auf dem zweiten Messsatz der Standardwelt; None, wenn die Zeile dort nicht gemessen ist."""
    frisch = tabellen()["frisch"]
    return S.paare(frisch["ue"]["fehler"], frisch[name]["fehler"]) if name in ("w_kmed", "knn") else None


def lehrpunkt_bereinigung() -> dict:
    """Wie viel bringt die Bereinigung jedem Verfahren bei sonst gleicher Einstellung? (positive Werte = weniger Fehler)."""
    b2 = tabellen()["standard"]["b2"]
    erg = {}
    for titel, roh, rein in (("Überdeckung", "ue", "w_ue_gleich"), ("k-Medoids", "kmed", "w_kmed"), ("k-Means", "kmeans", "w_kmeans")):
        gleich = b2_einstellung(roh) == b2_einstellung(rein)
        erg[titel] = (S.paare(b2[roh]["fehler"], b2[rein]["fehler"]), gleich, b2_einstellung(roh), b2_einstellung(rein))
    return erg


# --- Experiment 3: Woher kommt die Einstellung? -----------------------------------------------------------------------------------------
GEGNER_NAMEN = {
    "w_kmed": "Bereinigung + k-Medoids (gleiches k für beide Klassen)",
    "paar": "Bereinigung + k-Medoids (eigene Zahl je Klasse)",
    "kmed": "k-Medoids ohne Bereinigung (gleiches k)",
    "w_kmeans": "Bereinigung + k-Means (gleiches k)",
    "knn": "k-NN",
    "gemeinsam": "Bereinigung + k-Medoids, gemeinsames k per Kreuzvalidierung",
    "kv_paar": "Bereinigung + k-Medoids, eigene Zahl je Klasse per Kreuzvalidierung",
    "kv_knn": "k-NN, k per Kreuzvalidierung",
    "fest_paar": "Bereinigung + k-Medoids, eigene Zahl je Klasse, je Welt fest",
}


@dataclass(frozen=True)
class E4Zeile:
    schluessel: str
    titel: str
    einstellung: str
    fehler: float
    punkte: float
    paar: S.Paarung               # Überdeckung minus dieses Verfahren
    rolle: str                    # „gegner“ (hervorgehoben), „andere Fassung“ (ausgegraut) oder „weitere“


@dataclass(frozen=True)
class E4Reihe:
    welt: str
    art: str
    ue_fehler: float
    ue_punkte: float
    ue_einstellung: str
    zeilen: tuple[E4Zeile, ...]
    n: int

    @property
    def gegner(self) -> E4Zeile:
        return next(z for z in self.zeilen if z.rolle == "gegner")


def _zeile(schluessel, titel, einstellung, ue_fehler, block, rolle) -> E4Zeile:
    return E4Zeile(schluessel, titel, einstellung, float(np.mean(block["fehler"])), float(np.mean(block["punkte"])),
                   S.paare(ue_fehler, block["fehler"]), rolle)


def reihe_e4(welt: str, art: str, satz: str = "erst") -> E4Reihe | None:
    """Eingefrorene Messreihe zu Welt und Art der Einstellung (100 Instanzen); None, wenn nicht gemessen.

    `satz` ist „erst“ (Messsatz) oder „zweit“ (zweiter, unabhängiger Satz mit denselben Einstellungen)."""
    t = tabellen()
    std = t["abstimmung"]["standard"]["wahl"]
    welten = t["welten"] if satz == "erst" else t["zweit"]["welten"]
    if art == "uebertragen":
        block = welten[welt]["uebertragen"]
        ue = block["ue"]
        zeilen = [_zeile(n, GEGNER_NAMEN[n], einstellung_text(n, std[n]["p"]), ue["fehler"], block[n],
                         "gegner" if n == "w_kmed" else "weitere") for n in ("w_kmed", "kmed", "w_kmeans", "knn")]
        ue_text = einstellung_text("ue", std["ue"]["p"])
    elif art == "fest":
        block = welten[welt]["abgestimmt"]
        wahl = t["abstimmung"][welt]["wahl"]
        ue = block["ue"]
        zeilen = [_zeile("paar", GEGNER_NAMEN["paar"], einstellung_text("paar", wahl["paar"]["p"]), ue["fehler"], block["paar"], "gegner"),
                  _zeile("w_kmed", GEGNER_NAMEN["w_kmed"], einstellung_text("w_kmed", wahl["w_kmed"]["p"]), ue["fehler"], block["w_kmed"],
                         "andere Fassung")]
        zeilen += [_zeile(n, GEGNER_NAMEN[n], einstellung_text(n, wahl[n]["p"]), ue["fehler"], block[n], "weitere")
                   for n in ("kmed", "w_kmeans", "knn")]
        ue_text = einstellung_text("ue", wahl["ue"]["p"])
    else:
        if welt not in t["kv"]:
            return None
        kv = t["kv"][welt]
        mess = kv["mess"] if satz == "erst" else t["zweit"]["kv"][welt]
        ue = mess["ue"]
        gewaehlt = kv["gewaehlt"]
        zeilen = []
        for name, titel_key in (("gemeinsam", "gemeinsam"), ("paar", "kv_paar")):
            zeilen.append(_zeile(name, GEGNER_NAMEN[titel_key], "je Instanz", ue["fehler"], mess[name],
                                 "gegner" if name == gewaehlt else "andere Fassung"))
        zeilen.append(_zeile("knn", GEGNER_NAMEN["kv_knn"], "je Instanz", ue["fehler"], mess["knn"], "weitere"))
        fest = welten[welt]["abgestimmt"]["paar"]
        zeilen.append(_zeile("fest_paar", GEGNER_NAMEN["fest_paar"], einstellung_text("paar", t["abstimmung"][welt]["wahl"]["paar"]["p"]),
                             ue["fehler"], fest, "weitere"))
        zeilen.sort(key=lambda z: ("gegner", "andere Fassung", "weitere").index(z.rolle))
        ue_text = f"Radius je Instanz, λ {zahl(kv['lam'], 1)}"
    return E4Reihe(welt, art, float(np.mean(ue["fehler"])), float(np.mean(ue["punkte"])), ue_text, tuple(zeilen), len(ue["fehler"]))


def lage(paar: S.Paarung) -> str:
    """„vorn“ (Überdeckung nachweisbar besser), „hinten“ (nachweisbar schlechter) oder „offen“ (Intervall mit 0)."""
    if not paar.ohne_null:
        return "offen"
    return "vorn" if paar.mittel < 0 else "hinten"


def lage_beide(erst: S.Paarung, zweit: S.Paarung) -> str:
    """Urteil über zwei Messsätze: „vorn“, „hinten“ oder „offen“ nur, wenn beide Sätze gleich ausfallen; „ein_vorn“ bzw. „ein_hinten“, wenn nur einer
    der Sätze etwas nachweist; „widerspruch“, wenn die Sätze Gegenteiliges nachweisen."""
    a, b = lage(erst), lage(zweit)
    if a == b:
        return a
    if "offen" in (a, b):
        return "ein_" + (a if b == "offen" else b)
    return "widerspruch"


def verdict_e4(paar: S.Paarung | None, gegner: str, art: str, welt: str, zweit: S.Paarung | None = None) -> tuple[str, str]:
    """Verdikt des Experiments 3 aus den eingefrorenen Reihen; ein Intervall mit 0 ist kein Nachweis von Gleichheit.

    `zweit` ist dieselbe Paarung auf dem zweiten Instanzsatz; „vorn“ meldet das Verdikt ohne Zusatz nur, wenn beide Sätze es zeigen."""
    if paar is None:
        return "info", "Für diese Welt ist die Kreuzvalidierung je Instanz **nicht gemessen**."
    text = (f"In dieser Welt und mit dieser Art der Einstellung (erfundene Daten, {paar.n} Instanzen je Satz): Überdeckung minus „{gegner}“ "
            f"**{vz(paar.mittel)} Punkte** (95 %: {intervall(paar)}) auf dem ersten Messsatz")
    if zweit is None:
        if not paar.ohne_null:
            art_box, schluss = "info", "Nur ein Messsatz: kein nachweisbarer Unterschied."
        else:
            art_box, schluss = "info", f"Nur ein Messsatz: Auf ihm liegt {'die Überdeckung' if paar.mittel < 0 else 'der Gegner'} im Mittel vorn."
        text += ". "
    else:
        text += f", {vz(zweit.mittel)} (95 %: {intervall(zweit)}) auf dem zweiten. "
        art_box, schluss = urteil_beide(paar, zweit)
    schluss += " Die Intervalle sind nicht für Mehrfachvergleiche korrigiert."
    if art == "uebertragen":
        if welt == "standard":
            schluss += " Hier ist die Standardwelt selbst die Welt, aus der die Einstellungen stammen."
        else:
            schluss += " Der Gegner läuft hier mit einer Zahl, die für eine andere Welt gewählt wurde."
    return art_box, text + schluss


def paare_e4(welt: str, art: str, schluessel: str = "gegner") -> tuple[S.Paarung, S.Paarung]:
    """„Überdeckung minus Zeile“ auf beiden Messsätzen; `schluessel` ist „gegner“ (der hervorgehobene) oder der Schlüssel einer Zeile."""
    erg = []
    for satz in ("erst", "zweit"):
        reihe = reihe_e4(welt, art, satz)
        erg.append(reihe.gegner.paar if schluessel == "gegner" else next(z for z in reihe.zeilen if z.schluessel == schluessel).paar)
    return tuple(erg)


def bilanz_beide(art: str, schluessel: str = "gegner", welten=None) -> dict:
    """Je Welt das Urteil über beide Messsätze. „vorn“, „hinten“, „offen“, „widerspruch“: Listen von Welten; „ein_vorn“, „ein_hinten“: Paare
    (Welt, Satz), wobei der Satz „erst“ oder „zweit“ der eine ist, auf dem etwas nachweisbar ist."""
    welten = welten or (C.KV_WELTEN if art == "kv" else tuple(C.WELTEN))
    erg = {"vorn": [], "hinten": [], "offen": [], "ein_vorn": [], "ein_hinten": [], "widerspruch": []}
    for welt in welten:
        erst, zweit = paare_e4(welt, art, schluessel)
        fall = lage_beide(erst, zweit)
        erg[fall].append((welt, "erst" if lage(erst) != "offen" else "zweit") if fall.startswith("ein_") else welt)
    return erg


def bilanz_text(b: dict) -> str:
    """Die Bilanz als ein Satz mit Weltnamen."""
    def name(w):
        return C.WELTEN[w]["name"]

    def liste(welten):
        return ", ".join(name(w) for w in welten) if welten else "keine"

    def einzeln(paare):
        return ", ".join(f"{name(w)} ({'erster' if s == 'erst' else 'zweiter'} Satz)" for w, s in paare) if paare else "keine"

    text = (f"auf beiden Sätzen vorn: {liste(b['vorn'])}; auf beiden dahinter: {liste(b['hinten'])}; nur auf einem Satz vorn: {einzeln(b['ein_vorn'])}; "
            f"nur auf einem dahinter: {einzeln(b['ein_hinten'])}; auf keinem etwas nachweisbar: {liste(b['offen'])}")
    return text + (f"; Sätze widersprechen sich: {liste(b['widerspruch'])}" if b["widerspruch"] else "")


def selbstwahl_kosten(welt: str, wer: str) -> tuple[S.Paarung, S.Paarung]:
    """„Selbstwahl minus feste Einstellung“ auf denselben Instanzen, beide Messsätze; positiv heißt: Die Selbstwahl schadet.

    `wer` ist „ue“ (Überdeckung) oder „gegner“ (die gewählte k-Medoids-Fassung, gegen dieselbe Fassung mit fester Zahl)."""
    t = tabellen()
    gewaehlt = t["kv"][welt]["gewaehlt"]
    erg = []
    for satz in ("erst", "zweit"):
        kv = t["kv"][welt]["mess"] if satz == "erst" else t["zweit"]["kv"][welt]
        fest = (t["welten"] if satz == "erst" else t["zweit"]["welten"])[welt]["abgestimmt"]
        if wer == "ue":
            erg.append(S.paare(kv["ue"]["fehler"], fest["ue"]["fehler"]))
        else:
            erg.append(S.paare(kv[gewaehlt]["fehler"], fest["w_kmed" if gewaehlt == "gemeinsam" else "paar"]["fehler"]))
    return tuple(erg)


def _nachweis(erst: S.Paarung, zweit: S.Paarung) -> str:
    """Auf welchen Sätzen schließt das Intervall die 0 aus?"""
    if erst.ohne_null and zweit.ohne_null:
        return "auf beiden Sätzen nachweisbar" if (erst.mittel > 0) == (zweit.mittel > 0) else "auf beiden nachweisbar, mit verschiedenem Vorzeichen"
    if erst.ohne_null or zweit.ohne_null:
        return f"nur auf dem {'ersten' if erst.ohne_null else 'zweiten'} Satz nachweisbar"
    return "auf keinem Satz nachweisbar"


def gegenprobe_text(welt: str) -> str:
    """Zur Selbstwahl einer Welt: Vergleich gegen k-Medoids mit fest gewählten Zahlen und was die Selbstwahl den gewählten k-Medoids-Gegner kostet."""
    zahlen = tabellen()["abstimmung"][welt]["wahl"]["paar"]["p"]
    fest = paare_e4(welt, "kv", "fest_paar")
    gegner = selbstwahl_kosten(welt, "gegner")
    return (f"**Gegenprobe:** Gegen k-Medoids mit den je Welt fest gewählten Zahlen ({zahlen[0]}, {zahlen[1]}) ist „Überdeckung mit Selbstwahl minus "
            f"k-Medoids“ {vz(fest[0].mittel)} (95 %: {intervall(fest[0])}) und {vz(fest[1].mittel)} (95 %: {intervall(fest[1])}), {_nachweis(*fest)}. "
            f"Den gewählten k-Medoids-Gegner verändert die Selbstwahl gegenüber seiner festen Zahl um {vz(gegner[0].mittel)} (95 %: {intervall(gegner[0])}) "
            f"und {vz(gegner[1].mittel)} (95 %: {intervall(gegner[1])}) Fehlerpunkte, {_nachweis(*gegner)} (positiv: Sie schadet ihm).")


def selbstwahl_bilanz(satz: str = "erst") -> dict:
    """Zählung über die Welten mit Kreuzvalidierung: Wo ist die Überdeckung nachweisbar besser bzw. schlechter als die selbstwählenden Gegner?

    Gezählt wird gegen die auf getrennten Instanzen gewählte k-Medoids-Fassung und gegen k-NN."""
    erg = {"welten": [], "besser_kmed": [], "schlechter_kmed": [], "besser_knn": [], "schlechter_knn": []}
    for welt in C.KV_WELTEN:
        reihe = reihe_e4(welt, "kv", satz)
        erg["welten"].append(welt)
        knn = next(z for z in reihe.zeilen if z.schluessel == "knn").paar
        for art, paar in (("kmed", reihe.gegner.paar), ("knn", knn)):
            if paar.ohne_null:
                erg[("besser_" if paar.mittel < 0 else "schlechter_") + art].append(welt)
    return erg


def knn_bilanz_fest(satz: str = "erst") -> dict:
    """Je Welt fest abgestimmt: Überdeckung gegen k-NN über alle acht Welten."""
    erg = {"vorn": [], "hinten": [], "offen": []}
    for welt in C.WELTEN:
        erg[lage(next(z for z in reihe_e4(welt, "fest", satz).zeilen if z.schluessel == "knn").paar)].append(welt)
    return erg


def paar_bilanz_fest(satz: str = "erst") -> dict:
    """Je Welt fest abgestimmt: Überdeckung gegen Bereinigung + k-Medoids mit eigener Zahl je Klasse, über alle acht Welten."""
    erg = {"vorn": [], "hinten": [], "offen": []}
    for welt in C.WELTEN:
        erg[lage(reihe_e4(welt, "fest", satz).gegner.paar)].append(welt)
    return erg


def e4_instanz(daten: Datensatz, art: str) -> list[dict]:
    """Die Verfahren des Experiments 3 auf der angezeigten Instanz: Fehler und Prototypen je Klasse (bei k-NN alle Punkte)."""
    t = tabellen()
    welt = daten.welt
    std = t["abstimmung"]["standard"]["wahl"]
    zeilen = []

    def ue_zeile(r, lam, text):
        loesung = U.ueberdeckung(daten.x, daten.y, r, lam)
        idx = loesung.prototypen
        zeilen.append({"titel": "Überdeckung", "einstellung": text, "fehler": fehler_von(daten, daten.x[idx], daten.y[idx]),
                       "je_klasse": loesung.je_klasse()})

    def med_zeile(titel, k, text):
        bleibt = G.wilson_maske(daten.x, daten.y)
        idx, yp = G.medoide_je_klasse(daten.x[bleibt], daten.y[bleibt], k)
        zeilen.append({"titel": titel, "einstellung": text, "fehler": fehler_von(daten, daten.x[bleibt][idx], yp),
                       "je_klasse": (int((yp == 0).sum()), int((yp == 1).sum()))})

    def knn_zeile(k, text):
        zeilen.append({"titel": "k-NN", "einstellung": text, "fehler": G.fehler_prozent(G.knn(daten.x, daten.y, daten.xt, k), daten.yt),
                       "je_klasse": (int((daten.y == 0).sum()), int((daten.y == 1).sum()))})

    if art == "kv":
        lam = t["kv"][welt]["lam"]
        r, _ = A.kv_radius(daten.x, daten.y, lam)
        gemeinsam, paar, _ = A.kv_medoide(daten.x, daten.y)
        kn = A.kv_knn(daten.x, daten.y)
        ue_zeile(r, lam, f"Radius {radius_text(r)} (gewählt)")
        med_zeile("Bereinigung + k-Medoids, gemeinsam", gemeinsam, f"k = {gemeinsam}")
        med_zeile("Bereinigung + k-Medoids, je Klasse", paar, einstellung_text("paar", paar))
        knn_zeile(kn, f"k = {kn}")
        return zeilen
    wahl = std if art == "uebertragen" else t["abstimmung"][welt]["wahl"]
    ue_zeile(wahl["ue"]["p"][0], wahl["ue"]["p"][1], einstellung_text("ue", wahl["ue"]["p"]))
    med_zeile("Bereinigung + k-Medoids, gemeinsam", wahl["w_kmed"]["p"], f"k = {wahl['w_kmed']['p']}")
    if art == "fest":
        med_zeile("Bereinigung + k-Medoids, je Klasse", wahl["paar"]["p"], einstellung_text("paar", wahl["paar"]["p"]))
    knn_zeile(wahl["knn"]["p"], f"k = {wahl['knn']['p']}")
    return zeilen


# --- Experiment 4: gleich gute Lösungen -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class E5Ziehung:
    fehler: tuple[float, ...]
    mengen: tuple[tuple[int, ...], ...]      # Prototypen je Ziehung (sortierte Indizes)
    kosten: float
    anzahl: int

    @property
    def verschiedene(self) -> int:
        return len(set(self.mengen))


def e5_ziehen(daten: Datensatz, r: float, lam: float, grund: str, ziehseed: int, nummern) -> E5Ziehung:
    """Gleich gute Lösungen ziehen (`nummern`: Zahl der Ziehungen oder Folge von Ziehungsnummern) und auf den Testpunkten bewerten."""
    loesungen = A.alternativen(daten.x, daten.y, r, lam, grund, daten.welt, daten.seed, ziehseed, nummern)
    fehler = tuple(fehler_von(daten, daten.x[a.prototypen], daten.y[a.prototypen]) for a in loesungen)
    mengen = tuple(tuple(int(i) for i in a.prototypen) for a in loesungen)
    return E5Ziehung(fehler, tuple(tuple(sorted(m)) for m in mengen), loesungen[0].kosten, len(loesungen[0].prototypen))


# --- Beispielspur auf der Zahlengeraden -------------------------------------------------------------------------------------------------
HAND_X = (1, 2, 3, 8, 7, 9, 10)                 # Klasse A: 1, 2, 3 und (falsch beschriftet) 8; Klasse B: 7, 9, 10
HAND_Y = (0, 0, 0, 0, 1, 1, 1)
HAND_R = 2
HAND_NEU = 6.2                                  # neuer Punkt für k-NN: bei k = 3 liegt hier kein Gleichstand an der Grenze (bei 6 läge einer)


def hand_daten() -> tuple[np.ndarray, np.ndarray]:
    return np.array([[float(p), 0.0] for p in HAND_X]), np.array(HAND_Y)


def _menge(x, idx) -> str:
    return "{" + ", ".join(str(int(v)) for v in sorted(x[idx, 0])) + "}"


def beispielspur() -> list[tuple[str, str, str]]:
    """Je Verfahren (Name, Beschreibung, Ergebnis auf der Zahlengeraden mit sieben Punkten); die Ergebnisse rechnet der Kern."""
    x, y = hand_daten()

    def ueb(**kw):
        loesung = U.ueberdeckung(x, y, HAND_R, 1.0, **kw)
        return "; ".join(f"{C.KLASSEN[i]}: {_menge(x, k.prototypen)}" for i, k in enumerate(loesung.klassen))

    maske = G.wilson_maske(x, y)

    def medoide(k):
        idx, yp = G.medoide_je_klasse(x[maske], y[maske], k)
        return "; ".join(f"{C.KLASSEN[i]}: {_menge(x[maske], idx[yp == i])}" for i in (0, 1))

    idx2 = G.pam(U.abstaende(x[:4], x[:4]), 2)
    mp, mk = G.mittelwerte_je_klasse(x, y, 1, 0)
    mittel = "; ".join(f"{C.KLASSEN[int(k)]}: {zahl(float(p[0]))}" for p, k in zip(mp, mk))
    punkt = np.array([[HAND_NEU, 0.0]])
    knn3 = C.KLASSEN[int(G.knn(x, y, punkt, 3)[0])]
    nachbarn = _menge(x, G.nachbarordnung(x, punkt)[0][:3])
    return [
        ("Überdeckung (exakt)", "Je Klasse die billigste Auswahl mit Kreisen im Radius r; ein Punkt darf für Kosten 1 offen bleiben.",
         f"r = 2, Strafe 1: {ueb()}; die 8 bleibt offen"),
        ("Überdeckung mit Deckpflicht", "Dasselbe, aber jeder Punkt der Klasse muss in einem Kreis liegen.", ueb(deckpflicht=True)),
        ("Überdeckung gierig", "Immer den Kandidaten mit den kleinsten Kosten je neu gedecktem Punkt, dann Überflüssige streichen.",
         ueb(verfahren="gierig")),
        ("Wilson-Bereinigung", "Einen Punkt streichen, wenn die Mehrheit seiner 3 nächsten Nachbarn ein anderes Label hat.",
         f"streicht {_menge(x, np.flatnonzero(~maske))}"),
        ("k-Medoids (PAM)", "Je Klasse k Trainingspunkte mit kleinster Abstandssumme (BUILD, dann SWAP). Prototypen sind echte Punkte.",
         f"nach Bereinigung, k = 1: {medoide(1)}; roh, Klasse A mit k = 2: {_menge(x[:4], idx2)}"),
        ("k-Means", "Je Klasse k Mittelwerte (Lloyd, Start k-means++). Die Mittelpunkte sind meist keine Trainingspunkte.",
         f"roh, k = 1: {mittel}"),
        ("k-NN", "Kein Prototyp: Mehrheit der k nächsten Trainingspunkte.",
         f"neuer Punkt bei {zahl(HAND_NEU, 1)}, k = 3: Nachbarn {nachbarn}, Klasse {knn3}"),
        ("Zufallsprototypen", "Kontrolle in Experiment 1: je Klasse gleich viele Punkte wie die Überdeckung, zufällig gewählt.",
         "ohne feste Spur (Zufall)"),
        ("Kreuzvalidierung", "Die Trainingspunkte in 5 Teile (Index modulo 5); je Teil auf den vier anderen anpassen, auf ihm zählen; "
         "gewählt wird die Einstellung mit den wenigsten Fehlern.", "10 Punkte: Teile 0 1 2 3 4 0 1 2 3 4"),
    ]


def verdict_e5(z: E5Ziehung) -> tuple[str, str]:
    """Verdikt der Falle. Ergeben alle Ziehungen dieselbe Auswahl oder denselben Fehler, ist die Wahl folgenlos."""
    kosten = zahl(z.kosten, 0 if abs(z.kosten - round(z.kosten)) < 1e-9 else 2)
    kopf = f"{len(z.fehler)} Lösungen mit denselben Kosten {kosten} und {z.anzahl} Prototypen"
    if max(z.fehler) - min(z.fehler) < 1e-9:
        grund = "dieselbe Auswahl" if z.verschiedene == 1 else f"denselben Fehler ({zahl(z.fehler[0])} %)"
        return "info", f"{kopf}: Alle Ziehungen geben {grund}: Hier ist die Wahl folgenlos."
    return "warning", (f"{kopf}: Testfehler **{zahl(min(z.fehler))} bis {zahl(max(z.fehler))} %** ({z.verschiedene} verschiedene Auswahlen). "
                       "Die Kosten unterscheiden sie nicht; welche kleinere Fehler macht, zeigen erst die Testpunkte.")


def b6_zusammenfassung() -> dict:
    b6 = tabellen()["b6"]
    spanne = np.array(b6["max"]) - np.array(b6["min"])
    return {"n": len(b6["min"]), "min": float(np.mean(b6["min"])), "mittel": float(np.mean(b6["mittel"])), "max": float(np.mean(b6["max"])),
            "zentral": float(np.mean(b6["zentral"])), "spanne_median": float(np.median(spanne)), "spanne_max": float(spanne.max()),
            "verschieden5": int(sum(b6["verschieden5"])), "alle_gleich20": int(sum(b6["alle_gleich20"]))}


# --- Kernbotschaft ----------------------------------------------------------------------------------------------------------------------
ZAHLWORT = {0: "keiner", 1: "einer", 2: "zwei", 3: "drei", 4: "vier", 5: "fünf", 8: "acht"}


def kernzahlen() -> dict:
    t = tabellen()
    b1 = reihe_e1("standard", C.DEFAULT_E1_RADIUS, False)
    b2 = t["standard"]["b2"]
    return {"hart": b1["hart"], "weich": b1["weich"], "instanzen": b1["n"],
            "rueckstand": S.paare(b2["ue"]["fehler"], b2["w_kmed"]["fehler"]), "rueckstand_zweit": zweiter_satz_standard("w_kmed"),
            "ue_radius": abgestimmt("ue")[0], "ue_punkte": float(np.mean(b2["ue"]["punkte"])), "med_punkte": float(np.mean(b2["w_kmed"]["punkte"])),
            "welten": len(C.WELTEN), "fest": bilanz_beide("fest"),
            "kv_welten": len(C.KV_WELTEN), "kv": bilanz_beide("kv"), "kv_knn": bilanz_beide("kv", "knn"),
            "ring": paare_e4("ring", "kv"), "ring_knn": paare_e4("ring", "kv", "knn"), "ring_fest": paare_e4("ring", "kv", "fest_paar"),
            "ring_gegner": selbstwahl_kosten("ring", "gegner")}


def kernbotschaft(k: dict) -> str:
    """Der Wortlaut mit den gemessenen Zahlen. Er gilt nur, solange die Messung ihn deckt (tests/test_claims.py prüft die Bedingungen)."""
    return (
        "Eine bewiesen kleinste Auswahl ist nur so gut wie die Frage, die man dem Löser stellt. Verlangt man, dass die Prototypen jeden "
        "Trainingspunkt ihrer Klasse abdecken, muss auch jeder Punkt mit falschem Label abgedeckt werden: Auf erfundenen Daten mit 10 % vertauschten "
        f"Labels (zwei Klassen in der Ebene, Radius 0,18, Strafe 1 je fremdem Punkt, {k['instanzen']} Instanzen) machte das **{zahl(k['hart'], 1)} %** "
        f"Testfehler; durfte ein Punkt für Kosten 1 offen bleiben, waren es bei sonst gleichem Modell **{zahl(k['weich'], 1)} %**. Zum besseren "
        "Klassifikator wird die Überdeckung damit nicht: Auf derselben Datenart lag „auffällige Punkte streichen, dann k-Medoids“ mit "
        f"{zahl(k['med_punkte'], 1)} Prototypen auf beiden Messsätzen vor der Überdeckung mit abgestimmtem Radius {radius_text(k['ue_radius'])} "
        f"(im Mittel {zahl(k['ue_punkte'], 1)} Prototypen), um **{zahl(k['rueckstand'].mittel)}** bzw. {zahl(k['rueckstand_zweit'].mittel)} Punkte. "
        "Bekam jede Seite je Datenart eine feste, auf anderen Instanzen gewählte Einstellung, lag die Überdeckung in "
        f"{ZAHLWORT[len(k['fest']['vorn'])]} von {ZAHLWORT[k['welten']]} Datenarten auf beiden Messsätzen vor k-Medoids mit eigener Zahl je Klasse und in "
        f"{ZAHLWORT[len(k['fest']['hinten'])]} auf beiden dahinter; in der Datenart „Ring um einen Klumpen“ lag sie auf nur einem der beiden Sätze vorn. "
        f"Wählten beide ihre Einstellung je Instanz selbst ({ZAHLWORT[k['kv_welten']]} Datenarten), lag sie nur in der Ring-Datenart auf beiden Sätzen vor dem "
        f"vorab gewählten k-Medoids-Gegner ({zahl(-k['ring'][0].mittel)} bzw. {zahl(-k['ring'][1].mittel)} Punkte); in der Datenart „2 gegen 8“ lag sie "
        "auf nur einem der beiden vorn. Dass der Vorsprung in der Ring-Datenart daher kommt, dass die Überdeckung die Zahl der Prototypen je Klasse selbst "
        "bestimmt, zeigt die Messung nicht: Gegen k-NN und gegen k-Medoids mit für diese Datenart fest gewählten Zahlen war dort auf keinem der beiden "
        "Sätze etwas nachweisbar, und die Selbstwahl machte den k-Medoids-Gegner schlechter "
        f"(um {zahl(k['ring_gegner'][0].mittel)} Punkte auf dem ersten Satz; auf dem zweiten nicht nachweisbar). Die Intervalle sind nicht für "
        "Mehrfachvergleiche korrigiert."
    )


MITNEHMEN = (
    "1. Vor dem Optimieren steht, was das Modell verlangt.\n"
    "2. „Bewiesen optimal“ heißt optimal für die Kosten, nicht für den Testfehler; in der gemessenen Standardwelt gab es meist mehrere gleich gute Lösungen.\n"
    "3. Ein Vergleich gilt nur zusammen mit der Antwort, woher die Einstellung des Gegners kommt."
)
