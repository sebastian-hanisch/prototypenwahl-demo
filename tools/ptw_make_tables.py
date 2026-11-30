"""Erzeugt ptw_tabellen.json: alle Messreihen der Demo (vorgerechnet, weil sie zusammen viele Minuten Rechenzeit brauchen).

Aufruf (aus dem Repo-Ordner):
    python tools/ptw_make_tables.py --teile abstimmung_standard ...   einzelne Teile rechnen (Zwischenstand unter tools/_teile)
    python tools/ptw_make_tables.py --alle                            alle Teile in der richtigen Reihenfolge, dann zusammenführen
    python tools/ptw_make_tables.py --zusammen                        Teile zu ptw_tabellen.json zusammenführen
    python tools/ptw_make_tables.py --check                           feste Teilmenge neu rechnen und mit ptw_tabellen.json vergleichen

Einstellungen werden nur auf Abstimm-Instanzen gewählt, gemessen wird auf anderen (siehe ptw_constants).

Rasterregel (festgelegt am 30.11.2026, bevor mit dem feinen Raster gemessen wurde):
  1. Radius: Schritte von 0,015 ab 0,08 bis zum letzten Gitterwert unter 0,30, dazu alle Radien des früheren groben Rasters
     (C.RADIEN). Alle Fassungen der Überdeckung (exakt, gierig, bereinigt, Grundkosten 1/n) und die Kreuzvalidierung je Instanz
     nutzen dieses Raster.
  2. Liegt eine auf den Abstimm-Instanzen gewählte Einstellung am Rand ihres Rasters, wird das Raster dort verlängert (Radius mit
     demselben Schritt; k von k-NN mit der nächsten Stufe), bis die Wahl innen liegt oder der Rand fachlich begründet ist. Begründet
     ist k = 1 bei k-Medoids und k-Means (kleiner geht nicht). Entschieden wird nur nach den Abstimm-Instanzen, nie nach den
     Messsätzen; `rand_befunde` prüft das, `--check` meldet einen Verstoß.
  3. Die Strafwerte λ bleiben, wie sie waren (0,5 / 1 / 2), damit sich beim Radius nur eine Sache ändert; dass λ in manchen Welten am
     Rand gewählt wird, ist eine Grenze der Messung und steht so in der README.
  Ablauf: erst alle Teile `abstimmung_*` rechnen, `--rand` ansehen, dann messen."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

ORDNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ORDNER))
sys.dont_write_bytecode = True

import numpy as np
from scipy import optimize, sparse

import ptw_auswahl as A
import ptw_constants as C
import ptw_gegner as G
import ptw_statistik as S
import ptw_ueberdeckung as U
from ptw_daten import erzeuge
from ptw_rng import SplitMix64

TEILE = ORDNER / "tools" / "_teile"
ZIEL = ORDNER / "ptw_tabellen.json"
PROZESSE = 4
UE_RASTER = [list(p) for p in product(C.RADIEN, C.LAMBDAS)]
ZIEL_STELLEN = 4


def seeds(paar):
    return list(range(*paar))


def r4(wert):
    return round(float(wert), ZIEL_STELLEN)


def schluessel(verfahren, p):
    return f"{verfahren}|{json.dumps(p)}"


# --- Bewertung eines Verfahrens auf einer Instanz ------------------------------------------------------------------------------------------
class Instanz:
    """Zwischenergebnisse einer Instanz (bereinigte Menge, Medoid-Tafeln), damit jede nur einmal gerechnet wird."""

    def __init__(self, welt, seed):
        self.d = erzeuge(welt, seed)
        self.welt, self.seed = welt, seed
        self._bleibt = None
        self._tafel = {}

    def daten(self, rein):
        if not rein:
            return self.d.x, self.d.y
        if self._bleibt is None:
            self._bleibt = G.wilson_maske(self.d.x, self.d.y)
        return self.d.x[self._bleibt], self.d.y[self._bleibt]

    def tafel(self, rein):
        if rein not in self._tafel:
            self._tafel[rein] = A.medoid_tafel(*self.daten(rein))
        return self._tafel[rein]

    def fehler(self, xp, yp):
        return G.fehler_prozent(G.naechster_prototyp(xp, yp, self.d.xt), self.d.yt)

    def bewerte(self, verfahren, p):
        """(Testfehler in %, Zahl der gespeicherten Punkte)."""
        rein = verfahren.startswith("w_")
        kern = verfahren[2:] if rein else verfahren
        x, y = self.daten(rein)
        if kern in ("ue", "ue_gierig", "ue_n"):
            loesung = U.ueberdeckung(x, y, p[0], p[1], grund="1/n" if kern == "ue_n" else "1",
                                     verfahren="gierig" if kern == "ue_gierig" else "exakt")
            idx = loesung.prototypen
            return self.fehler(x[idx], y[idx]), len(idx)
        if kern == "kmed":
            tafel = self.tafel(rein)
            xp = np.vstack([tafel[0][p], tafel[1][p]])
            yp = np.array([0] * len(tafel[0][p]) + [1] * len(tafel[1][p]))
            return self.fehler(xp, yp), len(yp)
        if kern == "kmeans":
            xp, yp = G.mittelwerte_je_klasse(x, y, p, self.seed)
            return self.fehler(xp, yp), len(yp)
        if kern == "knn":
            return G.fehler_prozent(G.knn(x, y, self.d.xt, p), self.d.yt), len(y)
        if kern == "1nn":
            return self.fehler(x, y), len(y)
        raise ValueError(verfahren)

    def paar_tafel(self):
        """Testfehler (in %) für jedes Paar (k0, k1) nach Bereinigung."""
        return A.paar_fehler(self.tafel(True), self.d.xt, self.d.yt) * 100.0 / len(self.d.yt)

    def paar_punkte(self, i, j):
        tafel = self.tafel(True)
        return len(tafel[0][C.KS[i]]) + len(tafel[1][C.KS[j]])


def raster(verfahren):
    if verfahren in ("ue", "ue_gierig", "w_ue", "ue_n"):
        return UE_RASTER
    if verfahren in ("knn", "w_knn"):
        return list(C.KNN)
    if verfahren == "w_1nn":
        return [1]
    return list(C.KS)


VERFAHREN_STANDARD = ("ue", "ue_gierig", "w_ue", "ue_n", "kmed", "w_kmed", "kmeans", "w_kmeans", "knn", "w_knn", "w_1nn")
VERFAHREN_WELT = ("ue", "w_ue", "ue_n", "kmed", "w_kmed", "w_kmeans", "knn")


def abstimm_aufgabe(args):
    welt, seed, verfahren = args
    inst = Instanz(welt, seed)
    erg = {schluessel(v, p): inst.bewerte(v, p) for v in verfahren for p in raster(v)}
    return erg, inst.paar_tafel()


def abstimmung(welt, pool):
    satz = C.ABSTIMM_STANDARD if welt == "standard" else C.ABSTIMM_WELT
    verfahren = VERFAHREN_STANDARD if welt == "standard" else VERFAHREN_WELT
    ergebnisse = list(pool.map(abstimm_aufgabe, [(welt, s, verfahren) for s in seeds(satz)]))
    wahl = {}
    for v in verfahren:
        mittel = []
        for p in raster(v):
            werte = [e[schluessel(v, p)] for e, _ in ergebnisse]
            mittel.append((float(np.mean([w[0] for w in werte])), float(np.mean([w[1] for w in werte])), p))
        bester = min(range(len(mittel)), key=lambda i: (mittel[i][0], mittel[i][1], i))
        wahl[v] = {"p": mittel[bester][2], "fehler": r4(mittel[bester][0]), "punkte": r4(mittel[bester][1]),
                   "raster": [[m[2], r4(m[0]), r4(m[1])] for m in mittel]}
    tafel = np.mean([t for _, t in ergebnisse], axis=0)
    paare = [(i, j) for i in range(len(C.KS)) for j in range(len(C.KS))]
    i, j = min(paare, key=lambda t: (round(float(tafel[t]), 9), C.KS[t[0]] + C.KS[t[1]], t[0]))
    wahl["paar"] = {"p": [C.KS[i], C.KS[j]], "fehler": r4(tafel[i, j]), "gemeinsam_bester": r4(np.diag(tafel).min())}
    return {"satz": list(satz), "wahl": wahl}


# --- Messung Standardwelt -------------------------------------------------------------------------------------------------------------------
def standard_verfahren(wahl):
    """Verfahren der Tabelle B2: abgestimmte Einstellungen und Fassungen, die sich nur in einem Punkt von der Überdeckung unterscheiden."""
    ue = wahl["ue"]["p"]
    liste = {v: (v, wahl[v]["p"]) for v in VERFAHREN_STANDARD}
    liste["ue_gierig_gleich"] = ("ue_gierig", ue)
    liste["w_ue_gleich"] = ("w_ue", ue)
    liste["w_ue_gierig_gleich"] = ("w_ue_gierig", ue)
    liste["ue_n_gleich"] = ("ue_n", ue)
    return liste


def mess_aufgabe(args):
    welt, seed, liste = args
    inst = Instanz(welt, seed)
    return {name: inst.bewerte(v, p) for name, (v, p) in liste.items()}


def sammle(ergebnisse):
    return {name: {"fehler": [r4(e[name][0]) for e in ergebnisse], "punkte": [int(e[name][1]) for e in ergebnisse]} for name in ergebnisse[0]}


def kurve_liste(wahl):
    lam = wahl["ue"]["p"][1]
    liste = {f"ue|{r}": ("ue", [r, lam]) for r in C.RADIEN}
    liste.update({f"w_kmed|{k}": ("w_kmed", k) for k in range(1, 11)})
    return liste


def messung_standard(wahl, pool):
    liste = {**standard_verfahren(wahl), **{f"kurve:{n}": w for n, w in kurve_liste(wahl).items()}}
    erg = list(pool.map(mess_aufgabe, [("standard", s, liste) for s in seeds(C.MESS)]))
    alle = sammle(erg)
    b2 = {n: w for n, w in alle.items() if not n.startswith("kurve:")}
    b3 = {n[6:]: w for n, w in alle.items() if n.startswith("kurve:")}
    return {"b2": b2, "b3": b3}


def frisch(wahl, pool):
    liste = {n: (n, wahl[n]["p"]) for n in ("ue", "w_kmed", "knn")}
    return sammle(list(pool.map(mess_aufgabe, [("standard", s, liste) for s in seeds(C.FRISCH)])))


# --- B1: Deckpflicht --------------------------------------------------------------------------------------------------------------------
def b1_fall(inst, r, rein):
    """Eine Zeile: Deckpflicht gegen Auslassen bei gleichem Radius und Strafe 1, je mit gleich vielen Zufallsprototypen."""
    x, y = inst.daten(rein)
    zeile = []
    for pflicht in (True, False):
        loesung = U.ueberdeckung(x, y, r, C.E1_LAMBDA, deckpflicht=pflicht)
        assert U.check_feasible(loesung, y)
        idx = loesung.prototypen
        zufall = S.zufallsprototypen(y, loesung.je_klasse(), SplitMix64(S.zufall_seed(inst.welt, inst.seed, r, pflicht, rein)))
        zeile += [r4(inst.fehler(x[idx], y[idx])), len(idx), r4(inst.fehler(x[zufall], y[zufall]))]
    return zeile


B1_SPALTEN = ("hart", "hart_n", "hart_zufall", "weich", "weich_n", "weich_zufall")


def b1_aufgabe(args):
    welt, seed = args
    inst = Instanz(welt, seed)
    return {f"{int(rein)}|{r}": b1_fall(inst, r, rein) for rein in (False, True) for r in C.E1_RADIEN}


def b1(welt, pool):
    erg = list(pool.map(b1_aufgabe, [(welt, s) for s in seeds(C.MESS)]))
    return {f"{welt}|{k}": {name: [e[k][i] for e in erg] for i, name in enumerate(B1_SPALTEN)} for k in erg[0]}


# --- Welten (feste Einstellungen) -----------------------------------------------------------------------------------------------------------
def welt_listen(std_wahl, welt_wahl):
    uebertragen = {n: (n, std_wahl[n]["p"]) for n in VERFAHREN_WELT}
    abgestimmt = {n: (n, welt_wahl[n]["p"]) for n in VERFAHREN_WELT}
    return uebertragen, abgestimmt


def welt_aufgabe(args):
    welt, seed, uebertragen, abgestimmt, paar = args
    inst = Instanz(welt, seed)
    a = {n: inst.bewerte(v, p) for n, (v, p) in uebertragen.items()}
    b = {n: inst.bewerte(v, p) for n, (v, p) in abgestimmt.items()}
    i, j = C.KS.index(paar[0]), C.KS.index(paar[1])
    b["paar"] = (float(inst.paar_tafel()[i, j]), inst.paar_punkte(i, j))
    return a, b


def welt_messung(welt, std_wahl, welt_wahl, pool, satz=C.MESS_WELT):
    uebertragen, abgestimmt = welt_listen(std_wahl, welt_wahl)
    erg = list(pool.map(welt_aufgabe, [(welt, s, uebertragen, abgestimmt, welt_wahl["paar"]["p"]) for s in seeds(satz)]))
    return {"uebertragen": sammle([a for a, _ in erg]), "abgestimmt": sammle([b for _, b in erg])}


# --- Kreuzvalidierung je Instanz ------------------------------------------------------------------------------------------------------------
def kv_gegner(inst):
    """Die selbstwählenden Gegner einer Instanz: k-Medoids (gemeinsames k bzw. Paar, nach Bereinigung) und k-NN."""
    d = inst.d
    gemeinsam, paar, _ = A.kv_medoide(d.x, d.y)
    tafel = inst.paar_tafel()
    g, i, j = C.KS.index(gemeinsam), C.KS.index(paar[0]), C.KS.index(paar[1])
    kn = A.kv_knn(d.x, d.y)
    return {"gemeinsam": (float(tafel[g, g]), inst.paar_punkte(g, g), [gemeinsam, gemeinsam]),
            "paar": (float(tafel[i, j]), inst.paar_punkte(i, j), list(paar)),
            "knn": (*inst.bewerte("knn", kn), [kn])}


def kv_ueberdeckung(inst, lam):
    d = inst.d
    r, _ = A.kv_radius(d.x, d.y, lam)
    fehler, n = inst.bewerte("ue", [r, lam])
    return (fehler, n, [r])


def kv_aufgabe(args):
    welt, seed, mit_ue, lam = args
    inst = Instanz(welt, seed)
    erg = kv_gegner(inst)
    if mit_ue:
        erg["ue"] = kv_ueberdeckung(inst, lam)
    return erg


def kv_welt(welt, std_wahl, pool):
    lam = std_wahl["ue"]["p"][1]
    ab = list(pool.map(kv_aufgabe, [(welt, s, False, lam) for s in seeds(C.ABSTIMM_WELT)]))
    mittel = {n: float(np.mean([e[n][0] for e in ab])) for n in ("gemeinsam", "paar")}
    return {"lam": lam,
            "ab": {n: r4(m) for n, m in mittel.items()},
            "gewaehlt": "gemeinsam" if mittel["gemeinsam"] <= mittel["paar"] else "paar",
            "mess": kv_messung(welt, lam, pool, C.MESS_WELT)}


def kv_messung(welt, lam, pool, satz):
    mess = list(pool.map(kv_aufgabe, [(welt, s, True, lam) for s in seeds(satz)]))
    return {n: {"fehler": [r4(e[n][0]) for e in mess], "punkte": [int(e[n][1]) for e in mess],
                "wahl": [e[n][2] for e in mess]} for n in ("ue", "gemeinsam", "paar", "knn")}


# --- B6: gleich gute Lösungen ---------------------------------------------------------------------------------------------------------------
def b6_aufgabe(args):
    seed, ue = args
    inst = Instanz("standard", seed)
    d = inst.d
    zentral = U.ueberdeckung(d.x, d.y, ue[0], ue[1])
    loesungen = A.alternativen(d.x, d.y, ue[0], ue[1], "1", "standard", seed, 0, C.ZIEHUNGEN)
    fehler = [inst.fehler(d.x[a.prototypen], d.y[a.prototypen]) for a in loesungen]
    for a in loesungen:
        assert abs(a.kosten - zentral.kosten) < 1e-9 and len(a.prototypen) == len(zentral.prototypen), (seed, "andere Kosten oder Anzahl")
    verschieden = len({tuple(sorted(a.prototypen.tolist())) for a in loesungen[:5]}) > 1
    return {"min": min(fehler), "mittel": float(np.mean(fehler)), "max": max(fehler),
            "zentral": inst.fehler(d.x[zentral.prototypen], d.y[zentral.prototypen]), "verschieden5": bool(verschieden),
            "alle_gleich20": bool(len({tuple(sorted(a.prototypen.tolist())) for a in loesungen}) == 1),
            "fehler_gleich20": bool(max(fehler) - min(fehler) < 1e-9)}


def b6(std_wahl, pool):
    erg = list(pool.map(b6_aufgabe, [(s, std_wahl["ue"]["p"]) for s in seeds(C.MESS)]))
    return {n: [e[n] if isinstance(e[n], bool) else r4(e[n]) for e in erg] for n in erg[0]}


# --- PAM gegen die exakte k-Medoids-Lösung ------------------------------------------------------------------------------------------------
def medoide_exakt(d, k):
    """p-Median als ganzzahliges Programm (nur hier als Probe, nicht in der App)."""
    n = len(d)
    ziel = np.concatenate([d.ravel(), np.zeros(n)])
    eins = sparse.hstack([sparse.kron(sparse.identity(n), np.ones((1, n))), sparse.csr_matrix((n, n))])
    kopplung = sparse.hstack([sparse.identity(n * n), -sparse.kron(np.ones((n, 1)), sparse.identity(n))])
    zahl = sparse.csr_matrix(np.concatenate([np.zeros(n * n), np.ones(n)])[None, :])
    res = optimize.milp(ziel * 1e4, constraints=[optimize.LinearConstraint(eins, lb=1, ub=1), optimize.LinearConstraint(kopplung, ub=0),
                                                 optimize.LinearConstraint(zahl, lb=k, ub=k)],
                        integrality=np.concatenate([np.zeros(n * n), np.ones(n)]), bounds=optimize.Bounds(0, 1),
                        options={"mip_rel_gap": 0.0})
    assert res.status == 0, res.message
    return [int(j) for j in np.flatnonzero(res.x[n * n:] > 0.5)]


def pam_aufgabe(args):
    seed, k = args
    inst = Instanz("standard", seed)
    x, y = inst.daten(True)
    gleich, verhaeltnis, idx_pam, idx_exakt = 0, [], [], []
    for klasse in (0, 1):
        eigen = np.flatnonzero(y == klasse)
        d = U.abstaende(x[eigen], x[eigen])
        mp, me = G.pam(d, k), medoide_exakt(d, k)
        vp, ve = d[:, mp].min(axis=1).sum(), d[:, me].min(axis=1).sum()
        assert ve <= vp + 1e-6
        gleich += int(vp <= ve + 1e-6)
        verhaeltnis.append(float(vp / ve))
        idx_pam += list(eigen[mp])
        idx_exakt += list(eigen[me])
    return {"gleich": gleich, "verhaeltnis": max(verhaeltnis),
            "fehler_pam": inst.fehler(x[idx_pam], y[idx_pam]), "fehler_exakt": inst.fehler(x[idx_exakt], y[idx_exakt])}


def pam_probe(std_wahl, pool):
    k = std_wahl["w_kmed"]["p"]
    erg = list(pool.map(pam_aufgabe, [(s, k) for s in seeds(C.PAM_PROBE)]))
    return {"k": k, "klassen": 2 * len(erg), "gleich": int(sum(e["gleich"] for e in erg)),
            "max_verhaeltnis": r4(max(e["verhaeltnis"] for e in erg)),
            "fehler_pam": [r4(e["fehler_pam"]) for e in erg], "fehler_exakt": [r4(e["fehler_exakt"]) for e in erg]}


# --- Preset-Seeds -----------------------------------------------------------------------------------------------------------------------
def preset_faelle(t):
    """Je Preset: (Welt, Funktion Instanz -> gepaarte Differenz, Median derselben Differenz in der eingefrorenen Reihe)."""
    std = t["abstimmung"]["standard"]["wahl"]
    faelle = {}

    def diff_standard(welt, erst, zweit):
        def f(seed):
            inst = Instanz(welt, seed)
            return inst.bewerte(*erst)[0] - inst.bewerte(*zweit)[0]
        return f

    b2 = t["standard"]["b2"]
    faelle["standard"] = ("standard", diff_standard("standard", ("ue", std["ue"]["p"]), ("w_kmed", std["w_kmed"]["p"])),
                          float(np.median(np.subtract(b2["ue"]["fehler"], b2["w_kmed"]["fehler"]))))
    for name, welt in (("pflicht", "standard"), ("pflicht_ohne", "ohne_rauschen")):
        reihe = t["b1"][f"{welt}|0|{C.DEFAULT_E1_RADIUS}"]
        faelle[name] = (welt, (lambda w: lambda seed: (lambda z: z[0] - z[3])(b1_fall(Instanz(w, seed), C.DEFAULT_E1_RADIUS, False)))(welt),
                        float(np.median(np.subtract(reihe["hart"], reihe["weich"]))))
    k11 = t["welten"]["k11"]["uebertragen"]
    faelle["k11"] = ("k11", diff_standard("k11", ("ue", std["ue"]["p"]), ("w_kmed", std["w_kmed"]["p"])),
                     float(np.median(np.subtract(k11["ue"]["fehler"], k11["w_kmed"]["fehler"]))))
    wahl = t["abstimmung"]["k28"]["wahl"]
    reihe = t["welten"]["k28"]["abgestimmt"]

    def fest(seed):
        inst = Instanz("k28", seed)
        i, j = (C.KS.index(k) for k in wahl["paar"]["p"])
        return inst.bewerte("ue", wahl["ue"]["p"])[0] - float(inst.paar_tafel()[i, j])

    faelle["k28"] = ("k28", fest, float(np.median(np.subtract(reihe["ue"]["fehler"], reihe["paar"]["fehler"]))))
    kv = t["kv"]["ring"]

    def selbstwahl(seed):
        e = kv_aufgabe(("ring", seed, True, kv["lam"]))
        return e["ue"][0] - e[kv["gewaehlt"]][0]

    faelle["ring"] = ("ring", selbstwahl, float(np.median(np.subtract(kv["mess"]["ue"]["fehler"], kv["mess"][kv["gewaehlt"]]["fehler"]))))
    return faelle


def presets(t):
    ergebnis = {}
    for name, (_, funktion, median) in preset_faelle(t).items():
        beste = None
        for seed in range(*C.PRESET_SUCHE):
            wert = funktion(seed)
            abstand = abs(wert - median)
            if beste is None or abstand < beste[0] - 1e-9:
                beste = (abstand, seed, wert)
        ergebnis[name] = {"seed": beste[1], "median": r4(median), "differenz": r4(beste[2])}
    return ergebnis


# --- Ablauf -------------------------------------------------------------------------------------------------------------------------------
def teil_namen():
    return (["abstimmung_standard"] + [f"abstimmung_{w}" for w in C.WELTEN if w != "standard"]
            + ["mess_standard", "frisch", "b1_standard", "b1_ohne_rauschen"] + [f"welt_{w}" for w in C.WELTEN]
            + [f"kv_{w}" for w in C.KV_WELTEN] + [f"zweit_welt_{w}" for w in C.WELTEN] + [f"zweit_kv_{w}" for w in C.KV_WELTEN]
            + ["b6", "pam"])


def lies_teil(name):
    return json.loads((TEILE / f"{name}.json").read_text(encoding="utf-8"))


def rechne_teil(name, pool):
    if name.startswith("abstimmung_"):
        return abstimmung(name[len("abstimmung_"):], pool)
    std = lies_teil("abstimmung_standard")["wahl"]
    if name == "mess_standard":
        return messung_standard(std, pool)
    if name == "frisch":
        return frisch(std, pool)
    if name.startswith("b1_"):
        return b1(name[3:], pool)
    if name.startswith("welt_"):
        welt = name[5:]
        return welt_messung(welt, std, lies_teil(f"abstimmung_{welt}")["wahl"], pool)
    if name.startswith("kv_"):
        return kv_welt(name[3:], std, pool)
    if name.startswith("zweit_welt_"):
        welt = name[len("zweit_welt_"):]
        return welt_messung(welt, std, lies_teil(f"abstimmung_{welt}")["wahl"], pool, C.ZWEIT_WELT)
    if name.startswith("zweit_kv_"):
        welt = name[len("zweit_kv_"):]
        return kv_messung(welt, std["ue"]["p"][1], pool, C.ZWEIT_WELT)
    if name == "b6":
        return b6(std, pool)
    if name == "pam":
        return pam_probe(std, pool)
    raise ValueError(name)


def rechne(namen, nur_fehlende=False):
    TEILE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=PROZESSE) as pool:
        for name in namen:
            pfad = TEILE / f"{name}.json"
            if nur_fehlende and pfad.exists():
                continue
            start = time.perf_counter()
            wert = rechne_teil(name, pool)
            pfad.write_text(json.dumps(wert), encoding="utf-8")
            print(f"{name} fertig nach {time.perf_counter() - start:.0f} s", flush=True)


def zusammen():
    t = {"abstimmung": {w: lies_teil(f"abstimmung_{w}") for w in C.WELTEN}, "standard": lies_teil("mess_standard"),
         "frisch": lies_teil("frisch"), "b1": {**lies_teil("b1_standard"), **lies_teil("b1_ohne_rauschen")},
         "welten": {w: lies_teil(f"welt_{w}") for w in C.WELTEN}, "kv": {w: lies_teil(f"kv_{w}") for w in C.KV_WELTEN},
         "zweit": {"welten": {w: lies_teil(f"zweit_welt_{w}") for w in C.WELTEN},
                   "kv": {w: lies_teil(f"zweit_kv_{w}") for w in C.KV_WELTEN}},
         "b6": lies_teil("b6"), "pam": lies_teil("pam")}
    t["presets"] = presets(t)
    schreibe(t)
    print("Preset-Seeds:", {n: p["seed"] for n, p in t["presets"].items()}, flush=True)


def schreibe(t):
    ZIEL.write_text(json.dumps(t, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


# --- Rasterrand -----------------------------------------------------------------------------------------------------------------------------
def rand_befunde(abstimm: dict) -> list[str]:
    """Gewählte Einstellungen am Rand ihres Rasters, die nach der Rasterregel eine Verlängerung verlangen (λ ist davon ausgenommen).

    `abstimm`: {Welt: Ergebnis von `abstimmung`}. Begründeter Rand: k = 1 bei k-Medoids und k-Means; w_1nn ist keine Wahl."""
    befunde = []
    for welt, a in abstimm.items():
        for v, w in a["wahl"].items():
            kern = v[2:] if v.startswith("w_") else v
            if v == "w_1nn":
                continue
            if v == "paar":
                if C.KS[-1] in w["p"]:
                    befunde.append(f"{welt}/paar: {w['p']} am oberen Rand von k")
                continue
            if kern.startswith("ue"):
                if w["p"][0] in (C.RADIEN[0], C.RADIEN[-1]):
                    befunde.append(f"{welt}/{v}: Radius {w['p'][0]} am Rand")
            elif kern == "knn":
                if w["p"] in (C.KNN[0], C.KNN[-1]):
                    befunde.append(f"{welt}/{v}: k = {w['p']} am Rand")
            elif w["p"] == C.KS[-1]:
                befunde.append(f"{welt}/{v}: k = {w['p']} am oberen Rand")
    return befunde


def lambda_rand(abstimm: dict) -> list[str]:
    """Nur zur Auskunft: Überdeckungs-Fassungen, deren λ am Rand von (0,5 / 1 / 2) gewählt ist (λ wird nach der Regel nicht verlängert)."""
    return [f"{welt}/{v}: λ {w['p'][1]}" for welt, a in abstimm.items() for v, w in a["wahl"].items()
            if v != "paar" and v.replace("w_", "", 1).startswith("ue") and w["p"][1] in (C.LAMBDAS[0], C.LAMBDAS[-1])]


# --- Prüflauf -----------------------------------------------------------------------------------------------------------------------------
BAND_FEHLER = 0.5          # Fehlerpunkte: andere Plattformen und Löserstände dürfen unter gleich teuren Lösungen anders wählen


def check() -> list[str]:
    """Rechnet eine feste Teilmenge neu. Fehlerwerte als Band, Wahl der Einstellungen als Folgerung aus den gespeicherten Mitteln."""
    t = json.loads(ZIEL.read_text(encoding="utf-8"))
    abweichungen, zahl = [], 0

    def vergleiche(ort, neu, alt, band=BAND_FEHLER):
        nonlocal zahl
        zahl += 1
        if abs(float(neu) - float(alt)) > band:
            abweichungen.append(f"{ort}: neu {neu}, Tabelle {alt}")

    for befund in rand_befunde(t["abstimmung"]):
        abweichungen.append(f"Rasterrand: {befund}")
    for welt, a in t["abstimmung"].items():
        for v, w in a["wahl"].items():
            if v == "paar":
                continue
            zahl += 1
            if v != "w_1nn" and [e[0] for e in w["raster"]] != [list(e) if isinstance(e, tuple) else e for e in raster(v)]:
                abweichungen.append(f"Raster {welt}/{v}: gespeichert ist ein anderes Raster als in ptw_constants")
            bester = min(range(len(w["raster"])), key=lambda i: (w["raster"][i][1], w["raster"][i][2], i))
            zahl += 1
            if w["raster"][bester][0] != w["p"]:
                abweichungen.append(f"Wahl {welt}/{v}: gespeichert {w['p']}, aus den Mitteln {w['raster'][bester][0]}")
    std = t["abstimmung"]["standard"]["wahl"]
    liste = {**standard_verfahren(std), **{f"kurve:{n}": w for n, w in kurve_liste(std).items()}}
    for i, seed in enumerate(seeds(C.MESS)[:2]):
        neu = mess_aufgabe(("standard", seed, liste))
        for name, wert in neu.items():
            block = t["standard"]["b3"][name[6:]] if name.startswith("kurve:") else t["standard"]["b2"][name]
            vergleiche(f"standard {seed} {name}", wert[0], block["fehler"][i])
    for welt in C.E1_WELTEN:
        neu = b1_aufgabe((welt, C.MESS[0]))
        for k, zeile in neu.items():
            for spalte, name in enumerate(B1_SPALTEN):
                if not name.endswith("_n"):
                    vergleiche(f"b1 {welt} {k} {name}", zeile[spalte], t["b1"][f"{welt}|{k}"][name][0])
    for welt in C.WELTEN:
        wahl = t["abstimmung"][welt]["wahl"]
        uebertragen, abgestimmt = welt_listen(std, wahl)
        a, b = welt_aufgabe((welt, C.MESS_WELT[0], uebertragen, abgestimmt, wahl["paar"]["p"]))
        for art, neu in (("uebertragen", a), ("abgestimmt", b)):
            for name, wert in neu.items():
                vergleiche(f"welt {welt} {art} {name}", wert[0], t["welten"][welt][art][name]["fehler"][0])
    for welt in C.KV_WELTEN:
        neu = kv_aufgabe((welt, C.MESS_WELT[0], True, t["kv"][welt]["lam"]))
        for name, wert in neu.items():
            vergleiche(f"kv {welt} {name}", wert[0], t["kv"][welt]["mess"][name]["fehler"][0])
    for welt in C.WELTEN:
        wahl = t["abstimmung"][welt]["wahl"]
        uebertragen, abgestimmt = welt_listen(std, wahl)
        _, b = welt_aufgabe((welt, C.ZWEIT_WELT[0], uebertragen, abgestimmt, wahl["paar"]["p"]))
        for name, wert in b.items():
            vergleiche(f"zweiter Satz {welt} {name}", wert[0], t["zweit"]["welten"][welt]["abgestimmt"][name]["fehler"][0])
    for welt in C.KV_WELTEN:
        neu = kv_aufgabe((welt, C.ZWEIT_WELT[0], True, t["kv"][welt]["lam"]))
        for name, wert in neu.items():
            vergleiche(f"zweiter Satz kv {welt} {name}", wert[0], t["zweit"]["kv"][welt][name]["fehler"][0])
    neu = mess_aufgabe(("standard", C.FRISCH[0], {n: (n, std[n]["p"]) for n in ("ue", "w_kmed", "knn")}))
    for name, wert in neu.items():
        vergleiche(f"frisch {name}", wert[0], t["frisch"][name]["fehler"][0])
    neu = b6_aufgabe((C.MESS[0], std["ue"]["p"]))
    for name in ("min", "mittel", "max", "zentral"):
        vergleiche(f"b6 {name}", neu[name], t["b6"][name][0], 1.5)
    neu = pam_aufgabe((C.PAM_PROBE[0], t["pam"]["k"]))
    vergleiche("pam fehler_pam", neu["fehler_pam"], t["pam"]["fehler_pam"][0])
    vergleiche("pam fehler_exakt", neu["fehler_exakt"], t["pam"]["fehler_exakt"][0])
    for welt, kv in t["kv"].items():
        zahl += 1
        if kv["gewaehlt"] != ("gemeinsam" if kv["ab"]["gemeinsam"] <= kv["ab"]["paar"] else "paar"):
            abweichungen.append(f"Gegnerfassung {welt} passt nicht zu den Abstimm-Mitteln")
    print(f"--check: {zahl} Vergleiche, {len(abweichungen)} Abweichungen", flush=True)
    return abweichungen


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")                              # Windows-Konsole: λ und Umlaute
    parser = argparse.ArgumentParser()
    parser.add_argument("--alle", action="store_true")
    parser.add_argument("--fehlende", action="store_true", help="mit --alle: vorhandene Teile nicht neu rechnen")
    parser.add_argument("--teile", nargs="*")
    parser.add_argument("--zusammen", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rand", action="store_true", help="gerechnete Abstimm-Teile auf Wahlen am Rasterrand prüfen")
    args = parser.parse_args()
    if args.rand:
        abstimm = {w: lies_teil(f"abstimmung_{w}") for w in C.WELTEN if (TEILE / f"abstimmung_{w}.json").exists()}
        befunde = rand_befunde(abstimm)
        print(f"{len(abstimm)} Welten abgestimmt; Verlängerung verlangt: {befunde or 'nirgends'}")
        print(f"λ am Rand (nicht verlängert): {lambda_rand(abstimm)}")
        sys.exit(1 if befunde else 0)
    if args.check:
        abweichungen = check()
        for a in abweichungen:
            print("  " + a)
        sys.exit(1 if abweichungen else 0)
    if args.alle:
        rechne(teil_namen(), nur_fehlende=args.fehlende)
        zusammen()
    elif args.teile:
        rechne(args.teile)
    elif args.zusammen:
        zusammen()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
