"""Konstanten: Welten, Raster, Regler-Grenzen, Instanzsätze, Farben und Presets."""

# --- Erzeuger -------------------------------------------------------------------------------------------------------------------------------
SIGMA = 0.08                        # Gauß-Streuung der Klumpen
RING_RADIUS = 0.32                  # Radius des Rings (Klasse 1)
RING_SIGMA = (0.12, 0.06)           # Streuung je Klasse in der Ring-Welt
N_TEST = 2000

WELTEN = {
    "standard": {"name": "Standard (3 + 3 Klumpen)", "klumpen": (3, 3), "rauschen": 0.1, "train": 150, "ring": False},
    "k11": {"name": "1 + 1 Klumpen", "klumpen": (1, 1), "rauschen": 0.1, "train": 150, "ring": False},
    "k66": {"name": "6 + 6 Klumpen", "klumpen": (6, 6), "rauschen": 0.1, "train": 150, "ring": False},
    "k28": {"name": "2 gegen 8 Klumpen", "klumpen": (2, 8), "rauschen": 0.1, "train": 150, "ring": False},
    "ring": {"name": "Ring um einen Klumpen", "klumpen": (1, 1), "rauschen": 0.1, "train": 150, "ring": True},
    "ohne_rauschen": {"name": "ohne vertauschte Labels", "klumpen": (3, 3), "rauschen": 0.0, "train": 150, "ring": False},
    "rauschen20": {"name": "20 % vertauschte Labels", "klumpen": (3, 3), "rauschen": 0.2, "train": 150, "ring": False},
    "p450": {"name": "450 Trainingspunkte", "klumpen": (3, 3), "rauschen": 0.1, "train": 450, "ring": False},
}
WELT_NUMMER = {welt: nummer for nummer, welt in enumerate(WELTEN)}
KV_WELTEN = ("standard", "k11", "k66", "k28", "ring")   # Welten, in denen auch die Kreuzvalidierung je Instanz gemessen ist

# --- Raster ---------------------------------------------------------------------------------------------------------------------------------
# Rasterregel (am 30.11.2026 vor der Neumessung festgelegt, siehe auch tools/ptw_make_tables.py):
# Der Radius läuft in gleich großen Schritten von 0,015 ab 0,08 bis zum letzten Gitterwert unter 0,30; dazu kommen alle Radien des früheren
# groben Rasters (damit dessen Werte enthalten bleiben, auch 0,30). Liegt eine auf den Abstimm-Instanzen gewählte Einstellung am Rand, wird
# das Raster dort mit demselben Schritt verlängert (entschieden nur auf den Abstimm-Instanzen). Dasselbe Raster nutzt die Kreuzvalidierung
# je Instanz. Die Strafwerte λ bleiben unverändert, damit sich beim Radius nur eine Sache ändert.
RADIUS_START = 0.08
RADIUS_SCHRITT = 0.015
RADIUS_ENDE = 0.30
RADIEN_GROB = (0.08, 0.12, 0.15, 0.18, 0.21, 0.25, 0.30)      # früheres Raster; Teilmenge von RADIEN
RADIEN = tuple(sorted({round(RADIUS_START + i * RADIUS_SCHRITT, 3) for i in range(int((RADIUS_ENDE - RADIUS_START) / RADIUS_SCHRITT) + 1)}
                      | set(RADIEN_GROB)))
LAMBDAS = (0.5, 1.0, 2.0)
GRUND = ("1", "1/n")
KS = tuple(range(1, 15))            # Zahl der Medoide bzw. Mittelwerte je Klasse; 1 ist der kleinstmögliche Wert
# k von k-NN: dieselbe Randregel. Das frühere Raster endete bei 45, und auf den Abstimm-Instanzen zweier Datenarten (1 + 1, 450 Punkte) war
# 45 gewählt; deshalb ist es um 63 und 89 verlängert (ungerade Zahlen, Abstand je rund Faktor 1,4).
KNN = (1, 3, 5, 9, 15, 21, 31, 45, 63, 89)
E1_RADIEN = (0.08, 0.12, 0.18, 0.25)
E1_LAMBDA = 1.0
E1_WELTEN = ("standard", "ohne_rauschen")

# --- Instanzsätze (Zufalls-Seeds) -------------------------------------------------------------------------------------------------------
ABSTIMM_STANDARD = (100, 200)       # halboffen: Einstellungen der Standardwelt
ABSTIMM_WELT = (100, 160)           # Einstellungen der übrigen Welten und Wahl der Gegnerfassung bei Kreuzvalidierung
MESS = (200, 400)                   # Messung Standardwelt (B1, B2, B3, B6)
MESS_WELT = (200, 300)              # Messung je Welt (feste Einstellungen und Kreuzvalidierung)
FRISCH = (400, 600)                 # zweiter, unabhängiger Messsatz der Standardwelt
ZWEIT_WELT = (300, 400)             # zweiter, unabhängiger Messsatz je Welt (feste Einstellungen und Kreuzvalidierung)
PAM_PROBE = (200, 260)
PRESET_SUCHE = (0, 100)

# --- Verfahren --------------------------------------------------------------------------------------------------------------------------
WILSON_NACHBARN = 3
KMEANS_STARTS = 5
KMEANS_SCHRITTE = 100
KMEANS_SEEDBASIS = 77_000_000
FALTEN = 5
KNOTENBUDGET = 200_000              # Knotengrenze je HiGHS-Lauf; ohne Beweis wird keine Lösung als Optimum gezeigt
ZIEHUNGEN = 20
ZIEHSEED_MAX = 99
SCHWELLE_KEIN_EFFEKT = 1.0          # Fehlerpunkte: darunter meldet Experiment 1 „ändert wenig“

# --- Regler ---------------------------------------------------------------------------------------------------------------------------------
SEED_MAX = 199
DEFAULT_WELT = "standard"
DEFAULT_RADIUS = 0.17               # auf den Abstimm-Instanzen der Standardwelt gewählt (tests/test_presets.py vergleicht mit der Tabelle)
DEFAULT_LAMBDA = 1.0
DEFAULT_GRUND = "1"
DEFAULT_E1_WELT = "standard"
DEFAULT_E1_PFLICHT = False
DEFAULT_E1_RADIUS = 0.18
DEFAULT_E1_BEREINIGT = False
DEFAULT_E4_WELT = "standard"
ARTEN = ("uebertragen", "fest", "kv")
ART_NAMEN = {"uebertragen": "aus der Standardwelt übertragen", "fest": "je Welt fest abgestimmt", "kv": "Kreuzvalidierung je Instanz"}
DEFAULT_E4_ART = "fest"
E3_VERFAHREN = ("k-Medoids", "k-Means", "k-NN", "Überdeckung (Variante)")
DEFAULT_E3_VERFAHREN = "k-Medoids"
DEFAULT_E3_BEREINIGT = True

# --- Farben ---------------------------------------------------------------------------------------------------------------------------------
FARBEN = ("#1f77b4", "#e6761a")             # Klasse A (blau), Klasse B (orange)
FLAECHEN = ("rgba(31,119,180,0.13)", "rgba(230,118,26,0.13)")
KLASSEN = ("A", "B")
FARBE_KIPPT = "#7b2d8e"

# --- Presets ------------------------------------------------------------------------------------------------------------------------------
# Die Zufalls-Seeds der Presets wählt tools/ptw_make_tables.py nach einer festen Regel: unter den Seeds 0 bis 99 der kleinste, dessen
# gepaarte Differenz dem Median der eingefrorenen Messreihe am nächsten liegt (kein Vorzeige-Seed).
_STANDARD = {"welt": "standard", "seed": 0, "radius": DEFAULT_RADIUS, "lam": DEFAULT_LAMBDA, "grund": DEFAULT_GRUND,
             "e1_welt": DEFAULT_E1_WELT, "e1_pflicht": DEFAULT_E1_PFLICHT, "e1_radius": DEFAULT_E1_RADIUS, "e1_rein": DEFAULT_E1_BEREINIGT,
             "e4_welt": DEFAULT_E4_WELT, "e4_art": DEFAULT_E4_ART}
PRESET_SEEDS = {"standard": 67, "pflicht": 97, "pflicht_ohne": 30, "k11": 3, "k28": 5, "ring": 7}


def _preset(schluessel, **werte):
    return {**_STANDARD, "seed": PRESET_SEEDS[schluessel], **werte}


PRESETS = {
    "Standardwelt": _preset("standard"),
    "Jeder Punkt gedeckt": _preset("pflicht", e1_pflicht=True),
    "Derselbe Zwang ohne falsche Labels": _preset("pflicht_ohne", welt="ohne_rauschen", e1_welt="ohne_rauschen", e1_pflicht=True),
    "Je ein Klumpen": _preset("k11", welt="k11", e4_welt="k11", e4_art="uebertragen"),
    "Zwei gegen acht": _preset("k28", welt="k28", e4_welt="k28"),
    "Ring": _preset("ring", welt="ring", e4_welt="ring", e4_art="kv"),
}
PRESET_SCHLUESSEL = dict(zip(PRESETS, PRESET_SEEDS))
DEFAULT_SEED = PRESET_SEEDS["standard"]
PRESET_HELP = {
    "Standardwelt": "3 + 3 Klumpen, 10 % vertauschte Labels, Radius und Strafe auf getrennten Instanzen abgestimmt. Zum Vergleich mit den Gegnern: Experiment 2.",
    "Jeder Punkt gedeckt": "Experiment 1: jeder Trainingspunkt muss gedeckt sein (Radius 0,18, Strafe 1), Standardwelt mit 10 % vertauschten Labels.",
    "Derselbe Zwang ohne falsche Labels": "Experiment 1 in der Welt ohne vertauschte Labels: dieselbe Deckpflicht, viel kleinerer Abstand zum Auslassen.",
    "Je ein Klumpen": "1 + 1 Klumpen, Experiment 3 mit der aus der Standardwelt übertragenen Einstellung.",
    "Zwei gegen acht": "Ungleich viele Klumpen je Klasse, Experiment 3 mit je Welt fest abgestimmten Einstellungen.",
    "Ring": "Ring um einen Klumpen, Experiment 3 mit Kreuzvalidierung je Instanz: Hier liegt die Überdeckung auf beiden Messsätzen vor dem gewählten k-Medoids-Gegner. Gegen k-NN und gegen k-Medoids mit fest gewählten Zahlen ist nichts nachweisbar (Gegenprobe unter dem Verdikt).",
}
