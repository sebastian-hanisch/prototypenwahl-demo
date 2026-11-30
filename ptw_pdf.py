"""PDF-Bericht zur angezeigten Instanz (fpdf2, Kernschriften: Umlaute sind möglich, Gedankenstrich und Eurozeichen nicht)."""

from fpdf import FPDF

import ptw_constants as C
import ptw_evaluation as ev


def _text(s: str) -> str:
    """Zeichen, die die Kernschriften nicht kennen, durch einfache ersetzen."""
    ersatz = {"–": "-", "—": "-", "„": '"', "“": '"', "”": '"', "‚": "'", "‘": "'", "’": "'", "λ": "lambda", "≤": "<=", "≥": ">=", "→": "->",
              "−": "-", "…": "...", "·": "-", "€": "EUR"}
    for alt, neu in ersatz.items():
        s = s.replace(alt, neu)
    return s


def bericht(analyse: ev.Analyse, welt: str, seed: int, r: float, lam: float, grund: str) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()

    def zeile(text, stil="", groesse=10, abstand=6):
        pdf.set_font("Helvetica", stil, groesse)
        pdf.multi_cell(0, abstand, _text(text), new_x="LMARGIN", new_y="NEXT")

    zeile("Prototypenwahl als Mengenüberdeckung: Bericht zu einer Instanz", "B", 14, 8)
    zeile("Erfundene Daten (zwei Klassen in der Ebene).")
    pdf.ln(2)
    zeile("Einstellung", "B", 11)
    zeile(f"Welt: {C.WELTEN[welt]['name']}; Zufalls-Seed der Instanz: {seed}; Radius: {ev.radius_text(r)}; lambda: {ev.zahl(lam, 1)}; Grundkosten: {grund}")
    pdf.ln(2)
    zeile("Ergebnis auf dieser Instanz", "B", 11)
    a, b = analyse.loesung.je_klasse()
    zeile(f"Testfehler (2000 Testpunkte): {ev.zahl(analyse.fehler)} %; Prototypen: {a + b} (Klasse A: {a}, Klasse B: {b})")
    zeile(f"Kosten laut Modell: {ev.zahl(analyse.loesung.kosten)} = Grundkosten {ev.zahl(analyse.grundkosten)} + Strafe {ev.zahl(analyse.strafe)} "
          f"({analyse.fremde} fremde Punkte in Radien) + offene Punkte {ev.zahl(analyse.offen_kosten)} ({analyse.offen} offen)")
    if any(analyse.medoid_ersatz):
        zeile("Mindestens eine Klasse bekam keinen Prototyp und wird durch ihren Medoid vertreten (nicht in den Kosten).")
    pdf.ln(2)
    zeile("Eingefrorene Messreihe (Standardwelt, 200 Instanzen, auf anderen Instanzen abgestimmt)", "B", 11)
    for name in ("ue", "w_kmed", "w_kmeans", "knn"):
        z = ev.b2_zeile(name)
        zusatz = "" if z["paar"] is None else f"; Überdeckung minus dieses Verfahren {ev.vz(z['paar'].mittel)} Punkte (95 %: {ev.intervall(z['paar'])})"
        zweit = None if z["paar"] is None else ev.zweiter_satz_standard(name)
        if zweit is not None:
            zusatz += f", auf dem zweiten Messsatz {ev.vz(zweit.mittel)} ({ev.intervall(zweit)})"
        elif z["paar"] is not None:
            zusatz += ", nur ein Messsatz"
        zeile(f"{z['titel']}: {ev.zahl(z['mittel'])} % mit {ev.zahl(z['punkte'], 1)} Punkten ({ev.einstellung_text(name, ev.b2_einstellung(name))}){zusatz}")
    zeile("Die Intervalle sind nicht für Mehrfachvergleiche korrigiert.")
    pdf.ln(2)
    zeile("Eine bewiesen kleinste Auswahl ist optimal für die Kosten des Modells, nicht für den Testfehler.", "I")
    return bytes(pdf.output())
