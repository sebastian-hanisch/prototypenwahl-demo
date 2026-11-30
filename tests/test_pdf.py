"""PDF-Bericht: entsteht auch mit Umlauten, Medoid-Ersatz und den Grundkosten 1/n."""

import pytest

import ptw_evaluation as ev
import ptw_pdf


@pytest.mark.parametrize("r, grund", [(0.18, "1"), (0.08, "1/n")])
def test_bericht_ist_ein_pdf(r, grund):
    daten = ptw_pdf.bericht(ev.analysiere("standard", 1, r, 2.0, grund), "standard", 1, r, 2.0, grund)
    assert daten[:5] == b"%PDF-" and len(daten) > 1500


def test_zeichen_ausserhalb_der_kernschriften_werden_ersetzt():
    text = ptw_pdf._text("a – b „c“ λ → 5 € Überdeckung")
    text.encode("latin-1")
    assert "Überdeckung" in text and "EUR" in text and "lambda" in text
