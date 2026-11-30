"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird.

Sieben Punkte auf einer Geraden, Radius 2: Klasse A bei 1, 2, 3 und (falsch beschriftet) 8, Klasse B bei 7, 9, 10."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))
sys.path.insert(0, str(WURZEL / "tools"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def gerade():
    """(x, y): Punkte (Position, 0) in der Reihenfolge A = 1, 2, 3, 8 und B = 7, 9, 10."""
    x = np.array([[float(p), 0.0] for p in (1, 2, 3, 8, 7, 9, 10)])
    return x, np.array([0, 0, 0, 0, 1, 1, 1])
