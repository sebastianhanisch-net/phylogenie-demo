"""Gemeinsame Fixtures: das Vier-Arten-Handbeispiel (p = 1, q = m = 1/10), an dem jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phy_kleinfall import abstaende_vier  # noqa: E402


@pytest.fixture
def h1():
    """Vier Arten A, B, C, D; wahrer Baum AB|CD, lange Äste p = 1 an A und C, kurze q = 1/10 an B und D, innere Kante m = 1/10 (im Code i).
    Von Hand: AB = CD = 11/10, AC = 21/10, BD = 3/10, AD = BC = 6/5 (Summen 11/5, 12/5, 12/5)."""
    p, q, i = Fraction(1), Fraction(1, 10), Fraction(1, 10)
    return abstaende_vier(p, q, i)
