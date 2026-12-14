"""Maße für Bäume ohne Wurzel: Splits, Robinson–Foulds-Abstand, Zahl der Topologien, Vierpunktbedingung.

Zählweise (immer genannt): Blätter beschriftet (die Arten haben Namen), innere Knoten nicht, ohne Wurzel, binär. Ein **Split** ist die Zweiteilung der Blätter
durch eine innere Kante; er wird als Bitmaske der Seite OHNE Blatt 0 geschrieben (Bit 0 ist nie gesetzt), triviale Splits (ein einzelnes Blatt) zählen nicht.
Ein binärer Baum mit n Blättern hat n − 3 Splits."""

import itertools
import math
from fractions import Fraction
from functools import lru_cache

import numpy as np


def norm_split(mask: int, n: int):
    """Normierte Form des Splits mit der Seite `mask` (ohne Blatt 0); None für einen trivialen Split (eine Seite hat höchstens ein Blatt)."""
    full = (1 << n) - 1
    if mask & 1:
        mask = full ^ mask
    pc = bin(mask).count("1")
    return None if (pc <= 1 or pc >= n - 1) else mask


def doppelfakultaet(k: int) -> int:
    """k!! = k (k − 2) (k − 4) ⋯; 1 für k ≤ 1."""
    r = 1
    while k > 1:
        r *= k
        k -= 2
    return r


def anzahl_topologien(n: int) -> int:
    """Zahl der binären Topologien ohne Wurzel auf n beschrifteten Blättern, (2n − 5)!! (n ≥ 3): 3, 15, 105, 945 für n = 4 bis 7. Nicht n^(n−2) (das zählt beschriftete Bäume)."""
    return doppelfakultaet(2 * n - 5)


def anzahl_splits_moeglich(n: int) -> int:
    """Zahl der nichttrivialen Splits überhaupt: 2^(n−1) − n − 1."""
    return 2 ** (n - 1) - n - 1


def rf(a, b) -> int:
    """Robinson–Foulds-Abstand: Zahl der Splits, die nur einer der beiden Bäume hat."""
    return len(set(a) ^ set(b))


def rf_normiert(a, b, n: int) -> float:
    """RF geteilt durch 2 (n − 3), den größten möglichen Wert zweier binärer Bäume: 0 gleich, 1 kein gemeinsamer Split."""
    return rf(a, b) / (2.0 * (n - 3))


def erwarteter_rf_normiert(n: int) -> Fraction:
    """Erwarteter normierter RF-Abstand zweier unabhängiger, gleichverteilter binärer Topologien auf n beschrifteten Blättern, exakt (n ≥ 4).

    P(ein fester Split gehört zum Baum) hängt nur von der Größe a der kleineren Seite ab: (2a − 3)!! (2(n − a) − 3)!! / (2n − 5)!!. Die Zahl gemeinsamer Splits zweier
    unabhängiger Bäume hat den Erwartungswert Σ_Splits P²; der erwartete normierte Abstand ist 1 − Σ P² / (n − 3)."""
    gesamt = Fraction(anzahl_topologien(n))
    gemeinsam = Fraction(0)
    for a in range(2, n // 2 + 1):
        anzahl = math.comb(n, a) if 2 * a != n else math.comb(n, a) // 2
        p = Fraction(doppelfakultaet(2 * a - 3) * doppelfakultaet(2 * (n - a) - 3)) / gesamt
        gemeinsam += anzahl * p * p
    return 1 - gemeinsam / (n - 3)


# ------------------------------------------------------------------------------------------------------------------------ Vierpunktbedingung
def vierpunkt_erfuellt(D, a, b, c, d, tol=0):
    """Vierpunktbedingung für die Arten a, b, c, d: von den drei Paarsummen d(a,b)+d(c,d), d(a,c)+d(b,d), d(a,d)+d(b,c) sind die zwei größten gleich (bis auf `tol`)."""
    s = sorted([D[a][b] + D[c][d], D[a][c] + D[b][d], D[a][d] + D[b][c]])
    return s[2] - s[1] <= tol


@lru_cache(maxsize=None)
def vierlinge(n: int) -> np.ndarray:
    """Alle Vierlinge (4 verschiedene Arten) als Feld (C(n,4), 4)."""
    return np.array(list(itertools.combinations(range(n), 4)), dtype=np.int64)


def verletzte_vierlinge(E: np.ndarray, schwelle: np.ndarray) -> np.ndarray:
    """Zahl der Vierlinge je Lauf, bei denen die zwei größten Paarsummen um MEHR als `schwelle` (je Lauf) auseinanderliegen.

    E: Feld (Läufe, n, n); schwelle: Feld (Läufe,)."""
    q = vierlinge(E.shape[1])
    a, b, c, d = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    s = np.stack([E[:, a, b] + E[:, c, d], E[:, a, c] + E[:, b, d], E[:, a, d] + E[:, b, c]], axis=2)
    s.sort(axis=2)
    luecke = s[:, :, 2] - s[:, :, 1]
    return (luecke > schwelle[:, None]).sum(axis=1)
