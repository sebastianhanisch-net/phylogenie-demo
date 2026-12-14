"""Kennzahlen einer Messzelle aus den ganzzahligen Summen: Genauigkeit, Standardfehler, gepaarte Differenz, falsche Splits.

Alle Standardfehler (SE) sind Standardfehler des Mittels über die R Läufe der Zelle. „Belegt“ heißt: Betrag der Differenz mindestens 2 SE (Schwelle vor den Läufen festgelegt).
Gepaart: je Lauf d = (NJ richtig) − (UPGMA richtig) ∈ {−1, 0, +1}; die Differenz der Genauigkeiten ist das Mittel der d, ihr SE die Streuung der d geteilt durch √R."""

import math
from dataclasses import dataclass

from phy_masse import erwarteter_rf_normiert
from phy_messung import Ergebnis

BELEGT_AB_SE = 2.0


def se_anteil(k: int, R: int) -> float:
    """SE eines Anteils k/R: √(p(1 − p)/R)."""
    p = k / R
    return math.sqrt(p * (1 - p) / R)


def se_mittel(summe: int, summe2: int, R: int) -> float:
    """SE des Mittels aus Summe und Summe der Quadrate (ganzzahlig), Stichprobenvarianz mit R − 1."""
    if R < 2:
        return 0.0
    var = (summe2 - summe * summe / R) / (R - 1)
    return math.sqrt(max(var, 0.0) / R)


def z_wert(diff: float, se: float) -> float:
    if se > 0:
        return diff / se
    return 0.0 if diff == 0 else math.copysign(math.inf, diff)


@dataclass(frozen=True)
class Stat:
    R: int
    n: int
    acc_u: float
    acc_n: float
    se_u: float
    se_n: float
    diff: float          # NJ − UPGMA (Genauigkeit)
    se_diff: float
    z: float
    beide: int
    nur_u: int
    nur_n: int
    keiner: int
    m_u: float           # mittlere Zahl fehlender Splits
    m_n: float
    falsch_u: float      # mittlerer Anteil falscher Splits (normiert, m ÷ (n − 3))
    falsch_n: float
    se_falsch_u: float
    se_falsch_n: float
    falsch_zufall: float  # erwarteter Anteil falscher Splits eines gleichverteilten Zufallsbaums (Formel)
    diff_falsch: float    # NJ − UPGMA (Anteil falscher Splits)
    se_diff_falsch: float
    gesaettigt: int

    @property
    def belegt(self) -> bool:
        return abs(self.z) >= BELEGT_AB_SE

    @property
    def gleich(self) -> bool:
        """Beide Verfahren in jedem Lauf gleich oft richtig: kein einziger Lauf mit Unterschied."""
        return self.nur_u == 0 and self.nur_n == 0

    @property
    def urteil(self) -> str:
        """'gleich', 'UPGMA vorn', 'NJ vorn' oder 'innerhalb der Streuung'."""
        if self.gleich:
            return "gleich"
        if self.belegt:
            return "UPGMA vorn" if self.diff < 0 else "NJ vorn"
        return "innerhalb der Streuung"


def statistik(res: Ergebnis) -> Stat:
    R, n = res.R, res.zelle.n
    d_summe = res.nur_n - res.nur_u
    d_summe2 = res.nur_n + res.nur_u
    diff = d_summe / R
    se_diff = se_mittel(d_summe, d_summe2, R)
    nz = n - 3
    return Stat(
        R=R, n=n,
        acc_u=res.richtig_u / R, acc_n=res.richtig_n / R,
        se_u=se_anteil(res.richtig_u, R), se_n=se_anteil(res.richtig_n, R),
        diff=diff, se_diff=se_diff, z=z_wert(diff, se_diff),
        beide=res.beide, nur_u=res.nur_u, nur_n=res.nur_n, keiner=res.keiner,
        m_u=res.m_u / R, m_n=res.m_n / R,
        falsch_u=res.m_u / R / nz, falsch_n=res.m_n / R / nz,
        se_falsch_u=se_mittel(res.m_u, res.m2_u, R) / nz, se_falsch_n=se_mittel(res.m_n, res.m2_n, R) / nz,
        falsch_zufall=float(erwarteter_rf_normiert(n)),
        diff_falsch=res.md / R / nz, se_diff_falsch=se_mittel(res.md, res.md2, R) / nz,
        gesaettigt=res.gesaettigt,
    )
