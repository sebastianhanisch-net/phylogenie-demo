"""Der kleinste Fall: vier Arten A, B, C, D (Handbeispiel von Hand nachrechenbar, exakt in Brüchen).

Wahrer Baum mit der Topologie AB|CD: lange Äste der Länge p an A und C, kurze Äste der Länge q an B und D, die innere Kante hat die Länge i. Daraus folgen
AB = CD = p + q, AC = 2p + m, BD = 2q + m, AD = BC = p + q + m (innere Kante m, im Code `i`). Die Abstände sind exakt additiv (Vierpunktbedingung erfüllt), also findet NJ den Baum;
UPGMA verbindet zuerst das Paar mit dem kleinsten Abstand und liegt falsch genau dann, wenn |p − q| > m (bei Gleichheit entscheidet das Los)."""

from dataclasses import dataclass
from fractions import Fraction

from phy_nj import nj, nj_q
from phy_upgma import FesteWahl, upgma

NAMEN = "ABCD"
WAHRER_SPLIT = frozenset({0b1100})   # AB|CD, ohne Blatt A geschrieben: {C, D}


def abstaende_vier(p, q, i):
    """Abstandsmatrix 4 × 4 (Brüche oder Zahlen) aus p, q, i."""
    werte = {(0, 1): p + q, (2, 3): p + q, (0, 2): 2 * p + i, (1, 3): 2 * q + i, (0, 3): p + q + i, (1, 2): p + q + i}
    D = [[Fraction(0)] * 4 for _ in range(4)]
    for (a, b), v in werte.items():
        D[a][b] = D[b][a] = Fraction(v)
    return D


@dataclass
class Kleinfall:
    p: Fraction
    q: Fraction
    i: Fraction
    D: list
    upgma_kandidaten: list      # Paare mit kleinstem Abstand (erster Schritt)
    upgma_kleinster: Fraction
    upgma_ausgaenge: frozenset  # {True}, {False} oder {True, False}: richtig? bei jedem Ausgang des Gleichstands
    nj_S: dict
    nj_Q: dict
    nj_kandidaten: list
    nj_ausgaenge: frozenset

    @property
    def regel_falsch(self) -> bool:
        """Die Regel „UPGMA falsch genau dann, wenn |p − q| > m“."""
        return abs(self.p - self.q) > self.i

    @property
    def regel_gleichstand(self) -> bool:
        return abs(self.p - self.q) == self.i

    @property
    def upgma_status(self) -> str:
        if self.upgma_ausgaenge == frozenset({True}):
            return "richtig"
        if self.upgma_ausgaenge == frozenset({False}):
            return "falsch"
        return "Gleichstand"


def kleinfall(p, q, i) -> Kleinfall:
    p, q, i = Fraction(p), Fraction(q), Fraction(i)
    D = abstaende_vier(p, q, i)
    paare = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    kleinster = min(D[a][b] for a, b in paare)
    ukand = [(a, b) for a, b in paare if D[a][b] == kleinster]
    uausgaenge = frozenset(upgma(D, 4, FesteWahl(k), eps=0)[0] == WAHRER_SPLIT for k in range(len(ukand)))
    S, Q = nj_q({a: {b: D[a][b] for b in range(4) if b != a} for a in range(4)}, list(range(4)))
    qmin = min(Q.values())
    nkand = [paar for paar, v in Q.items() if v == qmin]
    nausgaenge = frozenset(nj(D, 4, FesteWahl(k), eps=0)[0] == WAHRER_SPLIT for k in range(len(nkand)))
    return Kleinfall(p, q, i, D, ukand, kleinster, uausgaenge, S, Q, nkand, nausgaenge)


def paarname(paar) -> str:
    return NAMEN[paar[0]] + NAMEN[paar[1]]
