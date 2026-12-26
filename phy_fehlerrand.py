"""Wie viel Fehler in den Abständen verträgt Neighbor-Joining? Vier Arten (Rand exakt in Brüchen) und Zufallsbäume mit Fehlern in jeder Entfernung.

Nach Atteson (1999, hier nach Mihaescu, Levy und Pachter, arXiv cs/0602041): NJ findet die richtige Topologie, wenn jeder Abstand um weniger als die Hälfte der kürzesten Astlänge vom wahren
Wert abweicht. Hier wird das nur geprüft, nicht bewiesen: in einem gezielt gebauten Vier-Arten-Fall und an Zufallsbäumen mit Fehlern der Größe e × (kürzester Ast) mit zufälligem Vorzeichen."""

from dataclasses import dataclass
from fractions import Fraction

from phy_baum import M_EXP, splits_wahr, ziehe_baum
from phy_nj import nj, nj_q
from phy_rng import SplitMix64
from phy_upgma import FesteWahl

N_ZUFALLSBAUM = 8
LAEUFE_ZUFALLSBAUM = 300
RAND_E = (Fraction(2, 5), Fraction(49, 100), Fraction(1, 2), Fraction(51, 100), Fraction(3, 5))
WAHRER_SPLIT = frozenset({0b1100})   # AB|CD, ohne Blatt A geschrieben


def vier_arten_rand(e):
    """Vier Arten, innere Kante m = 1, Äste 3 (A), 2 (B), 3 (C), 2 (D); der Fehler e wird gezielt gegen den wahren Baum gelegt:
    AB und CD um +e, AC und BD um −e. Gibt (Kandidaten des ersten Schritts, Ausgänge: {True} richtig, {False} falsch, beide bei Gleichstand)."""
    e = Fraction(e)
    wahr = {(0, 1): 5, (2, 3): 5, (0, 2): 7, (1, 3): 5, (0, 3): 6, (1, 2): 6}
    stoer = {(0, 1): e, (2, 3): e, (0, 2): -e, (1, 3): -e, (0, 3): 0, (1, 2): 0}
    D = [[Fraction(0)] * 4 for _ in range(4)]
    for (a, b), v in wahr.items():
        D[a][b] = D[b][a] = Fraction(v) + stoer[(a, b)]
    S, Q = nj_q({a: {b: D[a][b] for b in range(4) if b != a} for a in range(4)}, list(range(4)))
    qmin = min(Q.values())
    kand = [paar for paar, v in Q.items() if v == qmin]
    ausgaenge = frozenset(nj(D, 4, FesteWahl(k), eps=0)[0] == WAHRER_SPLIT for k in range(len(kand)))
    return kand, ausgaenge


@dataclass
class Fehlerrand:
    e: float
    runs: int
    falsch: int       # Läufe, in denen NJ eine falsche Topologie liefert


def fehlerrand_lauf(e: float, runs: int, seed: int, tie_seed: int, n: int = N_ZUFALLSBAUM) -> Fehlerrand:
    """`runs` Zufallsbäume (gleichverteilte Topologie, Äste Exp), jeder Abstand wird um ±e × (kürzester Ast) gestört (Vorzeichen zufällig, getrennt je Paar)."""
    rng = SplitMix64(seed)
    tie = SplitMix64(tie_seed)
    falsch = 0
    for _ in range(runs):
        baum, D = ziehe_baum(M_EXP, n, 0.0, rng)
        kuerzester = min(laenge for _, _, laenge in baum.kanten)
        wahr = splits_wahr(baum)
        E = [list(zeile) for zeile in D]
        for i in range(n):
            for j in range(i + 1, n):
                v = D[i][j] + (e * kuerzester if rng.below(2) else -e * kuerzester)
                E[i][j] = E[j][i] = v
        s, _ = nj(E, n, tie)
        falsch += s != wahr
    return Fehlerrand(e, runs, falsch)
