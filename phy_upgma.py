"""UPGMA (unweighted pair group method with arithmetic mean = Average Linkage auf Abständen).

UPGMA verbindet immer die zwei Gruppen mit dem kleinsten mittleren Abstand (Mittel über alle Blattpaare zwischen den Gruppen). Es setzt eine Uhr voraus:
Auf einem Baum, dessen Blätter alle gleich weit von der Wurzel liegen, ist das Ergebnis richtig; sonst nicht unbedingt.

Die Funktion ist für Gleitkommazahlen und für `fractions.Fraction` geschrieben (Tests rechnen die Handbeispiele exakt in Brüchen). Gleichstände entscheidet
`tie.below(m)` (ein zweiter Zufallsstrom, getrennt vom Zufall der Instanz), nie die Reihenfolge der Liste; `eps` ist die relative Toleranz für Gleichstände (0 bei Brüchen)."""

from phy_masse import norm_split


class FesteWahl:
    """Ersatz für den Zufallsstrom `tie`: wählt bei Gleichstand immer den Kandidaten `k` (Tests zählen so alle Ausgänge eines Gleichstands auf)."""

    def __init__(self, k: int = 0):
        self.k = k

    def below(self, m: int) -> int:
        return min(self.k, m - 1)


def wahl(tie, m: int) -> int:
    return tie.below(m) if m > 1 else 0


def upgma(D, n: int, tie, eps: float = 1e-12):
    """Gibt (Splits als Menge von Bitmasken, Verschmelzungen [(Maske A, Maske B, mittlerer Abstand)]) zurück. D: Liste von Listen (n × n)."""
    d = {i: {j: D[i][j] for j in range(n) if j != i} for i in range(n)}
    maske = {i: 1 << i for i in range(n)}
    groesse = {i: 1 for i in range(n)}
    aktiv = list(range(n))
    splits = set()
    verschmelzungen = []
    naechster = n
    while len(aktiv) > 1:
        kleinster = None
        for x, i in enumerate(aktiv):
            di = d[i]
            for j in aktiv[x + 1:]:
                if kleinster is None or di[j] < kleinster:
                    kleinster = di[j]
        grenze = kleinster + eps * max(1, abs(kleinster))
        kandidaten = [(i, j) for x, i in enumerate(aktiv) for j in aktiv[x + 1:] if d[i][j] <= grenze]
        i, j = kandidaten[wahl(tie, len(kandidaten))]
        u = naechster
        naechster += 1
        verschmelzungen.append((maske[i], maske[j], d[i][j]))
        maske[u] = maske[i] | maske[j]
        s = norm_split(maske[u], n)
        if s is not None:
            splits.add(s)
        groesse[u] = groesse[i] + groesse[j]
        d[u] = {}
        for k in aktiv:
            if k != i and k != j:
                v = (groesse[i] * d[i][k] + groesse[j] * d[j][k]) / groesse[u]
                d[u][k] = v
                d[k][u] = v
        aktiv = [k for k in aktiv if k != i and k != j] + [u]
        for k in aktiv[:-1]:
            del d[k][i]
            del d[k][j]
    return splits, verschmelzungen
