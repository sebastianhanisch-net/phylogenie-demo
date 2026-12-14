"""Neighbor-Joining (Saitou und Nei) auf einer Abstandsmatrix.

Je Schritt wird mit r Gruppen für jedes Paar Q(i, j) = (r − 2) d(i, j) − S_i − S_j gerechnet, S_i = Summe der Abstände der Gruppe i zu allen anderen; das Paar mit kleinstem Q
wird verbunden. Der Term S zieht Gruppen mit langen Ästen heraus, die UPGMA zu spät oder falsch verbindet. Auf Abständen, die genau zu einem Baum mit Astlängen passen
(Vierpunktbedingung), findet NJ den Baum und die Astlängen wieder. Ohne den Term S (nur der kleinste Abstand) wäre es UPGMA im ersten Schritt.

Wie `phy_upgma` für Gleitkommazahlen und für `fractions.Fraction`; Gleichstände entscheidet `tie.below(m)`."""

from phy_masse import norm_split
from phy_upgma import wahl


def nj_q(d, aktiv):
    """(S, Q) für die aktiven Gruppen: S[i] = Zeilensumme, Q[(i, j)] für i vor j in der Reihenfolge von `aktiv`."""
    r = len(aktiv)
    S = {i: sum(d[i][k] for k in aktiv if k != i) for i in aktiv}
    Q = {(i, j): (r - 2) * d[i][j] - S[i] - S[j] for x, i in enumerate(aktiv) for j in aktiv[x + 1:]}
    return S, Q


def nj(D, n: int, tie, eps: float = 1e-12, ohne_s_term: bool = False):
    """Gibt (Splits, Kanten [(a, b, Länge)] des ungewurzelten Baums) zurück. Blätter 0 … n − 1, innere Knoten ab n, der letzte innere Knoten ist die Mitte der letzten drei Gruppen.

    `ohne_s_term=True` ist der absichtliche Fehler der Tests (Q = d: nur der kleinste Abstand zählt)."""
    d = {i: {j: D[i][j] for j in range(n) if j != i} for i in range(n)}
    maske = {i: 1 << i for i in range(n)}
    aktiv = list(range(n))
    splits = set()
    kanten = []
    naechster = n
    while len(aktiv) > 3:
        r = len(aktiv)
        S, Q = nj_q(d, aktiv)
        if ohne_s_term:
            Q = {(i, j): d[i][j] for (i, j) in Q}
        kleinster = min(Q.values())
        grenze = kleinster + eps * max(1, abs(kleinster))
        kandidaten = [paar for paar, v in Q.items() if v <= grenze]
        i, j = kandidaten[wahl(tie, len(kandidaten))]
        u = naechster
        naechster += 1
        li = d[i][j] / 2 + (S[i] - S[j]) / (2 * (r - 2))
        kanten.append((i, u, li))
        kanten.append((j, u, d[i][j] - li))
        maske[u] = maske[i] | maske[j]
        s = norm_split(maske[u], n)
        if s is not None:
            splits.add(s)
        d[u] = {}
        for k in aktiv:
            if k != i and k != j:
                v = (d[i][k] + d[j][k] - d[i][j]) / 2
                d[u][k] = v
                d[k][u] = v
        aktiv = [k for k in aktiv if k != i and k != j] + [u]
        for k in aktiv[:-1]:
            del d[k][i]
            del d[k][j]
    a, b, c = aktiv
    mitte = naechster
    kanten.append((a, mitte, (d[a][b] + d[a][c] - d[b][c]) / 2))
    kanten.append((b, mitte, (d[a][b] + d[b][c] - d[a][c]) / 2))
    kanten.append((c, mitte, (d[a][c] + d[b][c] - d[a][b]) / 2))
    for k in (a, b, c):
        s = norm_split(maske[k], n)
        if s is not None:
            splits.add(s)
    return splits, kanten
