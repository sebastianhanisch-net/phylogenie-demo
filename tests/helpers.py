"""Unabhängige Hilfen für die Tests (kein Import aus den Modulen der Demo): Splits aus Kantenlisten, exakte Baumabstände in Brüchen, Aufzählung aller Topologien.

Die Schreibweise der Splits ist die der Demo (Bitmaske der Seite ohne Blatt 0), aber der Code ist eigenständig, damit ein Fehler in `phy_masse` oder `phy_baum` hier auffällt."""

from fractions import Fraction


def norm_split_ref(maske: int, n: int):
    voll = (1 << n) - 1
    if maske & 1:
        maske = voll ^ maske
    pc = bin(maske).count("1")
    return None if (pc <= 1 or pc >= n - 1) else maske


def nachbarn(kanten):
    adj = {}
    for a, b, laenge in kanten:
        adj.setdefault(a, []).append((b, laenge))
        adj.setdefault(b, []).append((a, laenge))
    return adj


def splits_aus_kanten(kanten, n):
    """Splits eines ungewurzelten Baums aus ungerichteten Kanten (Blätter 0 … n − 1, innere Knoten ab n); die Suche startet am Blatt 0."""
    adj = nachbarn(kanten)
    ergebnis = set()

    def rec(v, eltern):
        m = (1 << v) if v < n else 0
        for w, _ in adj[v]:
            if w != eltern:
                m |= rec(w, v)
        if v >= n:
            s = norm_split_ref(m, n)
            if s is not None:
                ergebnis.add(s)
        return m

    rec(0, -1)
    return ergebnis


def baumabstaende(kanten, n):
    """Abstandsmatrix der Blätter aus ungerichteten Kanten, exakt, wenn die Längen Brüche oder ganze Zahlen sind."""
    adj = nachbarn(kanten)
    D = [[Fraction(0)] * n for _ in range(n)]
    for start in range(n):
        dist = {start: Fraction(0)}
        stapel = [start]
        while stapel:
            u = stapel.pop()
            for w, laenge in adj[u]:
                if w not in dist:
                    dist[w] = dist[u] + Fraction(laenge)
                    stapel.append(w)
        for ziel in range(n):
            D[start][ziel] = dist[ziel]
    return D


def alle_topologien(n):
    """Alle ungewurzelten binären Topologien auf n beschrifteten Blättern als Mengen von Splits: Blatt k wird in jede Kante der Topologie auf k Blättern eingefügt."""
    ergebnis = []

    def rec(kanten, k, naechster):
        if k == n:
            ergebnis.append(frozenset(splits_aus_kanten([(a, b, 1) for a, b in kanten], n)))
            return
        for i in range(len(kanten)):
            kk = list(kanten)
            u, v = kk[i]
            kk[i] = (u, naechster)
            kk.append((naechster, v))
            kk.append((k, naechster))
            rec(kk, k + 1, naechster + 1)

    rec([(0, n), (1, n), (2, n)], 3, n + 1)
    return ergebnis


def zufallskanten(n, rng, lo, hi):
    """Zufällige Topologie mit ganzzahligen Astlängen lo … hi (rng ist eine `phy_rng.SplitMix64`)."""
    kanten = [(0, n), (1, n), (2, n)]
    naechster = n + 1
    for k in range(3, n):
        i = rng.below(len(kanten))
        a, b = kanten[i]
        kanten[i] = (a, naechster)
        kanten.append((naechster, b))
        kanten.append((k, naechster))
        naechster += 1
    return [(a, b, Fraction(lo + rng.below(hi - lo + 1))) for a, b in kanten]
