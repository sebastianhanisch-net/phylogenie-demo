"""Erfundene Bäume mit Astlängen: Kingman-Koaleszenz (mit Uhr), Einfügen in zufällige Kanten (gleichverteilte Topologie), Astlängen, Abstände, wahre Splits.

Zählweise: n Blätter (Arten) mit Namen 0 … n − 1, innere Knoten unbeschriftet, binär. Ein Baum ist eine Liste von Kanten (Eltern, Kind, Länge) in Breitenreihenfolge
ab der Wurzel (Eltern kommen vor ihren Kindern). Bei gleichverteilter Topologie ist die „Wurzel“ nur ein Startpunkt der Rechnung (der Baum ist ungewurzelt); bei der
Uhr ist sie die Wurzel der Koaleszenz. Alle Zufallszahlen kommen aus einem `phy_rng.SplitMix64`; das Mittel aller Blattabstände ist auf 0,6 skaliert."""

import math
from dataclasses import dataclass

from phy_masse import norm_split
from phy_rng import SplitMix64

MITTLERER_ABSTAND = 0.6

# Namen der Baummodelle (Auswahl in der App)
M_UHR = "Mit Uhr (Kingman)"
M_EXP = "Ohne Uhr (gleichverteilt, Äste Exp)"
M_LN = "Ohne Uhr (gleichverteilt, Äste lognormal)"
M_RATE = "Mit Uhr und Ratenstreuung"
MODELLE = (M_UHR, M_EXP, M_LN, M_RATE)
MODELLE_MIT_SIGMA = (M_LN, M_RATE)


@dataclass(frozen=True)
class Baum:
    n: int
    kanten: tuple      # ((eltern, kind, länge), …) in Breitenreihenfolge ab `wurzel`
    wurzel: int

    @property
    def knoten(self) -> int:
        return max(max(e, k) for e, k, _ in self.kanten) + 1

    def gesamtlaenge(self) -> float:
        return sum(laenge for _, _, laenge in self.kanten)

    def mittlere_astlaenge(self) -> float:
        """Gesamtlänge geteilt durch 2n − 3, die Zahl der Kanten des Baums ohne Wurzel (bei der Uhr werden die zwei Kanten an der Wurzel zu einer)."""
        return self.gesamtlaenge() / (2 * self.n - 3)


# ------------------------------------------------------------------------------------------------------------------------ Topologien und Äste
def einfuegen_kanten(n: int, rng: SplitMix64) -> list:
    """Ungewurzelte Topologie auf n ≥ 3 Blättern: Start mit einem Dreiblatt-Stern, Blatt k kommt in eine gleichverteilt gewählte Kante.

    Jede der (2n − 5)!! Topologien ist gleich wahrscheinlich (Tests: Aufzählung für n ≤ 7). Gibt Kanten (a, b) zurück; innere Knoten haben die Nummern n, n + 1, …"""
    kanten = [(0, n), (1, n), (2, n)]
    naechster = n + 1
    for k in range(3, n):
        i = rng.below(len(kanten))
        a, b = kanten[i]
        kanten[i] = (a, naechster)
        kanten.append((naechster, b))
        kanten.append((k, naechster))
        naechster += 1
    return kanten


def kingman_kanten(n: int, rng: SplitMix64):
    """Koaleszenz mit Uhr: bei k Linien vergeht eine Exp-Zeit mit Mittel 2/(k(k−1)), dann verschmelzen zwei gleichverteilt gewählte Linien.

    Alle Blätter haben dieselbe Höhe, der Baum ist ultrametrisch. Gibt (Kanten (Eltern, Kind, Länge), Wurzel)."""
    linien = list(range(n))
    hoehe = {i: 0.0 for i in range(n)}
    t = 0.0
    naechster = n
    kanten = []
    k = n
    while k > 1:
        t += rng.expovariate(2.0 / (k * (k - 1)))
        a = linien.pop(rng.below(k))
        b = linien.pop(rng.below(k - 1))
        v = naechster
        naechster += 1
        hoehe[v] = t
        kanten.append((v, a, t - hoehe[a]))
        kanten.append((v, b, t - hoehe[b]))
        linien.append(v)
        k -= 1
    return kanten, naechster - 1


def breitenreihenfolge(kanten, wurzel: int) -> tuple:
    """Kanten (a, b, Länge) ungerichtet gegeben, ab `wurzel` ausrichten und in Breitenreihenfolge ordnen: ((Eltern, Kind, Länge), …)."""
    nachbarn = {}
    for a, b, laenge in kanten:
        nachbarn.setdefault(a, []).append((b, laenge))
        nachbarn.setdefault(b, []).append((a, laenge))
    ergebnis = []
    gesehen = {wurzel}
    schlange = [wurzel]
    kopf = 0
    while kopf < len(schlange):
        u = schlange[kopf]
        kopf += 1
        for w, laenge in nachbarn[u]:
            if w not in gesehen:
                gesehen.add(w)
                ergebnis.append((u, w, laenge))
                schlange.append(w)
    return tuple(ergebnis)


# ------------------------------------------------------------------------------------------------------------------------ Abstände und Splits
def abstaende(baum: Baum) -> list:
    """Abstandsmatrix der Blätter (Liste von Listen, Summe der Astlängen auf dem Weg)."""
    n = baum.n
    D = [[0.0] * n for _ in range(n)]
    liste = {v: [] for v in range(baum.knoten)}
    for i in range(n):
        liste[i] = [(i, 0.0)]
    for eltern, kind, laenge in reversed(baum.kanten):
        verschoben = [(a, d + laenge) for a, d in liste[kind]]
        for a, da in liste[eltern]:
            for b, db in verschoben:
                D[a][b] = D[b][a] = da + db
        liste[eltern].extend(verschoben)
    return D


def splits_wahr(baum: Baum) -> frozenset:
    """Die n − 3 Splits des Baums (Menge von Bitmasken, siehe `phy_masse.norm_split`)."""
    n = baum.n
    maske = [0] * baum.knoten
    for i in range(n):
        maske[i] = 1 << i
    ergebnis = set()
    for eltern, kind, _ in reversed(baum.kanten):
        maske[eltern] |= maske[kind]
    for v in range(n, baum.knoten):
        s = norm_split(maske[v], n)
        if s is not None:
            ergebnis.add(s)
    return frozenset(ergebnis)


def skalieren(baum: Baum, ziel: float = MITTLERER_ABSTAND):
    """Alle Astlängen so, dass das Mittel der Blattabstände `ziel` ist. Gibt (neuer Baum, Abstandsmatrix)."""
    D = abstaende(baum)
    n = baum.n
    mittel = sum(D[i][j] for i in range(n) for j in range(i + 1, n)) / (n * (n - 1) / 2)
    f = ziel / mittel
    neu = Baum(n, tuple((e, k, laenge * f) for e, k, laenge in baum.kanten), baum.wurzel)
    return neu, [[x * f for x in zeile] for zeile in D]


# ------------------------------------------------------------------------------------------------------------------------ Ziehen
def ziehe_baum(modell: str, n: int, sigma: float, rng: SplitMix64):
    """Zieht einen erfundenen Baum nach `modell` mit n ≥ 4 Blättern; gibt (Baum, Abstandsmatrix) mit mittlerem Abstand 0,6.

    * M_UHR: Kingman-Koaleszenz (alle Blätter gleich weit von der Wurzel).
    * M_EXP: gleichverteilte Topologie, Astlängen Exp(1) (keine Uhr).
    * M_LN: gleichverteilte Topologie, Astlängen exp(σ·Z) mit Z standardnormal (keine Uhr; σ = 0: alle Äste gleich lang).
    * M_RATE: Kingman-Topologie und -Zeiten, jede Astlänge mit dem Faktor exp(σ·Z − σ²/2) (Mittel 1) multipliziert: die Uhr geht verloren, die Topologie bleibt Kingman."""
    if n < 4:
        raise ValueError("n muss mindestens 4 sein (bei n = 3 gibt es keinen inneren Split)")
    if modell == M_UHR or modell == M_RATE:
        kanten, wurzel = kingman_kanten(n, rng)
        if modell == M_RATE and sigma > 0:
            kanten = [(a, b, laenge * math.exp(sigma * rng.normal() - sigma * sigma / 2.0)) for a, b, laenge in kanten]
    elif modell == M_EXP:
        kanten = [(a, b, rng.expovariate(1.0)) for a, b in einfuegen_kanten(n, rng)]
        wurzel = n
    elif modell == M_LN:
        topologie = einfuegen_kanten(n, rng)
        kanten = [(a, b, math.exp(sigma * rng.normal()) if sigma > 0 else 1.0) for a, b in topologie]
        wurzel = n
    else:
        raise ValueError(f"unbekanntes Baummodell: {modell}")
    return skalieren(Baum(n, breitenreihenfolge(kanten, wurzel), wurzel))
