"""Abstandsdaten aus einem erfundenen Baum: exakt, mit Gauß-Rauschen oder aus erfundenen Sequenzen (Jukes–Cantor).

* **exakt:** die Baumabstände selbst (additiv; mit Uhr zusätzlich ultrametrisch).
* **Gauß:** jeder Abstand bekommt Rauschen mit Standardabweichung τ × (mittlere Astlänge), nach unten auf 10⁻⁹ begrenzt.
* **Sequenzen:** vier Zustände (A, C, G, T) an L Positionen, Jukes–Cantor: auf einem Ast der Länge l ändert sich eine Position mit Wahrscheinlichkeit
  3/4 (1 − exp(−4l/3)) und wechselt dann gleichverteilt in einen der drei anderen Zustände; alle Positionen gleich schnell und unabhängig (**keine Ratenunterschiede zwischen den
  Positionen**). Der Abstand zweier Arten ist −3/4 ln(1 − 4p/3) aus dem Anteil p verschiedener Positionen; ab p ≥ 0,74 wird p auf 0,74 gekappt (Sättigung, das Paar wird gezählt)."""

import math
from functools import lru_cache

import numpy as np

from phy_baum import Baum
from phy_block import BlockSplitMix64
from phy_rng import SplitMix64, exact_log

DATEN_EXAKT = "Exakte Abstände"
DATEN_GAUSS = "Gauß-Rauschen"
DATEN_JC = "Sequenzen (Jukes–Cantor)"
DATENARTEN = (DATEN_EXAKT, DATEN_GAUSS, DATEN_JC)
SAETTIGUNG = 0.74
KLEINSTER_ABSTAND = 1e-9


def daten_exakt(D) -> list:
    return [list(zeile) for zeile in D]


def daten_gauss(D, tau: float, ell: float, rng: SplitMix64) -> list:
    """Gauß-Rauschen mit Standardabweichung τ·ell auf jedem der n(n−1)/2 Abstände (eine Normalzahl je Paar, in der Reihenfolge i < j)."""
    n = len(D)
    E = [list(zeile) for zeile in D]
    for i in range(n):
        for j in range(i + 1, n):
            v = max(D[i][j] + tau * ell * rng.normal(), KLEINSTER_ABSTAND)
            E[i][j] = E[j][i] = v
    return E


@lru_cache(maxsize=None)
def jc_tabelle(L: int):
    """(Abstand je Zahl k verschiedener Positionen, kleinstes k mit Sättigung). Mit `exact_log`, damit der Abstand auf jeder Plattform dieselben Bits hat."""
    k_sat = next(k for k in range(L + 1) if k / L >= SAETTIGUNG)
    werte = []
    for k in range(L + 1):
        p = min(k / L, SAETTIGUNG)
        werte.append(-0.75 * exact_log(1.0 - 4.0 * p / 3.0))
    return np.array(werte), k_sat


def daten_jc(baum: Baum, L: int, rng: SplitMix64):
    """Erfundene Sequenzen der Länge L entlang des Baums und daraus die Abstände. Gibt (Abstandsmatrix als Liste von Listen, gesättigt: bool).

    Der Zufall kommt blockweise aus demselben Strom wie `rng` (die Folge gleicht der Vorlage; `rng` steht danach hinter den verbrauchten Zahlen)."""
    n = baum.n
    kanten = baum.kanten
    anzahl = L * (1 + 2 * len(kanten))
    blk = BlockSplitMix64.aus(rng)
    u = blk.random(anzahl)
    rng.state = blk.state
    seq = np.zeros((baum.knoten, L), dtype=np.int8)
    seq[baum.wurzel] = (u[:L] * 4).astype(np.int8)
    for e, (eltern, kind, laenge) in enumerate(kanten):
        pm = 0.75 * (1.0 - math.exp(-4.0 * laenge / 3.0))
        u1 = u[L * (1 + 2 * e): L * (2 + 2 * e)]
        u2 = u[L * (2 + 2 * e): L * (3 + 2 * e)]
        shift = 1 + (u2 * 3).astype(np.int8)
        seq[kind] = np.where(u1 < pm, (seq[eltern] + shift) % 4, seq[eltern]).astype(np.int8)
    blaetter = seq[:n]
    k = (blaetter[:, None, :] != blaetter[None, :, :]).sum(axis=2)
    tabelle, k_sat = jc_tabelle(L)
    E = tabelle[k]
    np.fill_diagonal(E, 0.0)
    off = ~np.eye(n, dtype=bool)
    return E.tolist(), bool((k[off] >= k_sat).any())
