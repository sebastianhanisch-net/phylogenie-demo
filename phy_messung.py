"""Messzelle: Läufe mit erfundenen Bäumen, beide Verfahren, Genauigkeit und falsche Splits als ganzzahlige Summen.

Eine **Zelle** legt Baummodell, Daten, Zahl der Arten n und Zahl der Läufe R fest. Jeder Lauf zieht einen Baum, macht daraus Abstände, lässt UPGMA und NJ denselben Abstandssatz
schätzen und vergleicht die Splits mit der Wahrheit. Gezählt wird in ganzen Zahlen (Läufe, Splits); Mittel, Standardfehler und Differenzen entstehen daraus.

Zähleinheiten: **Genauigkeit** = Läufe mit genau der wahren Splitmenge ÷ Läufe R; **fehlende Splits** m = Zahl wahrer Splits, die der geschätzte Baum nicht hat (bei zwei binären Bäumen
ist RF = 2 m); **falsche Splits (normiert)** = m ÷ (n − 3). Zwei Zufallsströme: der Instanz-Seed (Bäume, Rauschen, Sequenzen) und der Gleichstands-Seed (nur Gleichstände der Verfahren)."""

from dataclasses import dataclass, field

import numpy as np

from phy_baum import M_UHR, MODELLE_MIT_SIGMA, splits_wahr, ziehe_baum
from phy_daten import (
    DATEN_EXAKT,
    DATEN_GAUSS,
    DATEN_JC,
    daten_exakt,
    daten_gauss,
    daten_jc,
)
from phy_nj import nj
from phy_rng import MASK, SplitMix64
from phy_upgma import upgma


def mix_seed(*teile: int) -> int:
    """Ein Zufalls-Seed aus mehreren ganzen Zahlen (Messreihe, Zelle, …): jede Zahl wird in den Zustand von SplitMix64 gemischt."""
    h = 0x5EED
    for t in teile:
        h = SplitMix64((h ^ (int(t) & MASK))).next_u64()
    return h


@dataclass(frozen=True)
class Zelle:
    n: int = 12
    modell: str = M_UHR
    sigma: float = 0.0
    daten: str = DATEN_EXAKT
    tau: float = 0.1
    L: int = 1000
    runs: int = 300
    seed: int = 1
    tie_seed: int = 1

    def mit_sigma(self) -> bool:
        return self.modell in MODELLE_MIT_SIGMA

    def beschreibung(self) -> str:
        daten = {DATEN_EXAKT: "exakte Abstände", DATEN_GAUSS: f"Gauß-Rauschen τ = {self.tau:g}", DATEN_JC: f"Sequenzen mit {self.L} Positionen"}[self.daten]
        sig = f", σ = {self.sigma:g}" if self.mit_sigma() else ""
        return f"{self.modell}{sig}, {daten}, n = {self.n}"


@dataclass
class Ergebnis:
    """Ganzzahlige Summen einer Zelle (die Läufe selbst werden nicht aufgehoben, nur auf Wunsch die Abstandsmatrizen)."""

    zelle: Zelle
    beide: int = 0          # Läufe, in denen beide Verfahren die wahre Splitmenge fanden
    nur_u: int = 0          # nur UPGMA richtig
    nur_n: int = 0          # nur NJ richtig
    keiner: int = 0         # keines richtig
    m_u: int = 0            # Summe der fehlenden Splits über die Läufe, UPGMA
    m_n: int = 0
    m2_u: int = 0           # Summe der Quadrate
    m2_n: int = 0
    md: int = 0             # Summe von (m_NJ − m_UPGMA)
    md2: int = 0
    hist_u: list = field(default_factory=list)   # Läufe mit m fehlenden Splits, m = 0 … n − 3
    hist_n: list = field(default_factory=list)
    gesaettigt: int = 0     # Läufe mit mindestens einem gekappten Paar (nur Sequenzen)
    matrizen: object = None  # Feld (Läufe, n, n) der Abstände, wenn verlangt
    ellen: object = None     # Feld (Läufe,) der mittleren Astlänge

    @property
    def R(self) -> int:
        return self.beide + self.nur_u + self.nur_n + self.keiner

    @property
    def richtig_u(self) -> int:
        return self.beide + self.nur_u

    @property
    def richtig_n(self) -> int:
        return self.beide + self.nur_n


def ziehe_lauf(z: Zelle, rng: SplitMix64):
    """Ein Lauf: zieht Baum und Abstandsdaten aus dem Instanzstrom `rng`. Gibt (Baum, wahre Splits, Abstandsdaten E, gesättigt)."""
    baum, D = ziehe_baum(z.modell, z.n, z.sigma, rng)
    wahr = splits_wahr(baum)
    gesaettigt = False
    if z.daten == DATEN_EXAKT:
        E = daten_exakt(D)
    elif z.daten == DATEN_GAUSS:
        E = daten_gauss(D, z.tau, baum.mittlere_astlaenge(), rng)
    else:
        E, gesaettigt = daten_jc(baum, z.L, rng)
    return baum, wahr, E, gesaettigt


def messe_zelle(z: Zelle, matrizen: bool = False) -> Ergebnis:
    """Führt z.runs Läufe aus. Die Läufe eines kleineren R sind der Anfang der Läufe eines größeren R (derselbe Strom)."""
    rng = SplitMix64(z.seed)
    tie = SplitMix64(z.tie_seed)
    n = z.n
    res = Ergebnis(zelle=z, hist_u=[0] * (n - 2), hist_n=[0] * (n - 2))
    mats = np.zeros((z.runs, n, n)) if matrizen else None
    ellen = np.zeros(z.runs) if matrizen else None
    for lauf in range(z.runs):
        baum, wahr, E, sat = ziehe_lauf(z, rng)
        res.gesaettigt += sat
        ell = baum.mittlere_astlaenge()
        su, _ = upgma(E, n, tie)
        sn, _ = nj(E, n, tie)
        cu, cn = su == wahr, sn == wahr
        res.beide += cu and cn
        res.nur_u += cu and not cn
        res.nur_n += cn and not cu
        res.keiner += not cu and not cn
        mu, mn = len(wahr - su), len(wahr - sn)
        res.m_u += mu
        res.m_n += mn
        res.m2_u += mu * mu
        res.m2_n += mn * mn
        res.md += mn - mu
        res.md2 += (mn - mu) ** 2
        res.hist_u[mu] += 1
        res.hist_n[mn] += 1
        if matrizen:
            mats[lauf] = E
            ellen[lauf] = ell
    res.matrizen, res.ellen = mats, ellen
    return res
