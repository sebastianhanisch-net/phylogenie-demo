"""Orakel-Tests phylogenie-demo / phylogenie: jede Kerngröße auf einem anderen Rechenweg.

* gleichverteilte Topologien: Aufzählung aller (2n − 5)!! Topologien, Chi-Quadrat der Erzeugung (n = 6),
* Kingman-Koaleszenz: Aufzählung aller 2700 gleich wahrscheinlichen Verschmelzungsfolgen (n = 6) gegen die Häufigkeiten der Erzeugung; Höhe der Wurzel gegen 2 (1 − 1/n),
* wahre Splits: Vierpunkt-Test je Split statt Bitmasken der Kanten,
* NJ auf exakten Daten: die einzige Topologie mit Fehlerquadratsumme 0 (nichtnegative Kleinste Quadrate, scipy),
* UPGMA gegen scipy `average` (in test_handwerte), Jukes–Cantor-Abstände gegen den wahren Abstand bei langen Sequenzen,
* Gauß-Rauschen: Mittel und Standardabweichung, Sättigungszähler."""

import itertools
import math
from collections import Counter
from fractions import Fraction

import helpers as H
import numpy as np
import pytest

from phy_baum import (
    M_EXP,
    M_UHR,
    einfuegen_kanten,
    kingman_kanten,
    splits_wahr,
    ziehe_baum,
)
from phy_daten import daten_gauss, daten_jc, jc_tabelle
from phy_masse import anzahl_topologien, norm_split
from phy_nj import nj
from phy_rng import SplitMix64
from phy_upgma import FesteWahl


def _chi2(beobachtet: Counter, erwartet: dict, N: int):
    """Chi-Quadrat über Kategorien mit erwarteter Zahl ≥ 5 (kleinere werden zu einer Kategorie zusammengefasst); gibt (chi2, Freiheitsgrade)."""
    chi2, df = 0.0, -1
    rest_e, rest_o = 0.0, 0
    for k, p in erwartet.items():
        e = N * p
        if e >= 5:
            chi2 += (beobachtet.get(k, 0) - e) ** 2 / e
            df += 1
        else:
            rest_e += e
            rest_o += beobachtet.get(k, 0)
    if rest_e >= 5:
        chi2 += (rest_o - rest_e) ** 2 / rest_e
        df += 1
    return chi2, df


def _schranke(df):
    """Obere Schranke für Chi-Quadrat mit df Freiheitsgraden: Mittel + 5 Standardabweichungen (Fehlalarm unter 10⁻⁵ bei festem Zufalls-Seed ohnehin ausgeschlossen)."""
    return df + 5 * math.sqrt(2 * df)


def test_gleichverteilte_topologie_n6_chi_quadrat_gegen_aufzaehlung():
    n = 6
    tops = H.alle_topologien(n)
    assert len(tops) == anzahl_topologien(n) == 105
    rng = SplitMix64(60606)
    N = 21000
    beob = Counter(frozenset(H.splits_aus_kanten([(a, b, 1) for a, b in einfuegen_kanten(n, rng)], n)) for _ in range(N))
    assert set(beob) <= set(tops)
    chi2, df = _chi2(beob, {t: 1 / 105 for t in tops}, N)
    assert df == 104 and chi2 < _schranke(df)


def test_gleichverteilte_topologie_n5_jede_topologie_kommt_vor_und_ist_gleich_haeufig():
    n = 5
    rng = SplitMix64(5)
    N = 15000
    beob = Counter(frozenset(H.splits_aus_kanten([(a, b, 1) for a, b in einfuegen_kanten(n, rng)], n)) for _ in range(N))
    assert len(beob) == 15
    chi2, df = _chi2(beob, {t: 1 / 15 for t in H.alle_topologien(n)}, N)
    assert df == 14 and chi2 < _schranke(df)


def _kingman_exakt(n):
    """Verteilung der ungewurzelten Topologie unter der Kingman-Koaleszenz, exakt: alle Folgen verschmolzener Paare, jede gleich wahrscheinlich (jedes Paar von Linien gleich)."""
    ergebnis = Counter()
    gesamt = [0]

    def rek(linien, klassen):
        if len(linien) == 1:
            gesamt[0] += 1
            s = frozenset(x for x in (norm_split(m, n) for m in klassen) if x is not None)
            ergebnis[s] += 1
            return
        for a, b in itertools.combinations(range(len(linien)), 2):
            rest = [m for i, m in enumerate(linien) if i not in (a, b)]
            neu = linien[a] | linien[b]
            rek(rest + [neu], klassen + [neu])

    rek([1 << i for i in range(n)], [])
    return {k: Fraction(v, gesamt[0]) for k, v in ergebnis.items()}, gesamt[0]


def test_kingman_n6_zahl_der_folgen_und_summe_der_wahrscheinlichkeiten():
    verteilung, folgen = _kingman_exakt(6)
    assert folgen == 15 * 10 * 6 * 3 * 1 == 2700
    assert sum(verteilung.values()) == 1 and len(verteilung) == 105          # alle 105 ungewurzelten Topologien kommen vor, aber nicht gleich oft
    assert len(set(verteilung.values())) > 1


def test_kingman_n6_erzeugung_gegen_aufzaehlung_chi_quadrat():
    n = 6
    exakt, _ = _kingman_exakt(n)
    rng = SplitMix64(1606)
    N = 30000
    beob = Counter()
    for _ in range(N):
        kanten, _ = kingman_kanten(n, rng)
        beob[frozenset(H.splits_aus_kanten([(a, b, 1) for a, b, _ in kanten], n))] += 1
    chi2, df = _chi2(beob, {k: float(v) for k, v in exakt.items()}, N)
    assert df > 40 and chi2 < _schranke(df)


@pytest.mark.parametrize("n", [4, 6, 10])
def test_kingman_hoehe_der_wurzel_gegen_2_mal_eins_minus_eins_durch_n(n):
    rng = SplitMix64(n)
    N = 20000
    hoehen = []
    for _ in range(N):
        kanten, _ = kingman_kanten(n, rng)
        # Höhe der Wurzel = Weg vom Blatt 0 zur Wurzel
        eltern = {k: (e, laenge) for e, k, laenge in kanten}
        v, h = 0, 0.0
        while v in eltern:
            e, laenge = eltern[v]
            h += laenge
            v = e
        hoehen.append(h)
    erwartung = 2 * (1 - 1 / n)
    var = sum((2 / (k * (k - 1))) ** 2 for k in range(2, n + 1))
    assert abs(np.mean(hoehen) - erwartung) < 5 * math.sqrt(var / N)


def test_kingman_ist_ultrametrisch_alle_blaetter_gleich_tief():
    rng = SplitMix64(4)
    for _ in range(50):
        baum, D = ziehe_baum(M_UHR, 9, 0.0, rng)
        eltern = {k: (e, laenge) for e, k, laenge in baum.kanten}
        tiefen = []
        for blatt in range(9):
            v, h = blatt, 0.0
            while v in eltern:
                e, laenge = eltern[v]
                h += laenge
                v = e
            tiefen.append(h)
        assert max(tiefen) - min(tiefen) < 1e-9


# ---------------------------------------------------------------------------------------------------------------------- wahre Splits per Vierpunkt-Test
def _splits_per_vierpunkt(D, n):
    """Ein Split (S | Rest) kommt im Baum vor, wenn für alle a, b in S und c, d im Rest d(a,b) + d(c,d) < min(d(a,c) + d(b,d), d(a,d) + d(b,c)) gilt (mit Toleranz)."""
    ergebnis = set()
    for maske in range(1, 1 << n):
        if maske & 1:
            continue
        seite = [i for i in range(n) if maske >> i & 1]
        rest = [i for i in range(n) if not maske >> i & 1]
        if len(seite) < 2 or len(rest) < 2:
            continue
        ok = True
        for a, b in itertools.combinations(seite, 2):
            for c, d in itertools.combinations(rest, 2):
                if not D[a][b] + D[c][d] < min(D[a][c] + D[b][d], D[a][d] + D[b][c]) - 1e-9:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            ergebnis.add(maske)
    return ergebnis


@pytest.mark.parametrize("modell", [M_UHR, M_EXP])
def test_wahre_splits_gleich_vierpunkt_test(modell):
    rng = SplitMix64(77)
    for n in (4, 5, 6, 7):
        for _ in range(25):
            baum, D = ziehe_baum(modell, n, 0.0, rng)
            assert _splits_per_vierpunkt(D, n) == set(splits_wahr(baum)), (modell, n)


# ---------------------------------------------------------------------------------------------------------------------- NJ gegen kleinste Quadrate
def _ls_residuum(D, n, splits):
    """Kleinste Fehlerquadratsumme mit nichtnegativen Astlängen für die Topologie mit den gegebenen Splits (Blattäste + innere Kanten)."""
    from scipy.optimize import nnls

    paare = list(itertools.combinations(range(n), 2))
    spalten = []
    for blatt in range(n):
        spalten.append([1.0 if blatt in p else 0.0 for p in paare])
    for s in splits:
        spalten.append([1.0 if (s >> i & 1) != (s >> j & 1) else 0.0 for i, j in paare])
    A = np.array(spalten).T
    b = np.array([float(D[i][j]) for i, j in paare])
    _, r = nnls(A, b)
    return r


@pytest.mark.parametrize("n", [5, 6])
def test_nj_auf_exakten_daten_findet_die_einzige_topologie_ohne_fehler(n):
    pytest.importorskip("scipy")
    tops = H.alle_topologien(n)
    rng = SplitMix64(900 + n)
    for _ in range(12):
        kanten = H.zufallskanten(n, rng, 1, 9)
        D = H.baumabstaende(kanten, n)
        wahr = frozenset(H.splits_aus_kanten(kanten, n))
        fehlerfrei = [t for t in tops if _ls_residuum(D, n, t) < 1e-8]
        assert fehlerfrei == [wahr]
        splits, _ = nj(D, n, FesteWahl(0), eps=0)
        assert frozenset(splits) == fehlerfrei[0]


# ---------------------------------------------------------------------------------------------------------------------- Daten
def test_gauss_rauschen_mittel_und_standardabweichung():
    n = 8
    baum, D = ziehe_baum(M_UHR, n, 0.0, SplitMix64(1))
    ell = baum.mittlere_astlaenge()
    tau = 0.1
    rng = SplitMix64(2)
    diffs = []
    for _ in range(4000):
        E = daten_gauss(D, tau, ell, rng)
        diffs.extend(E[i][j] - D[i][j] for i in range(n) for j in range(i + 1, n))
    sd = tau * ell
    assert abs(np.mean(diffs)) < 5 * sd / math.sqrt(len(diffs))
    assert abs(np.std(diffs, ddof=1) - sd) < 5 * sd / math.sqrt(2 * len(diffs))
    assert E[0][1] == E[1][0] and E[3][3] == D[3][3] == 0.0


def test_gauss_rauschen_mit_tau_null_aendert_nichts_ausser_der_untergrenze():
    baum, D = ziehe_baum(M_EXP, 6, 0.0, SplitMix64(3))
    E = daten_gauss(D, 0.0, baum.mittlere_astlaenge(), SplitMix64(4))
    assert all(abs(E[i][j] - D[i][j]) < 1e-12 for i in range(6) for j in range(6) if i != j)


def test_jukes_cantor_abstaende_liegen_bei_langen_sequenzen_beim_wahren_abstand():
    """Der Fehler eines Abstands ist höchstens 5 Standardfehler: SE(d) = √(p(1 − p)/L) / (1 − 4p/3) mit dem wahren p = ¾ (1 − e^(−4d/3)); gezählt werden nur Paare mit p < 0,6."""
    rng = SplitMix64(31)
    L = 20000
    fehler, anzahl = [], 0
    for _ in range(40):
        baum, D = ziehe_baum(M_UHR, 6, 0.0, rng)
        E, _ = daten_jc(baum, L, rng)
        for i in range(6):
            for j in range(i + 1, 6):
                p = 0.75 * (1 - math.exp(-4 * D[i][j] / 3))
                if p < 0.6:
                    se = math.sqrt(p * (1 - p) / L) / (1 - 4 * p / 3)
                    assert abs(E[i][j] - D[i][j]) < 5 * se, (i, j, D[i][j], E[i][j])
                    fehler.append(abs(E[i][j] - D[i][j]) / se)
                    anzahl += 1
    assert anzahl > 300 and 0.5 < np.mean(fehler) < 1.1               # mittlerer Betrag einer Standardnormalzahl: 0,80


def test_jukes_cantor_tabelle_gegen_math_log_und_saettigung():
    for L in (100, 200, 1000):
        tab, k_sat = jc_tabelle(L)
        assert tab[0] == 0.0 and np.all(np.diff(tab) >= 0)
        for k in range(0, L + 1, 7):
            p = min(k / L, 0.74)
            assert abs(tab[k] - (-0.75 * math.log(1 - 4 * p / 3))) < 1e-12
        assert k_sat / L >= 0.74 and (k_sat - 1) / L < 0.74
        assert tab[k_sat] == tab[L]                                   # ab der Sättigung gekappt


def test_saettigung_wird_gezaehlt_bei_kurzen_sequenzen_und_langen_aesten():
    basis = ziehe_baum(M_UHR, 6, 0.0, SplitMix64(1))[0]

    def skaliert(f):
        return type(basis)(basis.n, tuple((e, k, laenge * f) for e, k, laenge in basis.kanten), basis.wurzel)

    assert not daten_jc(skaliert(0.001), 1000, SplitMix64(2))[1]            # fast keine Änderungen: nichts gesättigt
    assert daten_jc(skaliert(100.0), 100, SplitMix64(3))[1]                 # sehr lange Äste: die Sequenzen sind unabhängig, p ≈ 0,75 ≥ 0,74
