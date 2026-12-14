"""Randfälle (DEMO-PLAYBOOK §12): n = 3 und 4, R = 1, Gleichstände, alle Abstände gleich, Mindestgrenzen der Regler, Eigenschaften unter Umbenennung der Arten."""

import itertools
import math
from fractions import Fraction as F

import helpers as H
import numpy as np
import pytest

import phy_evaluation as ev
from phy_baum import M_EXP, M_LN, M_RATE, M_UHR, ziehe_baum
from phy_daten import DATEN_EXAKT, DATEN_GAUSS, DATEN_JC
from phy_kleinfall import kleinfall
from phy_masse import norm_split, rf, rf_normiert, verletzte_vierlinge, vierlinge
from phy_messung import Zelle, messe_zelle
from phy_nj import nj
from phy_rng import SplitMix64
from phy_statistik import statistik
from phy_upgma import upgma


def test_n_gleich_3_wird_abgelehnt_mit_text():
    with pytest.raises(ValueError, match="mindestens 4"):
        ziehe_baum(M_UHR, 3, 0.0, SplitMix64(1))


def test_n_gleich_4_hat_genau_einen_split_und_drei_moegliche():
    rng = SplitMix64(1)
    haeufig = set()
    for _ in range(60):
        baum, D = ziehe_baum(M_EXP, 4, 0.0, rng)
        s, _ = nj(D, 4, SplitMix64(1))
        assert len(s) == 1
        haeufig |= s
    assert haeufig <= {0b0110, 0b1010, 0b1100} and len(haeufig) == 3          # alle drei Topologien kommen vor


@pytest.mark.parametrize("daten", [DATEN_EXAKT, DATEN_GAUSS, DATEN_JC])
def test_ein_einziger_lauf_und_der_kleinste_baum(daten):
    res = messe_zelle(Zelle(n=4, daten=daten, runs=1, seed=3, tie_seed=3))
    assert res.R == 1 and res.hist_u == [res.hist_u[0], res.hist_u[1]] and sum(res.hist_u) == 1
    st = statistik(res)
    assert st.se_diff == 0.0 and st.R == 1


def test_alle_abstaende_gleich_beide_verfahren_liefern_einen_binaeren_baum_und_der_zufall_entscheidet():
    n = 6
    D = [[0.0 if i == j else 1.0 for j in range(n)] for i in range(n)]
    ergebnisse_u, ergebnisse_n = set(), set()
    for seed in range(40):
        su, _ = upgma(D, n, SplitMix64(seed))
        sn, _ = nj(D, n, SplitMix64(seed))
        assert len(su) == len(sn) == n - 3
        ergebnisse_u.add(frozenset(su))
        ergebnisse_n.add(frozenset(sn))
    assert len(ergebnisse_u) > 3 and len(ergebnisse_n) > 3                         # ohne Zufall wäre es einer


def test_fester_gleichstand_wahl_haengt_nur_vom_gleichstands_seed_ab():
    n = 5
    D = [[0.0 if i == j else 1.0 for j in range(n)] for i in range(n)]
    assert upgma(D, n, SplitMix64(7))[0] == upgma(D, n, SplitMix64(7))[0]
    assert nj(D, n, SplitMix64(7))[0] == nj(D, n, SplitMix64(7))[0]


def test_unterschiedliche_abstaende_brauchen_keinen_zufall():
    """Ohne Gleichstände kommt die Reihe der Gleichstands-Zufallszahlen nicht zum Zug: zwei verschiedene Seeds geben dasselbe Ergebnis."""
    rng = SplitMix64(4)
    for _ in range(20):
        _, D = ziehe_baum(M_EXP, 8, 0.0, rng)
        assert upgma(D, 8, SplitMix64(1))[0] == upgma(D, 8, SplitMix64(2))[0]
        assert nj(D, 8, SplitMix64(1))[0] == nj(D, 8, SplitMix64(2))[0]


# ---------------------------------------------------------------------------------------------------------------------- Umbenennung der Arten
def _permutiere(D, pi):
    n = len(D)
    return [[D[pi[i]][pi[j]] for j in range(n)] for i in range(n)]


def _bild(splits, pi, n):
    """Splits der umbenannten Matrix zurück auf die ursprünglichen Namen: Art i der neuen Matrix ist Art pi[i] der alten."""
    ergebnis = set()
    for s in splits:
        m = 0
        for i in range(n):
            if s >> i & 1:
                m |= 1 << pi[i]
        ergebnis.add(norm_split(m, n))
    return ergebnis


def test_umbenennung_der_arten_aendert_den_baum_nicht_ohne_gleichstaende():
    rng = SplitMix64(12)
    n = 7
    for _ in range(25):
        _, D = ziehe_baum(M_EXP, n, 0.0, rng)
        E = [[D[i][j] * (1 + 0.05 * math.sin(7 * i + 13 * j + 1)) if i < j else 0 for j in range(n)] for i in range(n)]      # leicht gestört: keine Gleichstände
        E = [[E[min(i, j)][max(i, j)] if i != j else 0.0 for j in range(n)] for i in range(n)]
        pi = list(range(n))
        rng.shuffle(pi)
        P = _permutiere(E, pi)
        assert _bild(upgma(P, n, SplitMix64(1))[0], pi, n) == upgma(E, n, SplitMix64(1))[0]
        assert _bild(nj(P, n, SplitMix64(1))[0], pi, n) == nj(E, n, SplitMix64(1))[0]


def test_skalierung_aller_abstaende_aendert_den_baum_nicht():
    rng = SplitMix64(13)
    for _ in range(25):
        _, D = ziehe_baum(M_EXP, 7, 0.0, rng)
        E = [[x * 1000.0 for x in z] for z in D]
        assert upgma(D, 7, SplitMix64(1))[0] == upgma(E, 7, SplitMix64(1))[0]
        assert nj(D, 7, SplitMix64(1))[0] == nj(E, 7, SplitMix64(1))[0]


# ---------------------------------------------------------------------------------------------------------------------- Maße
def test_rf_normiert_liegt_zwischen_null_und_eins_und_ist_ein_fuer_gleiche_bzw_disjunkte_baeume():
    tops = H.alle_topologien(6)
    rng = SplitMix64(2)
    for _ in range(300):
        a, b = tops[rng.below(105)], tops[rng.below(105)]
        r = rf_normiert(a, b, 6)
        assert 0.0 <= r <= 1.0 and (r == 0.0) == (a == b)
        assert r == pytest.approx(rf(a, b) / 6)
    kaum_gemeinsam = [(a, b) for a in tops for b in tops if not (a & b)]
    assert kaum_gemeinsam and all(rf_normiert(a, b, 6) == 1.0 for a, b in kaum_gemeinsam[:50])


def test_vierlinge_zahl_ist_n_ueber_4():
    for n in (4, 5, 8, 12):
        assert len(vierlinge(n)) == math.comb(n, 4)


def test_verletzte_vierlinge_gegen_schleife():
    rng = SplitMix64(3)
    n = 7
    laeufe = 5
    E = np.zeros((laeufe, n, n))
    for r in range(laeufe):
        for i, j in itertools.combinations(range(n), 2):
            E[r, i, j] = E[r, j, i] = rng.random() + 0.1
    schwelle = np.array([0.0, 0.1, 0.2, 0.5, 1.0])
    zaehlung = verletzte_vierlinge(E, schwelle)
    for r in range(laeufe):
        n_verletzt = 0
        for a, b, c, d in itertools.combinations(range(n), 4):
            s = sorted([E[r, a, b] + E[r, c, d], E[r, a, c] + E[r, b, d], E[r, a, d] + E[r, b, c]])
            n_verletzt += (s[2] - s[1]) > schwelle[r]
        assert zaehlung[r] == n_verletzt


# ---------------------------------------------------------------------------------------------------------------------- Regler an den Grenzen
@pytest.mark.parametrize("modell,sigma", [(M_UHR, 0.0), (M_EXP, 0.0), (M_LN, 0.0), (M_LN, 3.0), (M_RATE, 3.0)])
@pytest.mark.parametrize("daten", [DATEN_EXAKT, DATEN_GAUSS, DATEN_JC])
def test_extreme_regler_geben_ein_ergebnis_ohne_fehler(modell, sigma, daten):
    for n, L, tau in ((4, 100, 0.6), (12, 2000, 0.05)):
        z = ev.zelle_aus(ev.Settings(modell=modell, sigma=sigma, daten=daten, tau=tau, L=L, n=n, runs=100))
        res = messe_zelle(z)
        assert res.R == 100 and sum(res.hist_u) == 100 and sum(res.hist_n) == 100


def test_zelle_aus_setzt_nicht_benutzte_regler_auf_standard():
    a = ev.zelle_aus(ev.Settings(modell=M_UHR, sigma=2.0, daten=DATEN_EXAKT, tau=0.5, L=100))
    b = ev.zelle_aus(ev.Settings(modell=M_UHR, sigma=0.0, daten=DATEN_EXAKT, tau=0.1, L=2000))
    assert a == b
    c = ev.zelle_aus(ev.Settings(modell=M_LN, sigma=2.0, daten=DATEN_GAUSS, tau=0.5, L=100))
    assert c.sigma == 2.0 and c.tau == 0.5 and c.L == 1000


def test_kleinfall_p_q_i_an_den_grenzen():
    for p, q, i in ((0.05, 0.05, 0.05), (2.0, 0.05, 0.05), (0.05, 2.0, 2.0), (2.0, 2.0, 2.0)):
        k = ev.analyse_kleinfall(ev.Settings(p3=p, q3=q, i3=i))
        assert k.nj_ausgaenge == {True}
        assert k.regel_falsch == (abs(F(round(p * 100), 100) - F(round(q * 100), 100)) > F(round(i * 100), 100))
        assert ev.verdict_kleinfall(k)[1]


def test_kleinfall_gleichstandsfaelle_nur_wenn_betrag_p_minus_q_gleich_i():
    anzahl = 0
    for p, q, i in itertools.product([F(k, 4) for k in range(1, 9)], repeat=3):
        k = kleinfall(p, q, i)
        anzahl += k.upgma_status == "Gleichstand"
        assert (k.upgma_status == "Gleichstand") == k.regel_gleichstand
    assert anzahl == 56
