"""Handwerte (von Hand nachgerechnete Mini-Instanzen), mit zweitem Rechenweg: Brüche, Aufzählung, scipy.

H1 vier Arten (UPGMA falsch, NJ richtig), H2 Vierpunktbedingung (alle 4096 Matrizen 4 × 4 mit Einträgen 1 bis 4), H3 Zahl der Topologien und Robinson–Foulds,
H4 UPGMA von Hand und gegen scipy, H5 Fehlerrand von NJ, H7 einzelne Zahlen. (Ein H6 gibt es nicht: der Dasgupta-Reiter entfällt.)"""

import itertools
from fractions import Fraction as F

import helpers as H
import pytest

from phy_baum import M_EXP, M_UHR, abstaende, splits_wahr, ziehe_baum
from phy_fehlerrand import RAND_E, vier_arten_rand
from phy_kleinfall import WAHRER_SPLIT, abstaende_vier, kleinfall
from phy_masse import (
    anzahl_topologien,
    doppelfakultaet,
    erwarteter_rf_normiert,
    norm_split,
    rf,
    vierpunkt_erfuellt,
)
from phy_nj import nj, nj_q
from phy_rng import SplitMix64
from phy_upgma import FesteWahl, upgma


# ------------------------------------------------------------------------------------------------------------------------------- H1
def test_h1_abstaende_von_hand(h1):
    D = h1
    assert (D[0][1], D[2][3], D[0][2], D[1][3], D[0][3], D[1][2]) == (F(11, 10), F(11, 10), F(21, 10), F(3, 10), F(6, 5), F(6, 5))


def test_h1_abstaende_aus_dem_baum_zweites_verfahren(h1):
    kanten = [(0, 4, F(1)), (1, 4, F(1, 10)), (4, 5, F(1, 10)), (2, 5, F(1)), (3, 5, F(1, 10))]
    assert H.baumabstaende(kanten, 4) == h1
    assert H.splits_aus_kanten(kanten, 4) == {0b1100} == set(WAHRER_SPLIT)


def test_h1_upgma_verbindet_b_und_d_und_liegt_falsch(h1):
    splits, merges = upgma(h1, 4, FesteWahl(0), eps=0)
    assert merges[0] == (0b0010, 0b1000, F(3, 10))          # B und D bei 3/10
    assert splits == {0b1010} and splits != set(WAHRER_SPLIT)


def test_h1_nj_zeilensummen_und_q_werte_von_hand(h1):
    d = {a: {b: h1[a][b] for b in range(4) if b != a} for a in range(4)}
    S, Q = nj_q(d, list(range(4)))
    assert (S[0], S[1], S[2], S[3]) == (F(22, 5), F(13, 5), F(22, 5), F(13, 5))
    assert Q[(0, 1)] == Q[(2, 3)] == F(-24, 5)
    assert Q[(0, 2)] == Q[(0, 3)] == Q[(1, 2)] == Q[(1, 3)] == F(-23, 5)


def test_h1_nj_findet_baum_und_astlaengen(h1):
    for k in (0, 1):
        splits, kanten = nj(h1, 4, FesteWahl(k), eps=0)
        assert splits == set(WAHRER_SPLIT)
        assert H.baumabstaende(kanten, 4) == h1


def test_h1_fehlerfinder_nj_ohne_s_term_faellt_durch(h1):
    """Ohne den Term S ist NJ im ersten Schritt UPGMA: Dieser Test findet den absichtlich eingebauten Fehler."""
    splits, _ = nj(h1, 4, FesteWahl(0), eps=0, ohne_s_term=True)
    assert splits != set(WAHRER_SPLIT)


def test_h1_raster_512_faelle_regel_p_minus_q_gegen_i():
    """p, q, i in Vierteln von 1/4 bis 2 (512 Fälle): UPGMA falsch genau dann, wenn |p − q| > i; bei Gleichheit entscheidet das Los; NJ immer richtig."""
    zaehler = {"richtig": 0, "falsch": 0, "Gleichstand": 0}
    for p, q, i in itertools.product([F(k, 4) for k in range(1, 9)], repeat=3):
        k = kleinfall(p, q, i)
        assert k.nj_ausgaenge == {True}
        if abs(p - q) < i:
            assert k.upgma_ausgaenge == {True}
        elif abs(p - q) > i:
            assert k.upgma_ausgaenge == {False}
        else:
            assert k.upgma_ausgaenge == {True, False}
        zaehler[k.upgma_status] += 1
    assert zaehler == {"richtig": 344, "falsch": 112, "Gleichstand": 56}


def test_h1_raster_zweiter_rechenweg_ohne_die_demo_verfahren():
    """Der erste Schritt von UPGMA ist der kleinste Abstand. Die richtigen Paare AB und CD haben p + q, das Paar BD hat 2q + i (kleiner genau wenn p − q > i), das Paar AC hat
    2p + i (kleiner genau wenn q − p > i), AD und BC sind immer größer: ein falsches Paar ist strikt kleiner genau wenn |p − q| > i (Handrechnung, ohne die Verfahren)."""
    for p, q, i in itertools.product([F(k, 4) for k in range(1, 9)], repeat=3):
        D = abstaende_vier(p, q, i)
        kleinster = min(D[a][b] for a, b in itertools.combinations(range(4), 2))
        erster_falsch = kleinster < D[0][1]          # ein Paar, das nicht AB oder CD ist, ist strikt kleiner als AB = CD
        assert erster_falsch == (abs(p - q) > i)


# ------------------------------------------------------------------------------------------------------------------------------- H2
def _hand_baum():
    kanten = [(0, 5, F(1)), (1, 5, F(2)), (5, 6, F(1)), (2, 6, F(3)), (6, 7, F(2)), (3, 7, F(4)), (4, 7, F(5))]
    return kanten


def test_h2_abstaende_von_hand_und_vierpunkt():
    D = H.baumabstaende(_hand_baum(), 5)
    hand = {(0, 1): 3, (0, 2): 5, (0, 3): 8, (0, 4): 9, (1, 2): 6, (1, 3): 9, (1, 4): 10, (2, 3): 9, (2, 4): 10, (3, 4): 9}
    assert all(D[a][b] == hand[(a, b)] for (a, b) in hand)
    assert all(vierpunkt_erfuellt(D, *q) for q in itertools.combinations(range(5), 4))
    assert (D[0][1] + D[2][3], D[0][2] + D[1][3], D[0][3] + D[1][2]) == (12, 14, 14)
    splits, kanten = nj(D, 5, FesteWahl(0), eps=0)
    assert splits == H.splits_aus_kanten(_hand_baum(), 5) and H.baumabstaende(kanten, 5) == D


def test_h2_verletzung_durch_einen_abstand():
    D = H.baumabstaende(_hand_baum(), 5)

    def verletzt(M):
        return sum(0 if vierpunkt_erfuellt(M, *q) else 1 for q in itertools.combinations(range(5), 4))

    for wert, erwartet in ((9, 0), (12, 0), (14, 2), (20, 3)):
        M = [list(z) for z in D]
        M[3][4] = M[4][3] = F(wert)
        assert verletzt(M) == erwartet, wert


def test_h2_alle_4096_matrizen_4x4_988_erfuellen_die_bedingung():
    anzahl = {"vp": 0, "mit_dreieck": 0, "nur_negativ": 0}
    for werte in itertools.product(range(1, 5), repeat=6):
        D = [[F(0)] * 4 for _ in range(4)]
        for (a, b), v in zip(itertools.combinations(range(4), 2), werte):
            D[a][b] = D[b][a] = F(v)
        vp = vierpunkt_erfuellt(D, 0, 1, 2, 3)
        dreieck = all(D[a][b] <= D[a][c] + D[c][b] for a, b, c in itertools.permutations(range(4), 3))
        _, kanten = nj(D, 4, FesteWahl(0), eps=0)
        reproduziert = H.baumabstaende(kanten, 4) == D
        assert reproduziert == vp                                   # NJ stellt D genau dann wieder her, wenn die Vierpunktbedingung gilt
        if vp:
            anzahl["vp"] += 1
            if dreieck:
                anzahl["mit_dreieck"] += 1
                assert all(laenge >= 0 for _, _, laenge in kanten)
            else:
                anzahl["nur_negativ"] += 1
                assert any(laenge < 0 for _, _, laenge in kanten)
    assert anzahl == {"vp": 988, "mit_dreieck": 764, "nur_negativ": 224}


def test_h2_zufallsbaeume_nj_stellt_baum_und_abstaende_wieder_her():
    rng = SplitMix64(2026)
    for n in (5, 6, 7):
        for _ in range(60):
            kanten = H.zufallskanten(n, rng, 1, 9)
            D = H.baumabstaende(kanten, n)
            splits, nk = nj(D, n, FesteWahl(0), eps=0)
            assert splits == H.splits_aus_kanten(kanten, n) and H.baumabstaende(nk, n) == D


# ------------------------------------------------------------------------------------------------------------------------------- H3
def test_h3_zahl_der_topologien_und_rf_aufzaehlung_gegen_formel():
    erwartet = {4: 3, 5: 15, 6: 105, 7: 945}
    for n in (4, 5, 6, 7):
        tops = H.alle_topologien(n)
        assert len(tops) == len(set(tops)) == anzahl_topologien(n) == erwartet[n]
        assert all(len(t) == n - 3 for t in tops)
        assert len(set().union(*tops)) == 2 ** (n - 1) - n - 1
        gesamt = groesst = 0
        for t1 in tops:
            for t2 in tops:
                r = rf(t1, t2)
                gesamt += r
                groesst = max(groesst, r)
        assert groesst == 2 * (n - 3)
        assert F(gesamt, 2 * (n - 3) * len(tops) ** 2) == erwarteter_rf_normiert(n)


def test_h3_vergleichswerte_n_6_12_24():
    assert [round(float(erwarteter_rf_normiert(n)), 4) for n in (6, 12, 24)] == [0.8735, 0.9767, 0.9926]


def test_h3_zahlen_der_topologien_gross():
    assert doppelfakultaet(15) == 2027025 and doppelfakultaet(35) == 221643095476699771875
    assert anzahl_topologien(12) == 654729075


def test_h3_rf_ist_metrik_und_gleich_zwei_mal_fehlende_splits():
    t7 = H.alle_topologien(7)
    rng = SplitMix64(11)
    for _ in range(500):
        a, b, c = t7[rng.below(945)], t7[rng.below(945)], t7[rng.below(945)]
        assert rf(a, c) <= rf(a, b) + rf(b, c) and rf(a, b) == rf(b, a)
        assert rf(a, b) == 2 * len(a - b) == 2 * len(b - a)


def test_h3_ein_vertauschtes_blatt_aendert_einen_von_zwei_splits():
    a = H.splits_aus_kanten([(0, 5, 1), (1, 5, 1), (5, 6, 1), (2, 6, 1), (6, 7, 1), (3, 7, 1), (4, 7, 1)], 5)
    b = H.splits_aus_kanten([(0, 5, 1), (2, 5, 1), (5, 6, 1), (1, 6, 1), (6, 7, 1), (3, 7, 1), (4, 7, 1)], 5)
    assert rf(a, b) == 2 and len(a) == len(b) == 2


def test_norm_split_randfaelle():
    assert norm_split(0b0001, 5) is None                 # nur Blatt 0: trivial
    assert norm_split(0b10, 5) is None                   # ein einzelnes Blatt
    assert norm_split(0b11110, 5) is None                # Gegenseite hat ein Blatt
    assert norm_split(0b00110, 5) == 0b00110
    assert norm_split(0b11001, 5) == 0b00110             # Gegenseite wird normiert (ohne Blatt 0)


# ------------------------------------------------------------------------------------------------------------------------------- H4
def test_h4_upgma_von_hand():
    D = [[F(x) for x in z] for z in [[0, 2, 6, 10], [2, 0, 6, 10], [6, 6, 0, 8], [10, 10, 8, 0]]]
    splits, merges = upgma(D, 4, FesteWahl(0), eps=0)
    assert [(a | b, h) for a, b, h in merges] == [(0b0011, 2), (0b0111, 6), (0b1111, F(28, 3))]
    assert splits == {0b1100}


def _wpgma(D, n):
    """UPGMA mit ungewichtetem Mittel der Mittel (WPGMA): der absichtliche Fehler der Tests."""
    d = {i: {j: D[i][j] for j in range(n) if j != i} for i in range(n)}
    maske = {i: 1 << i for i in range(n)}
    aktiv = list(range(n))
    nxt = n
    ergebnis = []
    while len(aktiv) > 1:
        i, j = min(((a, b) for x, a in enumerate(aktiv) for b in aktiv[x + 1:]), key=lambda p: d[p[0]][p[1]])
        ergebnis.append(maske[i] | maske[j])
        maske[nxt] = maske[i] | maske[j]
        d[nxt] = {}
        for k in aktiv:
            if k not in (i, j):
                d[nxt][k] = d[k][nxt] = (d[i][k] + d[j][k]) / 2
        aktiv = [k for k in aktiv if k not in (i, j)] + [nxt]
        nxt += 1
    return ergebnis


def test_h4_upgma_gleich_scipy_average_und_wpgma_weicht_ab():
    pytest.importorskip("scipy")
    import numpy as np
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    rng = SplitMix64(808)
    wpgma_anders = 0
    for _ in range(200):
        n = 8
        M = [[F(0)] * n for _ in range(n)]
        for a, b in itertools.combinations(range(n), 2):
            M[a][b] = M[b][a] = F(rng.below(1000000) + 1, 100003)
        _, merges = upgma(M, n, FesteWahl(0), eps=0)
        Mf = np.array([[float(x) for x in z] for z in M])
        Z = linkage(squareform(Mf), method="average")
        masken = {i: 1 << i for i in range(n)}
        ref = []
        for r, zeile in enumerate(Z):
            masken[n + r] = masken[int(zeile[0])] | masken[int(zeile[1])]
            ref.append((masken[n + r], float(zeile[2])))
        mine = [(a | b, float(h)) for a, b, h in merges]
        assert [x[0] for x in mine] == [x[0] for x in ref]
        assert np.allclose([x[1] for x in mine], [x[1] for x in ref], rtol=1e-12)
        if _wpgma(M, n) != [m[0] | m[1] for m in merges]:
            wpgma_anders += 1
    assert wpgma_anders > 0                       # der Fehlerfinder (WPGMA statt UPGMA) fällt in mindestens einer Matrix auf


def test_h4_uhr_baeume_mit_exakten_daten_beide_verfahren_stellen_den_baum_wieder_her():
    rng = SplitMix64(31)
    tie = SplitMix64(32)
    for _ in range(100):
        baum, D = ziehe_baum(M_UHR, 8, 0.0, rng)
        wahr = splits_wahr(baum)
        assert upgma(D, 8, tie)[0] == wahr
        assert nj(D, 8, tie)[0] == wahr
        # ultrametrisch: die zwei größten der drei Abstände eines Tripels sind gleich
        assert all(D[i][k] <= max(D[i][j], D[j][k]) + 1e-12 for i, j, k in itertools.permutations(range(8), 3))


def test_ohne_uhr_exakt_nj_richtig_upgma_meist_falsch():
    rng = SplitMix64(33)
    tie = SplitMix64(34)
    nj_richtig = upgma_richtig = 0
    for _ in range(100):
        baum, D = ziehe_baum(M_EXP, 12, 0.0, rng)
        wahr = splits_wahr(baum)
        nj_richtig += nj(D, 12, tie)[0] == wahr
        upgma_richtig += upgma(D, 12, tie)[0] == wahr
    assert nj_richtig == 100 and upgma_richtig <= 5


# ------------------------------------------------------------------------------------------------------------------------------- H5
def test_h5_fehlerrand_vier_arten_kippt_bei_e_gleich_halber_innerer_kante():
    ergebnis = {}
    for e in RAND_E:
        kand, ausgaenge = vier_arten_rand(e)
        ergebnis[e] = ausgaenge
    assert ergebnis[F(2, 5)] == {True} and ergebnis[F(49, 100)] == {True}
    assert ergebnis[F(1, 2)] == {True, False}                       # Gleichstand der Q-Werte
    assert ergebnis[F(51, 100)] == {False} and ergebnis[F(3, 5)] == {False}


def test_h5_gleichstand_bei_e_gleich_halb_vier_kandidaten():
    kand, _ = vier_arten_rand(F(1, 2))
    assert set(kand) == {(0, 1), (2, 3), (0, 2), (1, 3)}


# ------------------------------------------------------------------------------------------------------------------------------- H7
def test_h7_einzelzahlen():
    assert doppelfakultaet(19) == 654729075 and doppelfakultaet(43) == 1 * 3 * 5 * 7 * 9 * 11 * 13 * 15 * 17 * 19 * 21 * 23 * 25 * 27 * 29 * 31 * 33 * 35 * 37 * 39 * 41 * 43
    assert 5 ** 3 == 125 and anzahl_topologien(5) == 15           # beschriftete Bäume (Cayley) gegen Topologien mit beschrifteten Blättern
    assert erwarteter_rf_normiert(4) == F(2, 3)


def test_baum_abstaende_gleich_zweitem_verfahren():
    """`phy_baum.abstaende` gegen die unabhängige Wegberechnung der Tests (ungewurzelte Kanten aus der gezogenen Baumliste)."""
    rng = SplitMix64(5)
    for modell in (M_UHR, M_EXP):
        for n in (4, 5, 9):
            baum, D = ziehe_baum(modell, n, 0.0, rng)
            ref = H.baumabstaende([(a, b, laenge) for a, b, laenge in baum.kanten], n)
            assert all(abs(D[i][j] - float(ref[i][j])) < 1e-9 for i in range(n) for j in range(n))
            assert splits_wahr(baum) == H.splits_aus_kanten(list(baum.kanten), n)
            assert abs(sum(D[i][j] for i in range(n) for j in range(i + 1, n)) / (n * (n - 1) / 2) - 0.6) < 1e-9
            assert abstaende(baum) == D or all(abs(abstaende(baum)[i][j] - D[i][j]) < 1e-12 for i in range(n) for j in range(n))
