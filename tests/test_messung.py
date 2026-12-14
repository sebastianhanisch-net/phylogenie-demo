"""Messzellen: Buchführung der Läufe (unabhängig neu gezählt), Strom-Eigenschaft, Seeds, Kennzahlen (`phy_statistik`) gegen numpy."""

import math

import numpy as np
import pytest

from phy_baum import M_EXP, M_LN, M_RATE, M_UHR, splits_wahr, ziehe_baum
from phy_daten import DATEN_EXAKT, DATEN_GAUSS, DATEN_JC
from phy_masse import erwarteter_rf_normiert
from phy_messung import Zelle, messe_zelle, mix_seed, ziehe_lauf
from phy_nj import nj
from phy_rng import SplitMix64
from phy_statistik import BELEGT_AB_SE, se_anteil, se_mittel, statistik, z_wert
from phy_upgma import upgma


def _zelle(**kw):
    basis = dict(n=7, modell=M_UHR, sigma=0.0, daten=DATEN_GAUSS, tau=0.2, L=1000, runs=60, seed=11, tie_seed=12)
    basis.update(kw)
    return Zelle(**basis)


def test_buchfuehrung_gegen_unabhaengige_neuzaehlung():
    z = _zelle()
    res = messe_zelle(z)
    rng, tie = SplitMix64(z.seed), SplitMix64(z.tie_seed)
    u, nn, beide, nur_u, nur_n, keiner, mu, mn = [], [], 0, 0, 0, 0, [], []
    for _ in range(z.runs):
        _, wahr, E, _ = ziehe_lauf(z, rng)
        su, _ = upgma(E, z.n, tie)
        sn, _ = nj(E, z.n, tie)
        cu, cn = su == wahr, sn == wahr
        u.append(cu)
        nn.append(cn)
        beide += cu and cn
        nur_u += cu and not cn
        nur_n += cn and not cu
        keiner += not cu and not cn
        mu.append(len(wahr - su))
        mn.append(len(wahr - sn))
    assert (res.beide, res.nur_u, res.nur_n, res.keiner) == (beide, nur_u, nur_n, keiner)
    assert res.richtig_u == sum(u) and res.richtig_n == sum(nn) and res.R == z.runs
    assert res.beide + res.nur_u + res.nur_n + res.keiner == z.runs
    assert res.m_u == sum(mu) and res.m_n == sum(mn) and res.m2_u == sum(x * x for x in mu) and res.m2_n == sum(x * x for x in mn)
    assert res.md == sum(b - a for a, b in zip(mu, mn)) and res.md2 == sum((b - a) ** 2 for a, b in zip(mu, mn))
    assert res.hist_u == [mu.count(k) for k in range(z.n - 2)] and res.hist_n == [mn.count(k) for k in range(z.n - 2)]
    assert sum(res.hist_u) == sum(res.hist_n) == z.runs and res.hist_u[0] == res.richtig_u


@pytest.mark.parametrize("daten", [DATEN_EXAKT, DATEN_GAUSS, DATEN_JC])
def test_die_laeufe_eines_kleineren_r_sind_der_anfang_des_groesseren(daten):
    klein = messe_zelle(_zelle(daten=daten, runs=20, n=6), matrizen=True)
    gross = messe_zelle(_zelle(daten=daten, runs=50, n=6), matrizen=True)
    assert np.array_equal(klein.matrizen, gross.matrizen[:20])


def test_gleiche_seeds_gleiche_ergebnisse_andere_seeds_andere():
    a = messe_zelle(_zelle())
    b = messe_zelle(_zelle())
    c = messe_zelle(_zelle(seed=99))
    d = messe_zelle(_zelle(tie_seed=99))
    assert (a.beide, a.nur_u, a.nur_n, a.hist_u, a.hist_n) == (b.beide, b.nur_u, b.nur_n, b.hist_u, b.hist_n)
    assert (a.beide, a.nur_u, a.nur_n, a.m_u, a.m_n) != (c.beide, c.nur_u, c.nur_n, c.m_u, c.m_n)
    assert d.zelle.tie_seed == 99


def test_mix_seed_ist_deterministisch_und_ohne_hash():
    assert mix_seed(1, 2, 3) == mix_seed(1, 2, 3) and mix_seed(1, 2, 3) != mix_seed(1, 3, 2)
    assert 0 <= mix_seed(5, 5) < 2 ** 64
    assert mix_seed(200395, 1, 0, 1) == mix_seed(200395, 1, 0, 1)


def test_exakte_daten_mit_uhr_beide_verfahren_immer_richtig():
    res = messe_zelle(_zelle(daten=DATEN_EXAKT, runs=80, n=9))
    assert res.richtig_u == res.richtig_n == 80 and res.nur_u == res.nur_n == res.keiner == 0 and res.m_u == res.m_n == 0


def test_ohne_uhr_exakt_nj_immer_richtig():
    res = messe_zelle(_zelle(modell=M_EXP, daten=DATEN_EXAKT, runs=60, n=9))
    assert res.richtig_n == 60 and res.richtig_u < 10


@pytest.mark.parametrize("modell,sigma", [(M_UHR, 0.0), (M_EXP, 0.0), (M_LN, 1.0), (M_LN, 0.0), (M_RATE, 0.0), (M_RATE, 0.5)])
def test_baeume_mittlerer_abstand_ist_0_komma_6_und_splits_zahl(modell, sigma):
    rng = SplitMix64(5)
    for n in (4, 7, 12):
        baum, D = ziehe_baum(modell, n, sigma, rng)
        mittel = sum(D[i][j] for i in range(n) for j in range(i + 1, n)) / (n * (n - 1) / 2)
        assert abs(mittel - 0.6) < 1e-9
        assert len(splits_wahr(baum)) == n - 3
        assert all(laenge > 0 for _, _, laenge in baum.kanten)


def test_ratenstreuung_null_ist_die_uhr_und_aendert_die_zufallszahlen_nicht():
    a = ziehe_baum(M_UHR, 8, 0.0, SplitMix64(3))
    b = ziehe_baum(M_RATE, 8, 0.0, SplitMix64(3))
    assert a[0] == b[0] and a[1] == b[1]


def test_ratenstreuung_zerstoert_die_uhr():
    rng = SplitMix64(9)
    spannweiten = []
    for _ in range(30):
        baum, _ = ziehe_baum(M_RATE, 8, 0.6, rng)
        eltern = {k: (e, laenge) for e, k, laenge in baum.kanten}
        tiefen = []
        for blatt in range(8):
            v, h = blatt, 0.0
            while v in eltern:
                e, laenge = eltern[v]
                h += laenge
                v = e
            tiefen.append(h)
        spannweiten.append(max(tiefen) - min(tiefen))
    assert min(spannweiten) > 1e-6


# ---------------------------------------------------------------------------------------------------------------------- Kennzahlen
def test_se_anteil_und_se_mittel_gegen_numpy():
    assert se_anteil(30, 100) == pytest.approx(math.sqrt(0.3 * 0.7 / 100))
    assert se_anteil(0, 50) == 0.0 and se_anteil(50, 50) == 0.0
    werte = [0, 1, 1, 2, 5, 0, 3]
    assert se_mittel(sum(werte), sum(w * w for w in werte), len(werte)) == pytest.approx(np.std(werte, ddof=1) / math.sqrt(len(werte)))
    assert se_mittel(3, 3, 1) == 0.0


def test_z_wert_randfaelle():
    assert z_wert(0.0, 0.0) == 0.0 and z_wert(0.5, 0.0) == math.inf and z_wert(-0.5, 0.0) == -math.inf
    assert z_wert(0.2, 0.1) == pytest.approx(2.0)


def test_statistik_gepaarte_differenz_gegen_numpy():
    res = messe_zelle(_zelle(n=8, runs=120, tau=0.25))
    st = statistik(res)
    assert st.diff == pytest.approx(res.nur_n / res.R - res.nur_u / res.R)
    d_ref = np.array([1] * res.nur_n + [-1] * res.nur_u + [0] * (res.R - res.nur_n - res.nur_u))
    assert st.se_diff == pytest.approx(np.std(d_ref, ddof=1) / math.sqrt(res.R))
    assert st.z == pytest.approx(st.diff / st.se_diff)
    assert (st.acc_u, st.acc_n) == (res.richtig_u / res.R, res.richtig_n / res.R)
    assert st.falsch_zufall == pytest.approx(float(erwarteter_rf_normiert(8)))
    assert st.falsch_u == pytest.approx(res.m_u / res.R / 5)


@pytest.mark.parametrize("z,urteil", [(2.0, "NJ vorn"), (1.999, "innerhalb der Streuung"), (-2.0, "UPGMA vorn"), (-1.5, "innerhalb der Streuung")])
def test_urteil_an_der_schwelle_zwei_se_ist_einschliesslich(z, urteil):
    from phy_statistik import Stat

    st = Stat(R=100, n=8, acc_u=0.5, acc_n=0.5, se_u=0.05, se_n=0.05, diff=0.02 * z, se_diff=0.02, z=z, beide=50, nur_u=5, nur_n=5, keiner=40, m_u=0.5, m_n=0.5, falsch_u=0.1, falsch_n=0.1,
              se_falsch_u=0.01, se_falsch_n=0.01, falsch_zufall=0.9, diff_falsch=0.0, se_diff_falsch=0.01, gesaettigt=0)
    assert BELEGT_AB_SE == 2.0 and st.urteil == urteil


def test_urteil_gleich_wenn_kein_lauf_einen_unterschied_hat():
    st = statistik(messe_zelle(_zelle(daten=DATEN_EXAKT, runs=30)))
    assert st.urteil == "gleich" and st.z == 0.0 and not st.belegt
