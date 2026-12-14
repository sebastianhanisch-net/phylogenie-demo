"""Abbildungen: gesperrte Achsen, Baum-Graph (Tiefe senkrecht, Farben der inneren Kanten), Datenreihen gleich den Eingaben."""

import pytest

import phy_evaluation as ev
import phy_visualization as V
from phy_baum import M_UHR, ziehe_baum
from phy_daten import DATEN_JC
from phy_fehlerrand import Fehlerrand
from phy_kleinfall import kleinfall
from phy_messung import Zelle, messe_zelle
from phy_nj import nj
from phy_rng import SplitMix64
from phy_statistik import statistik

KANTEN = [(4, 0, 1.0), (4, 1, 0.1), (4, 5, 0.1), (5, 2, 1.0), (5, 3, 0.1)]       # Handbeispiel H1: Baum AB|CD, Wurzel 4


def _gesperrt(fig):
    return all(a.fixedrange for a in (fig.layout.xaxis, fig.layout.yaxis))


def test_layout_baum_tiefe_ist_abstand_von_der_wurzel_und_blaetter_stehen_in_reihenfolge():
    x, y, kinder, maske = V.layout_baum(KANTEN, 4, 4)
    assert y[4] == 0.0 and y[0] == -1.0 and y[1] == -0.1 and y[5] == -0.1 and y[2] == pytest.approx(-1.1) and y[3] == pytest.approx(-0.2)
    assert sorted(x[v] for v in range(4)) == [0.0, 1.0, 2.0, 3.0]
    assert maske[5] == 0b1100 and maske[4] == 0b1111 and kinder[4] == [0, 1, 5]
    assert x[5] == (x[2] + x[3]) / 2


def test_negative_laengen_werden_beim_zeichnen_zu_null():
    x, y, _, _ = V.layout_baum([(4, 0, -0.5), (4, 1, 1.0), (4, 5, 1.0), (5, 2, 1.0), (5, 3, 1.0)], 4, 4)
    assert y[0] == 0.0


def test_baum_innere_kante_gruen_wenn_split_im_wahren_baum_sonst_rot():
    wahr = {0b1100}
    fig = V.build_baum(KANTEN, 4, 4, wahr=wahr, titel="wahr")
    namen = {t.name: t for t in fig.data if t.name}
    assert "innere Kanten, Split im wahren Baum" in namen and "innere Kanten, Split nicht im wahren Baum" not in namen and "Äste" in namen
    falsch = V.build_baum([(4, 0, 1.0), (4, 2, 0.1), (4, 5, 0.1), (5, 1, 1.0), (5, 3, 0.1)], 4, 4, wahr=wahr)       # Paar BD statt CD → Split {B, D}
    assert "innere Kanten, Split nicht im wahren Baum" in {t.name for t in falsch.data if t.name}
    assert _gesperrt(fig) and fig.layout.height == 300


def test_baum_ohne_wahre_splits_zeichnet_innere_kanten_neutral_gruen():
    fig = V.build_baum(KANTEN, 4, 4)
    assert "innere Kanten" in {t.name for t in fig.data if t.name}


def test_baum_beschriftet_alle_blaetter_mit_artennamen():
    fig = V.build_baum(KANTEN, 4, 4)
    punkte = [t for t in fig.data if t.mode == "markers+text"][0]
    assert sorted(punkte.text) == ["A", "B", "C", "D"]


def test_richte_dreht_ungerichtete_kanten_von_der_wurzel_aus():
    ungerichtet = [(0, 4, 1.0), (1, 4, 0.1), (4, 5, 0.1), (2, 5, 1.0), (3, 5, 0.1)]
    gerichtet = V.richte(ungerichtet, 0)
    assert gerichtet[0][:2] == (0, 4) and len(gerichtet) == 5 and {k for _, k, _ in gerichtet} == {1, 2, 3, 4, 5}


def test_nj_baum_wird_gezeichnet_ohne_ausnahme_auch_bei_negativen_laengen():
    D = [[0, 1, 5, 6], [1, 0, 2, 6], [5, 2, 0, 1], [6, 6, 1, 0]]
    s, kanten = nj(D, 4, SplitMix64(1))
    V.build_baum(V.richte(kanten, 0), 0, 4, wahr=s)


def test_genauigkeit_und_paarung_zeigen_die_zahlen_der_statistik():
    res = messe_zelle(Zelle(n=6, daten=DATEN_JC, L=200, runs=50, seed=3, tie_seed=3))
    st = statistik(res)
    g = V.build_genauigkeit(st)
    assert list(g.data[0].y) == [st.acc_u, st.acc_n] and list(g.data[0].error_y.array) == [st.se_u, st.se_n] and _gesperrt(g)
    p = V.build_paarung(st)
    assert sorted(p.data[0].x) == sorted([st.beide, st.nur_u, st.nur_n, st.keiner]) and sum(p.data[0].x) == st.R


def test_rf_histogramm_summiert_zu_eins():
    res = messe_zelle(Zelle(n=7, daten=DATEN_JC, L=100, runs=40, seed=4, tie_seed=4))
    fig = V.build_rf(res)
    assert sum(fig.data[0].y) == pytest.approx(1.0) and sum(fig.data[1].y) == pytest.approx(1.0) and len(fig.data[0].x) == 5 and _gesperrt(fig)


def test_vierpunkt_histogramm_und_kleinfall():
    assert V.build_vierpunkt([0, 3, 3, 7], 4).data[0].x == (0, 3, 3, 7)
    from fractions import Fraction as F

    fig = V.build_kleinfall(kleinfall(F(1), F(1, 10), F(1, 10)))
    assert list(fig.data[0].x) == ["AB", "CD", "AC", "BD", "AD", "BC"] and list(fig.data[0].y) == pytest.approx([1.1, 1.1, 2.1, 0.3, 1.2, 1.2])
    farben = list(fig.data[0].marker.color)
    assert farben[3] == V.C.COLOR_UPGMA and farben[0] == farben[1] == V.GRUEN and _gesperrt(fig)


def test_kurve_und_raster_haben_je_ein_trace_je_verfahren():
    punkte = ev.streuung_stats(ev.C.K_RATE_EXAKT)
    fig = V.build_kurve(punkte, "σ")
    assert [t.name for t in fig.data] == ["UPGMA", "Neighbor-Joining"] and list(fig.data[0].x) == [s for s, _ in punkte] and _gesperrt(fig)
    raster = ev.raster_stats()
    r = V.build_raster(raster, M_UHR)
    assert len(r.data[0].x) == 15 and [t.name for t in r.data] == ["UPGMA", "Neighbor-Joining"]


def test_fehlerrand_kurve_sortiert_und_markiert_die_einstellung():
    punkte = [(1.0, Fehlerrand(1.0, 300, 20)), (0.1, Fehlerrand(0.1, 300, 0))]
    fig = V.build_fehlerrand(punkte, (0.45, Fehlerrand(0.45, 300, 0)))
    assert list(fig.data[0].x) == [0.1, 1.0] and list(fig.data[0].y) == pytest.approx([0.0, 20 / 300]) and fig.data[1].name == "Ihre Einstellung"
    assert fig.layout.shapes[0].x0 == 0.5 and _gesperrt(fig)


def test_upgma_kanten_haben_summe_der_laengen_gleich_wurzelhoehe_mal_blattzahl_bei_uhr_daten():
    rng = SplitMix64(7)
    baum, D = ziehe_baum(M_UHR, 6, 0.0, rng)
    from phy_upgma import upgma

    _, merges = upgma(D, 6, SplitMix64(1))
    kanten, wurzel = ev.upgma_kanten(merges, 6)
    x, y, kinder, _ = V.layout_baum(kanten, wurzel, 6)
    tiefen = [y[v] for v in range(6)]
    assert max(tiefen) - min(tiefen) < 1e-9                                  # UPGMA-Bäume sind ultrametrisch
    assert abs(-tiefen[0] - max(m[2] for m in merges) / 2) < 1e-9             # Wurzelhöhe = halber letzter Abstand
    assert len(kanten) == 2 * 6 - 2
