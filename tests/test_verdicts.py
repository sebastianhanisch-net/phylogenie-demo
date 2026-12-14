"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Kennzahlen, nicht Seeds. Damit prüft der Test die Grenzen (2 SE) und jede genannte Zahl direkt."""

from fractions import Fraction as F

import phy_constants as C
import phy_evaluation as ev
from phy_baum import M_EXP, M_UHR
from phy_daten import DATEN_EXAKT, DATEN_GAUSS, DATEN_JC
from phy_fehlerrand import Fehlerrand
from phy_kleinfall import kleinfall
from phy_messung import Ergebnis, Zelle
from phy_statistik import Stat


def _stat(**kw):
    basis = dict(R=600, n=12, acc_u=0.65, acc_n=0.55, se_u=0.0196, se_n=0.0203, diff=-0.10, se_diff=0.02, z=-5.0, beide=300, nur_u=80, nur_n=20, keiner=200, m_u=0.4, m_n=0.7,
                 falsch_u=0.05, falsch_n=0.08, se_falsch_u=0.004, se_falsch_n=0.005, falsch_zufall=0.9767, diff_falsch=0.03, se_diff_falsch=0.004, gesaettigt=0)
    basis.update(kw)
    return Stat(**basis)


Z = Zelle(n=12, modell=M_UHR, daten=DATEN_JC, L=1000, runs=600)


# ---------------------------------------------------------------------------------------------------------------------- Rangfolge
def test_rangfolge_upgma_vorn_nennt_zahlen_und_voraussetzung():
    kind, text = ev.verdict_rangfolge(Z, _stat())
    assert kind == "success"
    for erwartet in ("Sequenzen mit 1000 Positionen, n = 12, 600 Läufe", "UPGMA 0,650 (SE 0,020)", "NJ 0,550 (SE 0,020)", "NJ − UPGMA −0,100 (SE 0,020)", "beide richtig in 300",
                     "nur UPGMA in 80", "nur NJ in 20", "keines in 200", "UPGMA liegt vorn (5,0 SE, belegt ab 2 SE)", "nicht für jede Reglerstellung"):
        assert erwartet in text, erwartet


def test_rangfolge_nj_vorn():
    kind, text = ev.verdict_rangfolge(Z, _stat(diff=0.2, z=10.0, nur_u=10, nur_n=110))
    assert kind == "success" and "NJ liegt vorn (10,0 SE" in text and "NJ − UPGMA +0,200" in text


def test_rangfolge_schwelle_zwei_se_einschliesslich():
    assert ev.verdict_rangfolge(Z, _stat(z=-2.0))[0] == "success"
    kind, text = ev.verdict_rangfolge(Z, _stat(z=-1.99))
    assert kind == "info" and "innerhalb der Streuung (2,0 SE, belegt erst ab 2 SE)" in text and "Zufalls-Seed" in text


def test_rangfolge_gleich_nennt_den_gemeinsamen_wert():
    kind, text = ev.verdict_rangfolge(Zelle(n=12, daten=DATEN_EXAKT), _stat(acc_u=1.0, acc_n=1.0, diff=0.0, z=0.0, nur_u=0, nur_n=0, beide=600, keiner=0))
    assert kind == "info" and "in jedem Lauf gleich oft richtig (Genauigkeit 1,000" in text and "kein Unterschied" in text


def test_rangfolge_nennt_saettigung_nur_wenn_vorhanden():
    assert "gesättigten Paar" not in ev.verdict_rangfolge(Z, _stat())[1]
    assert "gesättigten Paar (Anteil verschiedener Positionen auf 0,74 gekappt): 13" in ev.verdict_rangfolge(Z, _stat(gesaettigt=13))[1]


# ---------------------------------------------------------------------------------------------------------------------- RF
def _res(hist_u, hist_n):
    return Ergebnis(zelle=Z, hist_u=hist_u, hist_n=hist_n)


def test_rf_nennt_anteil_falscher_splits_und_zufallsbaum():
    res = _res([450, 150, 0] + [0] * 7, [400, 140, 60] + [0] * 7)
    kind, text = ev.verdict_rf(Z, _stat(), res)
    assert kind == "info"
    for erwartet in ("Genauigkeit UPGMA 0,650, NJ 0,550", "nur 5,0 % (SE 0,4 %) bzw. 8,0 % (SE 0,5 %) der 9 Splits falsch", "(je Lauf fehlen im Mittel 0,40 bzw. 0,70)",
                     "in 100 % (UPGMA) bzw. 90 % (NJ) der Läufe fehlt höchstens ein Split", "Zufallsbaum hätte im Mittel 97,7 %"):
        assert erwartet in text, erwartet


def test_rf_ohne_fehler_sagt_null_falsche_splits():
    kind, text = ev.verdict_rf(Z, _stat(m_u=0, m_n=0), _res([600] + [0] * 9, [600] + [0] * 9))
    assert "alle 9 Splits (0 falsche Splits)" in text and "97,7 %" in text


def test_anteil_hoechstens():
    assert ev.anteil_hoechstens([5, 3, 2], 0) == 0.5 and ev.anteil_hoechstens([5, 3, 2], 1) == 0.8 and ev.anteil_hoechstens([5, 3, 2], 5) == 1.0


# ---------------------------------------------------------------------------------------------------------------------- Vierpunkt
def _vp(verletzt, gesamt=297000, alle=0, eps=0.0, runs=600):
    return ev.Vierpunkt(n=12, runs=runs, je_lauf=None, je_lauf_gesamt=495, verletzt=verletzt, gesamt=gesamt, alle_erfuellt=alle, eps=eps)


def test_vierpunkt_keine_verletzung():
    kind, text = ev.verdict_vierpunkt(Zelle(n=12, daten=DATEN_EXAKT), _vp(0, alle=600))
    assert kind == "info" and "keiner von 297.000 Vierlingen" in text and "in allen 600 Läufen" in text


def test_vierpunkt_verletzungen_mit_und_ohne_toleranz():
    kind, text = ev.verdict_vierpunkt(Z, _vp(29700, alle=3))
    assert "29.700 von 297.000 Vierlingen (10,0 %)" in text and "alle Vierlinge erfüllt in 3 von 600 Läufen" in text and "hier gelten 3 von 600 Läufen als Baumdaten" in text
    text2 = ev.verdict_vierpunkt(Z, _vp(29700, alle=3, eps=0.25))[1]
    assert "bei einer Toleranz von 0,25 × mittlere Astlänge" in text2 and "hier gelten" not in text2


def test_vierpunkt_ohne_toleranz_satz_nur_bei_verrauschten_daten():
    assert "hier gelten" not in ev.verdict_vierpunkt(Zelle(n=12, daten=DATEN_EXAKT), _vp(10, alle=500))[1]


# ---------------------------------------------------------------------------------------------------------------------- Kleinfall (Handwerte H1)
def test_kleinfall_upgma_falsch_h1():
    kind, text = ev.verdict_kleinfall(kleinfall(F(1), F(1, 10), F(1, 10)))
    assert kind == "warning"
    for erwartet in ("|p − q| = 0,90 gegen i = 0,10", "|p − q| > i", "verbindet zuerst BD (kleinster Abstand 0,30) und liegt falsch", "kleinster Q-Wert −4,80 bei AB oder CD", "findet AB|CD"):
        assert erwartet in text, erwartet


def test_kleinfall_upgma_richtig():
    kind, text = ev.verdict_kleinfall(kleinfall(F(1), F(1, 10), F(1)))
    assert kind == "success" and "|p − q| < i" in text and "verbindet zuerst AB oder CD (kleinster Abstand 1,10) und liegt richtig" in text and "keinen Unterschied" in text


def test_kleinfall_gleichstand():
    kind, text = ev.verdict_kleinfall(kleinfall(F(1), F(1, 2), F(1, 2)))
    assert kind == "info" and "|p − q| = 0,50 gegen i = 0,50: |p − q| = i, Gleichstand zwischen AB oder BD oder CD" in text and "je nach Los" in text


# ---------------------------------------------------------------------------------------------------------------------- Raster, Streuung, Fehlerrand
def _raster(urteile_uhr, urteile_exp):
    """Zellen mit vorgegebenem Urteil: z bestimmt das Urteil."""
    zeilen = []
    zmap = {"UPGMA vorn": -5.0, "innerhalb der Streuung": 1.0, "NJ vorn": 5.0}
    for modell, urteile in ((M_UHR, urteile_uhr), (M_EXP, urteile_exp)):
        for i, u in enumerate(urteile):
            n = (6, 12, 24)[i % 3]
            zeilen.append((Zelle(n=n, modell=modell, daten=DATEN_GAUSS, tau=0.1 + 0.2 * (i // 3), runs=600), _stat(z=zmap[u], diff=0.02 * zmap[u], nur_u=10, nur_n=10)))
    return zeilen


def test_raster_zaehlt_urteile_ueber_die_zellen():
    zeilen = _raster(["UPGMA vorn"] * 4 + ["innerhalb der Streuung"] * 2, ["NJ vorn"] * 6)
    kind, text = ev.verdict_raster(zeilen)
    assert kind == "info"
    assert "von 6 Zellen liegt UPGMA in 4 belegt vorn, in 2 innerhalb der Streuung, in 0 liegt NJ vorn" in text
    assert "von 6 Zellen liegt NJ in 6 belegt vorn, UPGMA in 0, 0 innerhalb der Streuung" in text


def test_raster_ohne_tabelle_ist_eine_warnung():
    assert ev.verdict_raster([])[0] == "warning"


def test_n24_hinweis_nennt_z_werte_und_vorbehalt():
    zeilen = [(Zelle(n=24, modell=M_UHR, daten=DATEN_GAUSS, runs=400), _stat(R=400, z=-2.4, diff=-0.05)), (Zelle(n=24, modell=M_UHR, daten=DATEN_JC, runs=400), _stat(R=400, z=-1.8, diff=-0.04))]
    text = ev.n24_hinweis(zeilen)
    assert "Bei n = 24 (je 400 Läufe)" in text and "1 sind „UPGMA vorn“ (2,4 SE" in text and "1 liegen innerhalb der Streuung (1,8 SE)" in text and "Zufall sein" in text
    assert ev.n24_hinweis([]) == ""


def _punkte(urteile, accs_u, acc_n=1.0):
    zmap = {"UPGMA vorn": -5.0, "innerhalb der Streuung": 1.0, "NJ vorn": 5.0, "gleich": 0.0}
    return [(s, _stat(acc_u=a, acc_n=acc_n, z=zmap[u], diff=0.02 * zmap[u], se_diff=0.02, nur_u=0 if u == "gleich" else 5, nur_n=0 if u == "gleich" else 5))
            for s, a, u in zip((0.0, 0.2, 0.4), accs_u, urteile)]


def test_streuung_nj_vorn_ab_und_bis_ende():
    kind, text = ev.verdict_streuung(C.K_RATE_EXAKT, _punkte(["gleich", "NJ vorn", "NJ vorn"], [1.0, 0.8, 0.6]))
    assert kind == "info" and "σ = 0,00: 1,000, σ = 0,20: 0,800, σ = 0,40: 0,600" in text and "NJ 1,000 in allen Zellen" in text and "NJ liegt belegt vorn ab σ = 0,20" in text and "exakte Abstände, je 600 Läufe" in text


def test_streuung_nicht_zusammenhaengend_und_upgma_vorn():
    text = ev.verdict_streuung(C.K_RATE_JC, _punkte(["UPGMA vorn", "NJ vorn", "innerhalb der Streuung"], [0.6, 0.5, 0.4], acc_n=0.5))[1]
    assert "NJ liegt belegt vorn bei σ = 0,20" in text and "UPGMA liegt belegt vorn bei σ = 0,00" in text and "NJ 0,500 in allen Zellen" in text and "Sequenzen mit 1000 Positionen" in text


def test_streuung_lognormal_nennt_den_sonderfall_sigma_null():
    text = ev.verdict_streuung(C.K_LN, _punkte(["NJ vorn"] * 3, [0.1, 0.05, 0.0]))[1]
    assert "σ = 0: alle Äste gleich lang" in text and "lognormal" in text


def test_streuung_ohne_tabelle_ist_eine_warnung():
    assert ev.verdict_streuung(C.K_LN, [])[0] == "warning"


def test_fehlerrand_unter_auf_ueber_der_grenze():
    f = Fehlerrand(e=0.45, runs=300, falsch=0)
    text = ev.verdict_fehlerrand(0.45, f)[1]
    assert "Fehler ±0,45 × kürzester Ast (unter der Grenze 0,5 der Literatur)" in text and "NJ liegt in 0 von 300 Läufen falsch (Anteil 0,000, SE 0,000)" in text
    assert "(genau auf der Grenze" in ev.verdict_fehlerrand(0.5, Fehlerrand(0.5, 300, 3))[1]
    t3 = ev.verdict_fehlerrand(1.0, Fehlerrand(1.0, 300, 30))[1]
    assert "(über der Grenze" in t3 and "30 von 300" in t3 and "Anteil 0,100" in t3 and "SE 0,017" in t3


def test_vier_arten_zeilen_h5():
    assert ev.vier_arten_zeilen() == [(F(2, 5), "richtig"), (F(49, 100), "richtig"), (F(1, 2), "Gleichstand"), (F(51, 100), "falsch"), (F(3, 5), "falsch")]
    assert ev.bruch_text(F(2, 5)) == "2/5" and ev.bruch_text(F(3, 1)) == "3"


# ---------------------------------------------------------------------------------------------------------------------- Formate
def test_zahlenformate():
    assert ev.dz(1.2345, 2) == "1,23" and ev.dz(-0.5, 1) == "−0,5"
    assert ev.vz(0.1234) == "+0,123" and ev.vz(-0.1234) == "−0,123" and ev.vz(-0.0001) == "+0,000"
    assert ev.ganz(1234567) == "1.234.567" and ev.ganz(12) == "12"
    assert ev.prozent(0.0471) == "4,7 %" and ev.prozent(1.0, 0) == "100 %"


def test_geschaetzte_sekunden_waechst_mit_laeufen_und_n_und_ist_positiv():
    a = ev.geschaetzte_sekunden(Zelle(n=12, daten=DATEN_GAUSS, runs=600))
    assert a > ev.geschaetzte_sekunden(Zelle(n=12, daten=DATEN_GAUSS, runs=300)) > 0
    assert a > ev.geschaetzte_sekunden(Zelle(n=6, daten=DATEN_GAUSS, runs=600))
    assert a > ev.geschaetzte_sekunden(Zelle(n=12, daten=DATEN_EXAKT, runs=600))
