"""Jede Zahl im README (und die festen Zahlen der App-Texte) wird hier mit denselben Auswertungsfunktionen nachgerechnet wie in der App (DEMO-PLAYBOOK §4).

Tabellenzahlen kommen aus der eingefrorenen Datei (die ihrerseits in tests/test_tabellen.py neu gerechnet wird), Live-Zahlen aus der Voreinstellung der App (Zufalls-Seed 395)."""

import itertools
import re
from fractions import Fraction as F
from pathlib import Path

import pytest

import phy_constants as C
import phy_evaluation as ev
import phy_tabellen as T
from phy_baum import M_EXP, M_UHR
from phy_daten import DATEN_EXAKT, DATEN_JC
from phy_kleinfall import abstaende_vier, kleinfall
from phy_masse import anzahl_topologien, erwarteter_rf_normiert, vierpunkt_erfuellt
from phy_nj import nj
from phy_upgma import FesteWahl

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
CODE = {"gleich": "=", "UPGMA vorn": "U", "NJ vorn": "N", "innerhalb der Streuung": "~"}


def _zelle(n, modell, daten, tau=None, L=None):
    return next(st for z, st in ev.raster_stats() if z.n == n and z.modell == modell and z.daten == daten and (tau is None or z.tau == tau) and (L is None or z.L == L))


# ---------------------------------------------------------------------------------------------------------------------- Raster
@pytest.mark.parametrize("n", [6, 12, 24])
@pytest.mark.parametrize("modell,name", [(M_UHR, "Uhr"), (M_EXP, "ohne Uhr")])
def test_rasterzeile_im_readme(n, modell, name):
    zellen = [st for z, st in ev.raster_stats() if z.n == n and z.modell == modell]
    assert len(zellen) == 5
    zeile = f"| {n} | {name} | " + " | ".join(f"{ev.dz(st.acc_u, 3)} / {ev.dz(st.acc_n, 3)} {CODE[st.urteil]}" for st in zellen) + " |"
    assert zeile in README


def test_zaehlung_ueber_das_raster_im_readme():
    z = ev.raster_stats()
    uhr = [st for zl, st in z if zl.modell == M_UHR and zl.daten != DATEN_EXAKT]
    exp = [st for zl, st in z if zl.modell == M_EXP and zl.daten != DATEN_EXAKT]
    assert (len(uhr), sum(s.urteil == "UPGMA vorn" for s in uhr), sum(s.urteil == "innerhalb der Streuung" for s in uhr), sum(s.urteil == "NJ vorn" for s in uhr)) == (12, 8, 4, 0)
    assert (len(exp), sum(s.urteil == "NJ vorn" for s in exp)) == (12, 12)
    assert "Mit Uhr und Rauschen (12 Zellen) liegt UPGMA in 8 belegt vorn und in 4 innerhalb der Streuung, NJ in keiner." in README
    assert "Ohne Uhr und mit Rauschen (12 Zellen) liegt NJ in allen 12 belegt vorn." in README
    ex = [(zl, st) for zl, st in z if zl.daten == DATEN_EXAKT]
    assert all(st.urteil == "gleich" and st.acc_u == 1.0 for zl, st in ex if zl.modell == M_UHR) and sum(zl.modell == M_UHR for zl, _ in ex) == 3
    assert all(st.urteil == "NJ vorn" for zl, st in ex if zl.modell == M_EXP) and sum(zl.modell == M_EXP for zl, _ in ex) == 3
    assert "beide in 3 von 3 Zellen in jedem Lauf gleich oft richtig (1,000), ohne Uhr liegt NJ in 3 von 3 Zellen vorn (12 Arten: 1,000 gegen 0,007)" in README
    assert f"{ev.dz(_zelle(12, M_EXP, DATEN_EXAKT).acc_u, 3)}" == "0,007"


def test_n24_im_readme():
    text = ev.n24_hinweis(ev.raster_stats())
    assert "2 sind „UPGMA vorn“ (2,4, 2,6 SE" in text and "2 liegen innerhalb der Streuung (1,8, 0,8 SE)" in text
    assert "Von den 4 verrauschten Uhr-Zellen sind 2 „UPGMA vorn“ (2,4 und 2,6 SE, also knapp über der Schwelle) und 2 innerhalb der Streuung (1,8 und 0,8 SE)" in README
    assert "Mit nur 400 Läufen je Zelle" in README and T.LAEUFE_N24 == 400 and T.LAEUFE == 600


def test_kernbotschaft_im_readme():
    text = ev.kernbotschaft()
    jc = _zelle(12, M_UHR, DATEN_JC, L=1000)
    assert f"bei 12 Arten und 1000 Positionen {ev.dz(jc.acc_u, 2)} gegen {ev.dz(jc.acc_n, 2)} richtig" in text and "bei 12 Arten und 1000 Positionen 0,65 gegen 0,56 richtig" in README
    assert "in 8 von 12 verrauschten Uhr-Zellen liegt UPGMA belegt vorn, in 4 liegt der Unterschied innerhalb der Streuung, in 0 liegt NJ belegt vorn" in text and "in 8 von 12 verrauschten Uhr-Zellen liegt UPGMA belegt vorn, in 4 liegt der Unterschied innerhalb der Streuung, in 0 liegt NJ belegt vorn" in README
    ex = _zelle(12, M_EXP, DATEN_EXAKT)
    assert f"{ev.dz(ex.acc_n, 2)} gegen {ev.dz(ex.acc_u, 2)}" == "1,00 gegen 0,01" and "(12 Arten, exakte Abstände: 1,00 gegen 0,01)" in README
    vf = ev.verfehlte_baeume(T.finde("raster", n=12, modell=M_UHR, daten=DATEN_JC, L=1000))
    assert (vf["u"]["anzahl"], vf["n"]["anzahl"]) == (208, 262)
    assert (ev.prozent(vf["u"]["eins"], 0), ev.prozent(vf["n"]["eins"], 0), ev.prozent(vf["u"]["falsch"]), ev.prozent(vf["n"]["falsch"])) == ("80 %", "69 %", "13,5 %", "15,6 %")
    assert (f"ist bei {ev.prozent(vf['u']['eins'], 0)} (UPGMA) bzw. {ev.prozent(vf['n']['eins'], 0)} (NJ) der verfehlten Bäume nur ein Split falsch "
            f"(im Mittel {ev.prozent(vf['u']['falsch'])} bzw. {ev.prozent(vf['n']['falsch'])} der Splits der verfehlten Bäume; über alle Läufe {ev.prozent(jc.falsch_u)} bzw. {ev.prozent(jc.falsch_n)}), "
            f"bei einem Zufallsbaum {ev.prozent(jc.falsch_zufall)}") in text
    assert ("ist bei 80 % (UPGMA) bzw. 69 % (NJ) der verfehlten Bäume nur ein Split falsch (im Mittel 13,5 % bzw. 15,6 % der Splits der verfehlten Bäume; über alle Läufe 4,7 % bzw. 6,8 %), "
            "bei einem Zufallsbaum 97,7 %") in README
    assert (ev.prozent(jc.falsch_u), ev.prozent(jc.falsch_n), ev.prozent(jc.falsch_zufall)) == ("4,7 %", "6,8 %", "97,7 %")
    assert "Bei Kingman-Bäumen, in denen alle Äste gleich schnell wachsen (Uhr), mit dem festen mittleren Blattabstand 0,6 und verrauschten Abständen" in README and "Bei Kingman-Bäumen" in text


def test_falsche_splits_im_readme():
    jc = T.finde("raster", n=12, modell=M_UHR, daten=DATEN_JC, L=1000)
    assert ev.prozent(ev.anteil_hoechstens(jc.hist_u, 1), 0) == "93 %" and ev.prozent(ev.anteil_hoechstens(jc.hist_n, 1), 0) == "87 %"
    assert "in 93 % (UPGMA) bzw. 87 % (NJ) der Läufe fehlt höchstens ein Split" in README
    kurz = _zelle(12, M_UHR, DATEN_JC, L=200)
    assert (ev.prozent(kurz.falsch_u), ev.prozent(kurz.falsch_n)) == ("9,9 %", "17,7 %") and "Bei 200 Positionen 9,9 % / 17,7 %" in README
    ex = _zelle(12, M_EXP, DATEN_EXAKT)
    assert (ev.prozent(ex.falsch_u), ev.prozent(ex.falsch_n)) == ("49,2 %", "0,0 %")
    assert "UPGMA 49,2 % der Splits falsch (NJ 0,0 %)" in README
    assert "von 600 Läufen sind 208 (UPGMA) bzw. 262 (NJ) verfehlt; bei diesen sind im Mittel 13,5 % bzw. 15,6 % der 9 Splits falsch (1,2 bzw. 1,4 Splits), bei 80 % bzw. 69 % von ihnen nur ein Split" in README
    vf = ev.verfehlte_baeume(T.finde("raster", n=12, modell=M_UHR, daten=DATEN_JC, L=1000))
    assert (ev.dz(vf["u"]["falsch"] * 9, 1), ev.dz(vf["n"]["falsch"] * 9, 1)) == ("1,2", "1,4")
    vk = ev.verfehlte_baeume(T.finde("raster", n=12, modell=M_UHR, daten=DATEN_JC, L=200))
    assert (ev.prozent(vk["u"]["falsch"]), ev.prozent(vk["n"]["falsch"])) == ("17,0 %", "22,8 %") and "17,0 % / 22,8 % bei den verfehlten Bäumen" in README
    assert [ev.prozent(float(erwarteter_rf_normiert(n))) for n in (6, 12, 24)] == ["87,3 %", "97,7 %", "99,3 %"]
    assert "n = 6: 87,3 %, n = 12: 97,7 %, n = 24: 99,3 %" in README


def test_streuungskurven_im_readme():
    rate = dict(ev.streuung_stats(C.K_RATE_EXAKT))
    assert "1,000 / 0,790 / 0,602 / 0,507 / 0,348 / 0,250" in README and " / ".join(ev.dz(rate[s].acc_u, 3) for s in (0.0, 0.1, 0.2, 0.3, 0.45, 0.6)) == "1,000 / 0,790 / 0,602 / 0,507 / 0,348 / 0,250"
    assert all(st.acc_n == 1.0 for st in rate.values()) and rate[0.1].urteil == "NJ vorn"
    jc = dict(ev.streuung_stats(C.K_RATE_JC))
    for s, code in ((0.0, "U"), (0.1, "U"), (0.2, "~"), (0.3, "N"), (0.6, "N")):
        assert CODE[jc[s].urteil] == code
        zeile = f"{ev.dz(jc[s].acc_u, 3)} / {ev.dz(jc[s].acc_n, 3)} ({code})"
        assert zeile in README, zeile
    assert f"(dort {ev.dz(_zelle(12, M_UHR, DATEN_JC, L=1000).acc_u, 3)} / {ev.dz(_zelle(12, M_UHR, DATEN_JC, L=1000).acc_n, 3)})" in README
    ln = dict(ev.streuung_stats(C.K_LN))
    assert [ev.dz(ln[s].acc_u, 3) for s in (0.0, 0.5, 1.0, 3.0)] == ["0,088", "0,032", "0,005", "0,000"] and all(st.acc_n == 1.0 for st in ln.values())
    assert "bei σ = 0 (alle Äste gleich lang) 0,088, bei 0,5: 0,032, bei 1: 0,005, bei 3: 0,000" in README


# ---------------------------------------------------------------------------------------------------------------------- Kleinfall, Vierpunkt, Topologien
def test_kleinfall_512_im_readme():
    zaehler = {"richtig": 0, "falsch": 0, "Gleichstand": 0}
    nj_richtig = 0
    for p, q, i in itertools.product([F(k, 4) for k in range(1, 9)], repeat=3):
        k = kleinfall(p, q, i)
        zaehler[k.upgma_status] += 1
        nj_richtig += k.nj_ausgaenge == {True}
        assert k.regel_falsch == (k.upgma_status == "falsch")
    assert zaehler == {"richtig": 344, "falsch": 112, "Gleichstand": 56} and nj_richtig == 512
    assert "112 falsch, 344 richtig, 56 Gleichstände" in README and "NJ liegt in allen 512 richtig" in README
    D = abstaende_vier(F(1), F(1, 10), F(1, 10))
    assert (D[0][1], D[0][2], D[1][3], D[0][3]) == (F(11, 10), F(21, 10), F(3, 10), F(6, 5))
    assert "AB = CD = 1,1, AC = 2,1, BD = 0,3, AD = BC = 1,2" in README


def test_vierpunkt_4096_im_readme():
    n_vp = n_dreieck = 0
    for werte in itertools.product(range(1, 5), repeat=6):
        D = [[F(0)] * 4 for _ in range(4)]
        for (a, b), v in zip(itertools.combinations(range(4), 2), werte):
            D[a][b] = D[b][a] = F(v)
        if vierpunkt_erfuellt(D, 0, 1, 2, 3):
            n_vp += 1
            n_dreieck += all(D[a][b] <= D[a][c] + D[c][b] for a, b, c in itertools.permutations(range(4), 3))
            assert (min(k[2] for k in nj(D, 4, FesteWahl(0), eps=0)[1]) >= 0) == all(D[a][b] <= D[a][c] + D[c][b] for a, b, c in itertools.permutations(range(4), 3))
    assert (n_vp, n_dreieck, n_vp - n_dreieck) == (988, 764, 224)
    assert "erfüllen 988 die Bedingung, davon 764 auch die Dreiecksungleichung; bei den übrigen 224 liefert NJ eine negative Astlänge" in README


def test_vierpunkt_live_im_readme():
    a = ev.analyse_lauf(ev.zelle_aus(ev.Settings()))
    v0 = ev.analyse_vierpunkt(a, 0.0)
    assert (v0.verletzt, v0.gesamt, ev.prozent(v0.verletzt / v0.gesamt)) == (290131, 297000, "97,7 %")
    v5 = ev.analyse_vierpunkt(a, 0.5)
    assert (v5.verletzt, ev.prozent(v5.verletzt / v5.gesamt)) == (29536, "9,9 %")
    ex = ev.analyse_vierpunkt(ev.analyse_lauf(ev.zelle_aus(ev.Settings(daten=DATEN_EXAKT))), 0.0)
    assert ex.verletzt == 0 and ex.alle_erfuellt == 600
    assert "exakte Abstände 0 verletzte Vierlinge; mit Sequenzen sind es 290.131 von 297.000 (97,7 %) ohne Toleranz, 29.536 (9,9 %) bei ε = 0,5 mal mittlere Astlänge" in README
    assert "12 Arten, Uhr, 1000 Positionen, 600 Läufe, Zufalls-Seed 395" in README and (C.DEFAULT_N, C.DEFAULT_L, C.DEFAULT_RUNS, C.DEFAULT_SEED, C.DEFAULT_MODELL) == (12, 1000, 600, 395, M_UHR)


def test_topologien_im_readme():
    assert [anzahl_topologien(n) for n in (4, 5, 6, 7, 12)] == [3, 15, 105, 945, 654729075]
    assert "3 (n = 4), 15, 105, 945 (n = 7), 654.729.075 (n = 12)" in README


# ---------------------------------------------------------------------------------------------------------------------- Fehlerrand
def test_fehlerrand_im_readme():
    assert ev.vier_arten_zeilen() == [(F(2, 5), "richtig"), (F(49, 100), "richtig"), (F(1, 2), "Gleichstand"), (F(51, 100), "falsch"), (F(3, 5), "falsch")]
    assert "NJ richtig bei e = 2/5 und 49/100, Gleichstand bei 1/2, falsch bei 51/100 und 3/5" in README
    falsch = {e: ev.analyse_fehlerrand(e, C.DEFAULT_SEED, C.DEFAULT_TIE).falsch for e in ev.FEHLER_GITTER}
    assert all(falsch[e] == 0 for e in (0.1, 0.25, 0.4, 0.45, 0.55)), "Atteson: unter 0,5 keine falschen Bäume"
    assert (falsch[0.7], falsch[0.85], falsch[1.0], falsch[1.5]) == (2, 15, 20, 47)
    assert "in 0 von 300 falsch bei allen fünf Stufen von e = 0,1 bis 0,55, in 2 bei 0,7, in 15 bei 0,85, in 20 bei 1,0, in 47 bei 1,5" in README
    assert ev.LAEUFE_ZUFALLSBAUM == 300 and ev.N_ZUFALLSBAUM == 8
    assert (f"{ev.prozent(falsch[1.0] / 300)}", f"{ev.prozent(falsch[1.5] / 300)}") == ("6,7 %", "15,7 %")
    assert "mit zufälligem Vorzeichen bleiben auch darüber die meisten Bäume richtig (falsch 20 von 300 = 6,7 % bei e = 1,0, 47 von 300 = 15,7 % bei e = 1,5)" in README


def test_vier_arten_fall_des_fehlerrands_ist_der_baum_mit_aesten_3_2_3_2_und_innerer_kante_1():
    from phy_fehlerrand import (
        vier_arten_rand,  # noqa: F401  (die Abstände stehen in der Funktion fest)
    )

    D = abstaende_vier(F(3), F(2), F(1))
    assert {(0, 1): D[0][1], (2, 3): D[2][3], (0, 2): D[0][2], (1, 3): D[1][3], (0, 3): D[0][3], (1, 2): D[1][2]} == {(0, 1): 5, (2, 3): 5, (0, 2): 7, (1, 3): 5, (0, 3): 6, (1, 2): 6}
    assert "innere Kante 1, Fehler gezielt" in README and "Äste 3, 2, 3, 2" in APP


# ---------------------------------------------------------------------------------------------------------------------- feste Zahlen der App-Texte
def test_feste_zahlen_der_app_texte():
    assert "n = 6, 12, 24 mit und ohne Uhr" in APP and T.RASTER_N == (6, 12, 24)
    assert "T.LAEUFE" in APP and "T.LAEUFE_N24" in APP and "EV.LAEUFE_ZUFALLSBAUM" in APP
    assert "Live bis 12 Arten" in APP and C.N_MAX == 12 and C.N_MIN == 4
    from phy_baum import MITTLERER_ABSTAND
    from phy_daten import SAETTIGUNG

    assert MITTLERER_ABSTAND == 0.6 and SAETTIGUNG == 0.74 and "auf 0,6 skaliert" in APP and "0{,}74" in APP
    from phy_statistik import BELEGT_AB_SE

    assert C.ATTESON_GRENZE == 0.5 and "Hälfte der kürzesten Astlänge" in APP
    assert BELEGT_AB_SE == 2.0 and "mindestens 2 Standardfehler" in APP


def test_app_und_readme_nennen_die_gelesene_quelle_der_literaturaussagen_und_keine_neuheit():
    for text in (APP, README):
        assert "Atteson" in text and "Mihaescu" in text and "Pachter und Sturmfels" in text
        assert "Lesestufe" not in text and "Zusammenfassung gelesen" not in text
        for verboten in (r"\bträgt\b", r"\btragen\b", r"\bSchwanz\b", r"Gestalt", r"läuft lokal", r"neu in der Literatur", r"erstmals"):
            assert not re.search(verboten, text), verboten
    assert "Zufalls-Seed" in APP and "Saatwert" not in APP + README


def test_keine_vergangenen_oder_kuenftigen_linienversprechen():
    for text in (APP, README):
        assert "geplant" not in text and "folgt" not in text.replace("folgt aus", "")
