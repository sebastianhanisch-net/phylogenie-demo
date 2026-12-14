"""Eingefrorene Tabelle `phy_eingefroren.json` und Erzeuger `tools/phy_make_tables.py`: Aufbau, Zellen, Summen, Neuberechnung kleiner Zellen (Band wegen Plattform), Kennzahlen."""

import importlib.util
import json
from pathlib import Path

import pytest

import phy_constants as C
import phy_evaluation as ev
import phy_tabellen as T
from phy_baum import M_EXP, M_LN, M_RATE, M_UHR
from phy_daten import DATEN_EXAKT, DATEN_GAUSS, DATEN_JC
from phy_messung import messe_zelle

ROOT = Path(__file__).resolve().parent.parent
BAND = 3          # erlaubte Abweichung je ganzer Zahl bei der Neuberechnung (Linux/Windows können in der letzten Stelle der Gleitkommazahlen abweichen)


@pytest.fixture(scope="module")
def werkzeug():
    spec = importlib.util.spec_from_file_location("phy_make_tables", ROOT / "tools" / "phy_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_datei_hat_alle_bloecke_mit_der_richtigen_zellzahl():
    roh = json.loads(T.DATEI.read_text(encoding="utf-8"))
    assert set(roh) == set(T.BLOECKE)
    assert [len(roh[b]) for b in T.BLOECKE] == [30, 6, 6, 6]


@pytest.mark.parametrize("block", T.BLOECKE)
def test_zellen_der_datei_gehoeren_zu_den_zellen_des_erzeugers_und_summen_stimmen(block):
    geladen = T.lade()[block]
    soll = T.zellen(block)
    assert len(geladen) == len(soll)
    for res, z in zip(geladen, soll):
        assert res.zelle == z
        assert res.beide + res.nur_u + res.nur_n + res.keiner == z.runs == res.R
        assert sum(res.hist_u) == sum(res.hist_n) == z.runs and len(res.hist_u) == z.n - 2
        assert res.hist_u[0] == res.richtig_u and res.hist_n[0] == res.richtig_n
        assert res.m_u == sum(k * h for k, h in enumerate(res.hist_u)) and res.m_n == sum(k * h for k, h in enumerate(res.hist_n))
        assert res.m2_u == sum(k * k * h for k, h in enumerate(res.hist_u)) and res.m2_n == sum(k * k * h for k, h in enumerate(res.hist_n))
        assert 0 <= res.gesaettigt <= z.runs and (res.gesaettigt == 0 or z.daten == DATEN_JC)


def test_rasterzellen_sind_n_modell_daten_in_der_festen_reihenfolge_mit_laeufen_600_bzw_400():
    z = T.zellen("raster")
    assert [(c.n, c.modell) for c in z[::5]] == [(n, m) for n in (6, 12, 24) for m in (M_UHR, M_EXP)]
    assert [(c.daten, c.tau, c.L) for c in z[:5]] == [(DATEN_EXAKT, 0.0, 1000), (DATEN_GAUSS, 0.1, 1000), (DATEN_GAUSS, 0.3, 1000), (DATEN_JC, 0.0, 1000), (DATEN_JC, 0.0, 200)]
    assert {c.runs for c in z if c.n < 24} == {600} and {c.runs for c in z if c.n == 24} == {400}


def test_alle_zufalls_seeds_der_zellen_sind_verschieden_und_getrennt_von_der_app():
    seeds = [c.seed for b in T.BLOECKE for c in T.zellen(b)] + [c.tie_seed for b in T.BLOECKE for c in T.zellen(b)]
    assert len(seeds) == len(set(seeds))
    assert T.REIHE != C.DEFAULT_SEED and all(s > 10 ** 6 for s in seeds)       # die App benutzt Seeds bis 999.999, die Tabelle gemischte 64-Bit-Seeds


def test_streuungsbloecke_haben_die_verabredeten_zellen():
    assert [(c.modell, c.sigma, c.n, c.daten) for c in T.zellen("astlaengen")] == [(M_LN, s, 12, DATEN_EXAKT) for s in T.SIGMA_ASTLAENGEN]
    assert [(c.modell, c.sigma, c.daten) for c in T.zellen("rate_exakt")] == [(M_RATE, s, DATEN_EXAKT) for s in T.SIGMA_RATE]
    assert [(c.modell, c.sigma, c.daten, c.L) for c in T.zellen("rate_jc")] == [(M_RATE, s, DATEN_JC, 1000) for s in T.SIGMA_RATE]


def test_finde_genau_eine_zelle():
    assert T.finde("raster", n=12, modell=M_UHR, daten=DATEN_JC, L=1000).zelle.n == 12
    with pytest.raises(KeyError):
        T.finde("raster", n=12, modell=M_UHR)                 # mehrere Treffer
    with pytest.raises(KeyError):
        T.finde("raster", n=99)


def test_check_rechnet_kleine_zellen_neu_und_findet_keine_abweichung_im_band(werkzeug):
    roh = json.loads(T.DATEI.read_text(encoding="utf-8"))
    auswahl = werkzeug.kleine_zellen()
    assert len(auswahl) >= 14
    for block, i in auswahl:
        z = T.zellen(block)[i]
        assert werkzeug.vergleiche(roh[block][i], T.zu_dict(messe_zelle(z)), BAND) == [], (block, i)


def test_vergleiche_findet_abweichungen(werkzeug):
    a = {k: 1 for k in werkzeug.ZAHLEN}
    a.update({k: [1, 2] for k in werkzeug.LISTEN})
    assert werkzeug.vergleiche(a, dict(a), 0) == []
    b = dict(a)
    b["beide"] = 5
    b["hist_u"] = [1, 9]
    assert len(werkzeug.vergleiche(a, b, 0)) == 2
    assert werkzeug.vergleiche(a, b, 10) == []


def test_zu_dict_und_aus_dict_sind_umkehrbar():
    z = T.zellen("raster")[0]
    res = messe_zelle(z)
    wieder = T.aus_dict(json.loads(json.dumps(T.zu_dict(res))))
    assert T.zu_dict(wieder) == T.zu_dict(res)


# ---------------------------------------------------------------------------------------------------------------------- Befunde der Tabelle (vor den Läufen als Kriterium festgelegt: |z| ≥ 2)
def test_exakte_uhr_zellen_sind_gleich_und_exakte_ohne_uhr_zellen_nj_vorn():
    for z, st in ev.raster_stats():
        if z.daten == DATEN_EXAKT and z.modell == M_UHR:
            assert st.urteil == "gleich" and st.acc_u == st.acc_n == 1.0
        if z.daten == DATEN_EXAKT and z.modell == M_EXP:
            assert st.urteil == "NJ vorn" and st.acc_n == 1.0 and st.acc_u < (0.3 if z.n == 6 else 0.1)


def test_ohne_uhr_ist_nj_in_allen_verrauschten_zellen_belegt_vorn_und_mit_uhr_nie():
    for z, st in ev.raster_stats():
        if z.daten == DATEN_EXAKT:
            continue
        if z.modell == M_EXP:
            assert st.urteil == "NJ vorn", z.beschreibung()
        else:
            assert st.urteil in ("UPGMA vorn", "innerhalb der Streuung"), z.beschreibung()


def test_kernbotschaft_stimmt_mit_der_tabelle():
    text = ev.kernbotschaft()
    uhr = [(z, st) for z, st in ev.raster_stats() if z.modell == M_UHR and z.daten != DATEN_EXAKT]
    vorn = sum(st.urteil == "UPGMA vorn" for _, st in uhr)
    assert f"in {vorn} von {len(uhr)} verrauschten Uhr-Zellen liegt UPGMA belegt vorn" in text
    jc = T.finde("raster", n=12, modell=M_UHR, daten=DATEN_JC, L=1000)
    assert f"{ev.dz(jc.richtig_u / jc.R, 2)} gegen {ev.dz(jc.richtig_n / jc.R, 2)} richtig" in text
    assert "nur für diese beiden Verfahren" in text and "höchstens 24 Arten" in text and "Ratenunterschiede zwischen den Positionen" in text
    assert "verrauscht" in text and "Uhr" in text


def test_grenzen_tabelle_hat_sieben_zeilen_ohne_leere_felder():
    zeilen = ev.grenzen_tabelle().strip().splitlines()
    assert len(zeilen) == 2 + 6 and all(z.count("|") == 4 for z in zeilen) and "| Annahme |" in zeilen[0]
    assert "galton-watson-demo" in ev.grenzen_tabelle() and "http" not in ev.grenzen_tabelle()          # nur genannt, nicht verlinkt


def test_kurven_des_streuungsblocks_beginnen_bei_sigma_null():
    for kurve in C.KURVEN5:
        punkte = ev.streuung_stats(kurve)
        assert [s for s, _ in punkte][0] == 0.0 and len(punkte) == 6
    rate = dict(ev.streuung_stats(C.K_RATE_EXAKT))
    assert rate[0.0].urteil == "gleich" and rate[0.6].acc_u < rate[0.1].acc_u < rate[0.0].acc_u
    assert all(st.acc_n == 1.0 for st in rate.values())
