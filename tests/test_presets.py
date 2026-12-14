"""Presets: Vollständigkeit, gültige Werte, erstes Preset = Standardeinstellungen, jeder Regler steht in SETTING_SPECS, Urteil je Preset."""

import pytest

import phy_constants as C
import phy_evaluation as ev
import phy_presets as P
from phy_baum import M_UHR
from phy_daten import DATEN_GAUSS

# Gauß-Presets liegen dicht an der Schwelle „belegt“: ihr Urteil kippt mit dem Zufalls-Seed. Zugelassen sind genau diese zwei Zeilen, nie „NJ vorn“ (siehe README, Befunde).
GAUSS_PRESETS = ("Mit Uhr, Gauß-Rauschen 0,1",)
URTEIL = {
    "Mit Uhr, 12 Arten, 1000 Positionen": "UPGMA vorn",
    "Mit Uhr, 6 Arten, 200 Positionen": "UPGMA vorn",
    "Mit Uhr, exakte Abstände": "gleich",
    "Ohne Uhr, exakte Abstände": "NJ vorn",
    "Ratenstreuung 0,6, exakte Abstände": "NJ vorn",
}


def _settings(name):
    p = C.PRESETS[name]
    return ev.Settings(modell=p["modell"], sigma=p["sigma"], daten=p["daten"], tau=p["tau"], L=p["L"], n=p["n"], runs=p["runs"], seed=p["seed"], tie_seed=p["tie"], eps=p["eps"],
                       p3=p["p3"], q3=p["q3"], i3=p["i3"], kurve5=p["kurve5"], e6=p["e6"])


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.options is not None:
                assert preset[key] in spec.options, (name, key)
            else:
                assert spec.lo <= preset[key] <= spec.hi, (name, key)


def test_first_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    assert _settings(first) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert len(P.PRESET_KEYS) == len(set(P.PRESET_KEYS.values())) == 15


def test_every_default_is_inside_its_bounds():
    for key, spec in P.SETTING_SPECS.items():
        if spec.options is not None:
            assert spec.default in spec.options, key
        elif spec.lo is not None:
            assert spec.lo <= spec.default <= spec.hi, key


def test_begrenzen():
    spec = P.SETTING_SPECS["n_slider"]
    assert P.begrenzen(spec, 99) == C.N_MAX and P.begrenzen(spec, -5) == C.N_MIN
    assert P.begrenzen(P.SETTING_SPECS["modell_select"], "gibt es nicht") is None
    assert P.begrenzen(P.SETTING_SPECS["sigma_slider"], float("nan")) is None
    assert P.begrenzen(P.SETTING_SPECS["laenge_select"], 1000) == 1000 and P.begrenzen(P.SETTING_SPECS["laenge_select"], 7) is None


def test_url_parameter_sind_eindeutig():
    namen = [spec.url_param for spec in P.SETTING_SPECS.values()]
    assert len(namen) == len(set(namen))


@pytest.mark.parametrize("name", list(URTEIL))
def test_urteil_je_preset(name):
    a = ev.analyse_lauf(ev.zelle_aus(_settings(name)))
    assert a.stat.urteil == URTEIL[name]


@pytest.mark.parametrize("name", GAUSS_PRESETS)
def test_gauss_preset_urteil_ist_eine_der_zwei_zugelassenen_zeilen_ueber_mehrere_seeds(name):
    """Das Urteil des Gauß-Presets kippt mit dem Zufalls-Seed zwischen „UPGMA vorn“ und „innerhalb der Streuung“; „NJ vorn“ kommt nie vor (6 Seeds, je 600 Läufe)."""
    basis = _settings(name)
    assert basis.daten == DATEN_GAUSS and basis.modell == M_UHR
    urteile = set()
    for seed in range(basis.seed, basis.seed + 6):
        s = ev.Settings(**{**basis.__dict__, "seed": seed})
        st = ev.analyse_lauf(ev.zelle_aus(s)).stat
        urteile.add(st.urteil)
    assert urteile <= {"UPGMA vorn", "innerhalb der Streuung"}


def test_preset_hilfe_nennt_das_kippen_bei_gauss():
    assert "innerhalb der Streuung" in C.PRESET_HELP["Mit Uhr, Gauß-Rauschen 0,1"]
