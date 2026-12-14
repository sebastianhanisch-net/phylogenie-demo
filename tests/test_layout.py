"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben, abhängige Regler ausgegraut statt versteckt.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Der Test unten stellt
sicher, dass wirklich JEDER Regler der Seitenleiste dort steht: sonst bliebe das Preset trotz Änderung markiert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import phy_constants as C
import phy_presets as P
from phy_baum import M_LN, M_UHR
from phy_daten import DATEN_EXAKT, DATEN_GAUSS, DATEN_JC

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)  # die ersten Buttons der Seitenleiste
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    from phy_layout import kopf_css
    assert ".st-key-kopf" in kopf_css(False) and ".st-key-kopf" in kopf_css(True)       # das Stylesheet setzt an der Klasse des Containers mit key="kopf" an
    at = _app()
    assert at.title and at.title[0].value.startswith("🧬 Phylogenie")
    assert at.title[0].value != "Baum"


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_setzt_jeden_regler(name):
    """Auch Regler, zu denen das Preset nichts sagt, bekommen den Preset-Wert (Standard): nach einem Preset steht in der Seitenleiste genau dessen Zustand."""
    at = _app()
    # erst alles verstellen (die Auswahlen zuerst, damit σ und τ freigeschaltet sind), dann das Preset anklicken
    _regler(at, "modell_select").set_value(M_LN)
    _regler(at, "daten_select").set_value(DATEN_GAUSS).run()
    for state_key, spec in P.SETTING_SPECS.items():
        if spec.options is None and state_key not in ("seed_input", "tie_input"):
            _regler(at, state_key).set_value(spec.hi if _regler(at, state_key).value != spec.hi else spec.lo)
    at.run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    for key, state_key in P.PRESET_KEYS.items():
        erwartet = C.PRESETS[name][key]
        wert = _regler(at, state_key).value
        assert wert == pytest.approx(erwartet), (name, state_key)


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS: ihre Änderung hebt das aktive Preset nicht auf"
    assert set(P.SETTING_SPECS) <= schluessel, "jeder Eintrag in SETTING_SPECS gehört zu einem Regler"


def _anderer_wert(spec, aktuell):
    """Ein Wert, den kein Preset hat (die untere Grenze bzw. die erste andere Option)."""
    if spec.options is not None:
        return next(o for o in spec.options if o != aktuell)
    return spec.lo if aktuell != spec.lo else spec.hi


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    if regler.disabled:                           # abhängige Regler sind ausgegraut: erst die Auswahl stellen, die sie freischaltet
        _regler(at, {"sigma_slider": "modell_select", "tau_slider": "daten_select", "laenge_select": "daten_select"}[state_key]).set_value(
            {"sigma_slider": M_LN, "tau_slider": DATEN_GAUSS, "laenge_select": DATEN_JC}[state_key]).run()
        regler = _regler(at, state_key)
        assert not regler.disabled
    regler.set_value(_anderer_wert(spec, regler.value)).run()
    assert not at.exception, [str(e) for e in at.exception]
    name = next(iter(C.PRESETS))
    # Die Markierung des ersten Presets ist weg; höchstens ein anderes Preset kann jetzt genau passen (eine einzige Änderung von „Sequenzen“ zu „Gauß“ ergibt genau das Gauß-Preset).
    assert _typen(at)[name] != "primary"
    assert len([n for n, typ in _typen(at).items() if typ == "primary"]) <= 1
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_abhaengige_regler_sind_ausgegraut_statt_versteckt():
    at = _app()                                    # Standard: Mit Uhr, Sequenzen
    assert _regler(at, "sigma_slider").disabled and _regler(at, "tau_slider").disabled and not _regler(at, "laenge_select").disabled
    _regler(at, "daten_select").set_value(DATEN_GAUSS).run()
    assert not _regler(at, "tau_slider").disabled and _regler(at, "laenge_select").disabled
    _regler(at, "daten_select").set_value(DATEN_EXAKT).run()
    assert _regler(at, "tau_slider").disabled and _regler(at, "laenge_select").disabled
    _regler(at, "modell_select").set_value(M_LN).run()
    assert not _regler(at, "sigma_slider").disabled
    _regler(at, "modell_select").set_value(M_UHR).run()
    assert _regler(at, "sigma_slider").disabled
    assert not at.exception, [str(e) for e in at.exception]
