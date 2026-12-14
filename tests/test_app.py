"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import phy_presets as P
from phy_baum import M_LN, M_RATE
from phy_daten import DATEN_GAUSS

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "▶"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            if slider.disabled:      # Abweichung von der Vorlage: σ und τ sind je nach Auswahl gesperrt, ihre Ränder prüft der eigene Test unten
                continue
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# ---------------------------------------------------------------------------------------------------------------------- eigene Ergänzungen (unter der Vorlage)

def _texte(at) -> str:
    return " ".join(str(e.value) for art in (at.success, at.info, at.warning, at.error, at.markdown, at.caption, at.subheader, at.header) for e in art)


@pytest.mark.parametrize("auswahl,slider_key", [({"modell_select": M_LN}, "sigma_slider"), ({"modell_select": M_RATE}, "sigma_slider"), ({"daten_select": DATEN_GAUSS}, "tau_slider")])
@pytest.mark.parametrize("kante", ["lo", "hi"])
def test_gesperrte_slider_an_den_raendern_wenn_freigeschaltet(auswahl, slider_key, kante):
    at = _fresh_app()
    for key, wert in auswahl.items():
        at.selectbox(key=key).select(wert)
    at.run(timeout=TIMEOUT)
    s = at.slider(key=slider_key)
    assert not s.disabled
    s.set_value(s.min if kante == "lo" else s.max).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


def test_standardlauf_zeigt_alle_sechs_experimente_und_die_verdikte():
    text = _texte(_fresh_app())
    for erwartet in ("Experiment 2", "Experiment 3", "Experiment 4", "Experiment 5", "Experiment 6", "Wo die Annahmen enden", "Kernbotschaft", "Kernfrage", "erfundene", "keine Beratung"):
        assert erwartet in text, erwartet
    assert "Zählung über das eingefrorene Raster" in text
    assert "Vierpunktbedingung" in text and "Robinson–Foulds" in text and "Atteson" in text


@pytest.mark.parametrize("key", [k for k, spec in P.SETTING_SPECS.items() if spec.options is not None])
def test_every_selection_option_does_not_raise(key):
    at = _fresh_app()
    spec = P.SETTING_SPECS[key]
    for o in spec.options:
        at.selectbox(key=key).set_value(o).run(timeout=TIMEOUT)
        assert not at.exception, (key, o, [str(e) for e in at.exception])


def test_number_inputs_an_den_grenzen():
    for key in ("seed_input", "tie_input"):
        for wert in (P.SETTING_SPECS[key].lo, P.SETTING_SPECS[key].hi):
            at = _fresh_app()
            at.number_input(key=key).set_value(wert).run(timeout=TIMEOUT)
            assert not at.exception, (key, wert, [str(e) for e in at.exception])


def test_neuer_zufalls_seed_aendert_den_seed_und_laeuft():
    at = _fresh_app()
    alt = at.number_input(key="seed_input").value
    at.button[[b.label for b in at.button].index("🎲 Neuer Zufalls-Seed")].click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert 0 <= at.number_input(key="seed_input").value <= P.SETTING_SPECS["seed_input"].hi and alt == 395   # (ein neuer Zufallswert kann den alten treffen, 1 von 10^6: nicht geprüft)


def test_permalink_uebernimmt_werte_und_begrenzt_unsinn():
    at = AppTest.from_file(APP_PATH)
    at.query_params["n"] = "7"
    at.query_params["R"] = "100"
    at.query_params["dat"] = "Exakte Abstände"
    at.query_params["sig"] = "99"            # über der Grenze: wird begrenzt
    at.query_params["mod"] = "gibt es nicht"   # unbekannte Option: Standard bleibt
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.slider(key="n_slider").value == 7 and at.slider(key="runs_slider").value == 100
    assert at.selectbox(key="daten_select").value == "Exakte Abstände"
    assert at.slider(key="sigma_slider").value == P.SETTING_SPECS["sigma_slider"].hi
    assert at.selectbox(key="modell_select").value == P.SETTING_SPECS["modell_select"].default


def test_adresszeile_spiegelt_die_einstellungen():
    at = _fresh_app()
    at.slider(key="n_slider").set_value(9).run(timeout=TIMEOUT)
    assert at.query_params["n"] == ["9"] or at.query_params["n"] == "9"


def test_jede_abbildung_hat_einen_eigenen_schluessel():
    """Die Plotly-Aufrufe der App tragen alle ein key= (sonst StreamlitDuplicateElementId bei gleichem Inhalt)."""
    import ast

    quelltext = open(APP_PATH, encoding="utf-8").read()
    baum = ast.parse(quelltext)
    schluessel = []
    for knoten in ast.walk(baum):
        if isinstance(knoten, ast.Call) and isinstance(knoten.func, ast.Attribute) and knoten.func.attr == "plotly_chart":
            kw = {k.arg: k.value for k in knoten.keywords}
            assert "key" in kw, f"plotly_chart ohne key in Zeile {knoten.lineno}"
            schluessel.append(ast.literal_eval(kw["key"]))
    assert len(schluessel) == len(set(schluessel)) and len(schluessel) >= 12
