"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Jeder Regler der Seitenleiste steht in SETTING_SPECS (tests/test_layout.py prüft das): Zahlen mit Grenzen und Auswahl (Baummodell, Daten, Länge der Sequenzen, Kurve).
Regler, die nur zu einer Auswahl gehören (σ, τ, Länge der Sequenzen), bleiben sichtbar und sind dann ausgegraut (`disabled`), statt zu verschwinden."""

import random
from dataclasses import dataclass

import streamlit as st

import phy_constants as C
from phy_baum import MODELLE
from phy_daten import DATENARTEN

TEXT_MAX = 400


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


SETTING_SPECS = {
    "modell_select": SettingSpec("mod", str, C.DEFAULT_MODELL, options=MODELLE),
    "sigma_slider": SettingSpec("sig", float, C.DEFAULT_SIGMA, C.SIGMA_MIN, C.SIGMA_MAX),
    "daten_select": SettingSpec("dat", str, C.DEFAULT_DATEN, options=DATENARTEN),
    "tau_slider": SettingSpec("tau", float, C.DEFAULT_TAU, C.TAU_MIN, C.TAU_MAX),
    "laenge_select": SettingSpec("L", int, C.DEFAULT_L, options=C.L_WERTE),
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "runs_slider": SettingSpec("R", int, C.DEFAULT_RUNS, C.RUNS_MIN, C.RUNS_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "tie_input": SettingSpec("tie", int, C.DEFAULT_TIE, 0, C.SEED_MAX),
    "eps_slider": SettingSpec("eps", float, C.DEFAULT_EPS, C.EPS_MIN, C.EPS_MAX),
    "p3_slider": SettingSpec("p", float, C.DEFAULT_P, C.PQI_MIN, C.PQI_MAX),
    "q3_slider": SettingSpec("q", float, C.DEFAULT_Q, C.PQI_MIN, C.PQI_MAX),
    "i3_slider": SettingSpec("i", float, C.DEFAULT_I, C.PQI_MIN, C.PQI_MAX),
    "kurve5_select": SettingSpec("kur", str, C.DEFAULT_KURVE5, options=C.KURVEN5),
    "e6_slider": SettingSpec("e", float, C.DEFAULT_E6, C.E6_MIN, C.E6_MAX),
}
PRESET_KEYS = {
    "modell": "modell_select", "sigma": "sigma_slider", "daten": "daten_select", "tau": "tau_slider", "L": "laenge_select", "n": "n_slider", "runs": "runs_slider",
    "seed": "seed_input", "tie": "tie_input", "eps": "eps_slider", "p3": "p3_slider", "q3": "q3_slider", "i3": "i3_slider", "kurve5": "kurve5_select", "e6": "e6_slider",
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenzen(spec, value):
    """Wert auf die Grenzen bzw. Auswahl des Reglers bringen; None, wenn er nicht zu retten ist (dann gilt der Standard)."""
    if spec.options is not None:
        return value if value in spec.options else None
    if spec.caster is str:
        return str(value)[:TEXT_MAX]
    if spec.caster is float and value != value:       # nan
        return None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            value = begrenzen(spec, value)
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler, auch den, zu dem das Preset nichts sagt (Standardwert): die Hervorhebung muss zum angezeigten Fall passen."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
