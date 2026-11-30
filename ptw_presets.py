"""Permalink (Begrenzen und Prüfen), Presets und Zufalls-Seed-Knopf. Die Regler der Experimente stehen mit in SETTING_SPECS, weil Presets sie setzen."""

import random
from dataclasses import dataclass

import streamlit as st

import ptw_constants as C


def _wahrheit(text: str) -> bool:
    if text in ("1", "True", "true"):
        return True
    if text in ("0", "False", "false"):
        return False
    raise ValueError(text)


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    optionen: tuple | None = None


SETTING_SPECS = {
    "welt": SettingSpec("welt", str, C.DEFAULT_WELT, optionen=tuple(C.WELTEN)),
    "seed": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "radius": SettingSpec("r", float, C.DEFAULT_RADIUS, optionen=C.RADIEN),
    "lam": SettingSpec("lam", float, C.DEFAULT_LAMBDA, optionen=C.LAMBDAS),
    "grund": SettingSpec("grund", str, C.DEFAULT_GRUND, optionen=C.GRUND),
    "e1_welt": SettingSpec("e1welt", str, C.DEFAULT_E1_WELT, optionen=C.E1_WELTEN),
    "e1_pflicht": SettingSpec("e1pflicht", _wahrheit, C.DEFAULT_E1_PFLICHT, optionen=(False, True)),
    "e1_radius": SettingSpec("e1r", float, C.DEFAULT_E1_RADIUS, optionen=C.E1_RADIEN),
    "e1_rein": SettingSpec("e1rein", _wahrheit, C.DEFAULT_E1_BEREINIGT, optionen=(False, True)),
    "e4_welt": SettingSpec("e3welt", str, C.DEFAULT_E4_WELT, optionen=tuple(C.WELTEN)),
    "e4_art": SettingSpec("e3art", str, C.DEFAULT_E4_ART, optionen=C.ARTEN),
}
PRESET_KEYS = {"welt": "welt", "seed": "seed", "radius": "radius", "lam": "lam", "grund": "grund", "e1_welt": "e1_welt",
               "e1_pflicht": "e1_pflicht", "e1_radius": "e1_radius", "e1_rein": "e1_rein", "e4_welt": "e4_welt", "e4_art": "e4_art"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def lies_wert(spec: SettingSpec, text: str):
    """Wert aus der Adresszeile: umwandeln, auf die Grenzen begrenzen bzw. nur zugelassene Optionen annehmen; sonst None."""
    try:
        value = spec.caster(text)
    except (ValueError, TypeError):
        return None
    if spec.optionen is not None:
        return value if value in spec.optionen else None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: gültige Werte aus der Adresszeile übernehmen."""
    if "permalink_loaded" in st.session_state:
        return
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in st.query_params:
            value = lies_wert(spec, st.query_params[spec.url_param])
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            text = ("1" if value else "0") if isinstance(value, bool) else str(value)
            st.query_params[SETTING_SPECS[state_key].url_param] = text
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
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
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed"] = random.randint(0, C.SEED_MAX)
