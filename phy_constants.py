"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

from phy_baum import M_EXP, M_RATE, M_UHR
from phy_daten import DATEN_EXAKT, DATEN_GAUSS, DATEN_JC

# --- Abschnitt 1, 2, 4: Läufe mit erfundenen Bäumen
DEFAULT_MODELL = M_UHR
DEFAULT_DATEN = DATEN_JC
N_MIN, N_MAX, DEFAULT_N = 4, 12, 12                      # live bis 12 Arten (n = 24 steht eingefroren in der Tabelle)
RUNS_MIN, RUNS_MAX, RUNS_STEP, DEFAULT_RUNS = 100, 600, 100, 600
SIGMA_MIN, SIGMA_MAX, SIGMA_STEP, DEFAULT_SIGMA = 0.0, 3.0, 0.1, 0.6
TAU_MIN, TAU_MAX, TAU_STEP, DEFAULT_TAU = 0.05, 0.6, 0.05, 0.1
L_WERTE = (100, 200, 500, 1000, 2000)
DEFAULT_L = 1000
SEED_MAX, DEFAULT_SEED, DEFAULT_TIE = 999999, 395, 7
# --- Abschnitt 2: Toleranz der Vierpunktbedingung in Vielfachen der mittleren Astlänge
EPS_MIN, EPS_MAX, EPS_STEP, DEFAULT_EPS = 0.0, 1.0, 0.05, 0.0
# --- Abschnitt 3: kleinster Fall (Astlängen p, q und innere Kante m, im Code i)
PQI_MIN, PQI_MAX, PQI_STEP = 0.05, 2.0, 0.05
DEFAULT_P, DEFAULT_Q, DEFAULT_I = 1.0, 0.1, 0.1
# --- Abschnitt 5: eingefrorene Streuungskurven
K_LN = "Äste lognormal, ohne Uhr (exakte Abstände)"
K_RATE_EXAKT = "Ratenstreuung auf Uhr-Bäumen (exakte Abstände)"
K_RATE_JC = "Ratenstreuung auf Uhr-Bäumen (Sequenzen, 1000 Positionen)"
KURVEN5 = (K_LN, K_RATE_EXAKT, K_RATE_JC)
DEFAULT_KURVE5 = K_RATE_EXAKT
# --- Abschnitt 6: Fehler in den Abständen (Vielfache des kürzesten Astes)
E6_MIN, E6_MAX, E6_STEP, DEFAULT_E6 = 0.1, 1.5, 0.05, 0.2
ATTESON_GRENZE = 0.5                                    # Hälfte des kürzesten Astes

# Rechenzeit je Lauf in Millisekunden (Richtwerte vom Entwicklungsrechner, nur als Größenordnung für die Zeitangabe am Spinner; die Cloud ist nicht gemessen)
MS_JE_LAUF = {DATEN_EXAKT: 1.0, DATEN_JC: 2.0, DATEN_GAUSS: 5.0}

COLOR_UPGMA = "#1f6fb2"
COLOR_NJ = "#d9822b"
COLOR_ZUFALL = "rgba(120,120,120,0.8)"
COLOR_WAHR = "#2F6B65"

# Reglerwerte, die jedes Preset setzt (alle übrigen Regler bekommen den Standardwert, siehe phy_presets.apply_preset)
_STANDARD = {
    "modell": DEFAULT_MODELL, "sigma": DEFAULT_SIGMA, "daten": DEFAULT_DATEN, "tau": DEFAULT_TAU, "L": DEFAULT_L, "n": DEFAULT_N, "runs": DEFAULT_RUNS,
    "seed": DEFAULT_SEED, "tie": DEFAULT_TIE, "eps": DEFAULT_EPS, "p3": DEFAULT_P, "q3": DEFAULT_Q, "i3": DEFAULT_I, "kurve5": DEFAULT_KURVE5, "e6": DEFAULT_E6,
}

PRESETS = {
    "Mit Uhr, 12 Arten, 1000 Positionen": {},
    "Mit Uhr, 6 Arten, 200 Positionen": {"n": 6, "L": 200},
    "Mit Uhr, Gauß-Rauschen 0,1": {"daten": DATEN_GAUSS, "tau": 0.1},
    "Mit Uhr, exakte Abstände": {"daten": DATEN_EXAKT},
    "Ohne Uhr, exakte Abstände": {"modell": M_EXP, "daten": DATEN_EXAKT},
    "Ratenstreuung 0,6, exakte Abstände": {"modell": M_RATE, "sigma": 0.6, "daten": DATEN_EXAKT},
    "Vier Arten: lange Äste, kurze Innenkante": {"p3": 2.0, "q3": 0.25, "i3": 0.25},
    "Vier Arten: lange Innenkante": {"p3": 1.0, "q3": 0.1, "i3": 1.0},
    "Fehler unter der Hälfte des kürzesten Astes": {"e6": 0.45},
    "Fehler so groß wie der kürzeste Ast": {"e6": 1.0},
}
PRESETS = {name: {**_STANDARD, **werte} for name, werte in PRESETS.items()}
PRESET_HELP = {
    "Mit Uhr, 12 Arten, 1000 Positionen": "Standard: erfundene Bäume mit Uhr (alle Äste gleich schnell), Sequenzen mit 1000 Positionen, 12 Arten, 600 Läufe: UPGMA gegen Neighbor-Joining.",
    "Mit Uhr, 6 Arten, 200 Positionen": "Wenig Daten, kleiner Baum: kurze Sequenzen machen die Abstände ungenauer.",
    "Mit Uhr, Gauß-Rauschen 0,1": "Abstände mit Gauß-Rauschen der Stärke 0,1 (in Vielfachen der mittleren Astlänge). Das Ergebnis liegt dicht an der Schwelle für „belegt“: Die Zeile kann „innerhalb der Streuung“ lauten.",
    "Mit Uhr, exakte Abstände": "Ohne Rauschen finden beide Verfahren den Baum immer: ein Fall ohne Unterschied.",
    "Ohne Uhr, exakte Abstände": "Äste mit Exp-Längen, keine Uhr, exakte Abstände: UPGMA liegt bei 12 Arten fast immer falsch (0,007 richtig in der Tabelle), bei 6 Arten in 28 % der Läufe richtig; Neighbor-Joining findet den Baum bei exakten Abständen in allen Läufen der Tabelle.",
    "Ratenstreuung 0,6, exakte Abstände": "Dieselben Kingman-Bäume, aber jeder Ast mit einem zufälligen Ratenfaktor (Streuung 0,6): die Uhr geht verloren, die Topologie bleibt gleich verteilt.",
    "Vier Arten: lange Äste, kurze Innenkante": "Vier Arten mit zwei langen und zwei kurzen Ästen und kurzer innerer Kante: UPGMA verbindet das falsche Paar.",
    "Vier Arten: lange Innenkante": "Dieselben Äste, aber die innere Kante ist länger als |p − q|: UPGMA liegt richtig.",
    "Fehler unter der Hälfte des kürzesten Astes": "Jeder Abstand wird um 0,45 × kürzester Ast gestört (zufälliges Vorzeichen), also unter der Grenze der Literatur.",
    "Fehler so groß wie der kürzeste Ast": "Jeder Abstand wird um 1,0 × kürzester Ast gestört, doppelt so viel wie die Grenze der Literatur erlaubt.",
}
