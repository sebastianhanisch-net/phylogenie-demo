"""Phylogenie: einen Baum aus Abständen schätzen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Aus den Abständen zwischen Arten wird ein Stammbaum geschätzt, und zwar auf erfundenen Bäumen, deren wahre Form bekannt ist. Die Demo vergleicht UPGMA (setzt eine molekulare Uhr voraus) mit
Neighbor-Joining (ohne Uhr), prüft die Vierpunktbedingung, rechnet den kleinsten Fall mit vier Arten von Hand nach, misst, wie falsch ein falscher Baum ist, und zeigt, wie viel Fehler in den
Abständen Neighbor-Joining verträgt.

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)  # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import phy_constants as C
import phy_evaluation as EV
import phy_tabellen as T
import phy_visualization as V
from phy_baum import MODELLE, MODELLE_MIT_SIGMA
from phy_daten import DATEN_GAUSS, DATEN_JC, DATENARTEN
from phy_layout import dunkles_design, kopf_css
from phy_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)  # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Phylogenie – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _lauf(zelle):
    return EV.analyse_lauf(zelle)


@st.cache_data(show_spinner=False)
def _beispiel(zelle):
    return EV.beispiel(zelle)


@st.cache_data(show_spinner=False)
def _vierpunkt(zelle, eps):
    return EV.analyse_vierpunkt(_lauf(zelle), eps)


@st.cache_data(show_spinner=False)
def _fehlerrand(e, seed, tie_seed):
    return EV.analyse_fehlerrand(e, seed, tie_seed)


@st.cache_data(show_spinner=False)
def _fehlerrand_kurve(seed, tie_seed):
    return [(e, EV.analyse_fehlerrand(e, seed, tie_seed)) for e in EV.FEHLER_GITTER]


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in phy_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧬 Phylogenie: einen Baum aus Abständen schätzen")
st.markdown(
    """
Aus den **Abständen** zwischen Arten (zum Beispiel: wie verschieden sind ihre Sequenzen?) soll ein **Stammbaum** geschätzt werden. **UPGMA** verbindet immer das nächstliegende Paar und setzt eine **molekulare Uhr** voraus
(alle Äste wachsen gleich schnell); **Neighbor-Joining (NJ)** braucht keine Uhr. Gezählt werden **ungewurzelte Bäume mit beschrifteten Blättern** (jede Art hat einen Namen); „richtig“ heißt: genau dieselbe Menge von **Splits**
(Aufteilungen der Arten in zwei Gruppen) wie im wahren Baum. Der erfundene Baum ist gleichverteilt unter den Topologien oder entsteht aus einer Koaleszenz (Kingman) mit Uhr.

Anwendungsbeispiel: Eine erfundene Gruppe von Arten, deren Sequenzen im Rechner aus einem bekannten Baum erzeugt werden; welches Verfahren findet den Baum wieder, und wie weit liegt es daneben, wenn nicht?
Alle Daten sind erfunden, die Demo gibt keine Beratung.

Weiter unten: fünf weitere Abschnitte (**🔬 Experiment 2 bis 6**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/stammbaum-abstaende-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Aus den Unterschieden zwischen Arten soll ihr Stammbaum erschlossen werden. Die naheliegende Regel fasst zuerst die beiden ähnlichsten zusammen. Sie kann irren: Zwei Arten, die sich wenig verändert haben, sehen einander ähnlich, auch wenn sie nicht enger verwandt sind. Das Verfahren **Neighbor-Joining** berücksichtigt deshalb auch, wie weit jede Art von allen anderen entfernt ist. Verändern sich alle Arten gleich schnell und sind die Abstände genau, liegt auch die einfache Regel richtig. Die Demo erfindet Stammbäume, deren wahre Form bekannt ist, lässt beide Verfahren raten und zeigt, wie oft sie richtig liegen und wie weit ein falscher Baum daneben ist. Alle Daten sind erfunden.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/stammbaum-abstaende-erklaert.html)
        """
    )
# erklaerseite:einfach:end
_kern = EV.kernbotschaft()
if _kern:
    st.info("**Kernbotschaft.** " + _kern)

with st.expander("So funktioniert die Baumschätzung", expanded=True):
    st.markdown(
        """
1. **Erfundener Baum und Daten:** Ein Baum mit n Arten wird gezogen (mit Uhr: Kingman-Koaleszenz; ohne Uhr: gleichverteilte Topologie, Astlängen zufällig); das Mittel aller Abstände ist auf 0,6 skaliert.
   Daraus entstehen die Abstände: **exakt**, mit **Gauß-Rauschen** (Standardabweichung τ mal mittlere Astlänge) oder aus erfundenen **Sequenzen** (Jukes–Cantor, L Positionen, Abstand aus dem Anteil verschiedener Positionen).
2. **UPGMA:** Das Paar mit dem kleinsten Abstand wird verbunden, der neue Abstand ist der Mittelwert über alle Arten der beiden Gruppen; das wiederholt sich bis zum Ende.
   **NJ:** Verbunden wird das Paar mit dem kleinsten Q = (r − 2)·d − Sᵢ − Sⱼ (r = Zahl der Gruppen, S = Zeilensumme), das die Abstände zu allen anderen mitberücksichtigt. Bei Gleichstand entscheidet ein Zufalls-Seed.
3. **Vergleich:** Je Lauf wird geprüft, ob die Menge der Splits mit der des wahren Baums übereinstimmt. Die Genauigkeit ist der Anteil dieser Läufe; verglichen wird gepaart je Baum (Differenz NJ − UPGMA mit Standardfehler),
   „belegt“ heißt: mindestens 2 Standardfehler (SE). Dazu: wie viele Splits ein falscher Baum falsch hat (Experiment 4).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**1 · Läufe auf erfundenen Bäumen (Experiment 1, 2, 4)**")
    modell = st.selectbox("Baummodell", MODELLE, key="modell_select", help="Mit Uhr: Kingman-Koaleszenz, alle Blätter gleich weit von der Wurzel. Ohne Uhr: gleichverteilte Topologie (Blätter beschriftet), Astlängen Exp oder lognormal. "
                          "Mit Ratenstreuung: Kingman-Bäume, jeder Ast mit einem zufälligen Faktor multipliziert.")
    sigma = st.slider("Streuung σ (Ratenstreuung bzw. lognormal)", *bounds("sigma_slider"), key="sigma_slider", step=C.SIGMA_STEP, disabled=modell not in MODELLE_MIT_SIGMA,
                      help="Nur bei „lognormal“ und „Mit Uhr und Ratenstreuung“: je größer, desto ungleicher die Äste (σ = 0 bei lognormal: alle Äste gleich lang, bei Ratenstreuung: wieder eine Uhr).")
    daten = st.selectbox("Abstandsdaten", DATENARTEN, key="daten_select", help="Exakt: die wahren Baumabstände. Gauß: jeder Abstand mit Rauschen. Sequenzen: erfundene Sequenzen nach Jukes–Cantor, Abstand aus dem Anteil verschiedener Positionen.")
    tau = st.slider("Rauschen τ (Gauß, mal mittlere Astlänge)", *bounds("tau_slider"), key="tau_slider", step=C.TAU_STEP, disabled=daten != DATEN_GAUSS, help="Standardabweichung des Rauschens je Abstand.")
    laenge = st.selectbox("Positionen L (Sequenzen)", C.L_WERTE, key="laenge_select", disabled=daten != DATEN_JC, help="Je mehr Positionen, desto genauer die Abstände.")
    n = st.slider("Arten n", *bounds("n_slider"), key="n_slider", help="Live bis 12 Arten; 24 Arten stehen in der eingefrorenen Tabelle (Experiment 5).")
    runs = st.slider("Läufe R", *bounds("runs_slider"), key="runs_slider", step=C.RUNS_STEP, help="So viele erfundene Bäume werden gezogen (mehr Läufe: kleinerer Standardfehler).")
    seed = st.number_input("Zufalls-Seed der Bäume", *bounds("seed_input"), key="seed_input", step=1, help="Bestimmt Bäume und Daten (auch Experiment 6).")
    tie = st.number_input("Zufalls-Seed für Gleichstände", *bounds("tie_input"), key="tie_input", step=1, help="Bei gleichen Abständen entscheidet dieser Zufall, welches Paar verbunden wird.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)
    st.markdown("**2 · Vierpunktbedingung**")
    eps = st.slider("Toleranz ε (mal mittlere Astlänge)", *bounds("eps_slider"), key="eps_slider", step=C.EPS_STEP, help="Ein Vierling gilt als verletzt, wenn die zwei größten Paarsummen um mehr als ε mal die mittlere Astlänge auseinanderliegen.")
    st.markdown("**3 · Vier Arten (kleinster Fall)**")
    p3 = st.slider("Lange Äste p (an A und C)", *bounds("p3_slider"), key="p3_slider", step=C.PQI_STEP, help="Länge der Äste zu A und C.")
    q3 = st.slider("Kurze Äste q (an B und D)", *bounds("q3_slider"), key="q3_slider", step=C.PQI_STEP, help="Länge der Äste zu B und D.")
    i3 = st.slider("Innere Kante m", *bounds("i3_slider"), key="i3_slider", step=C.PQI_STEP, help="UPGMA liegt falsch genau dann, wenn |p − q| größer als m ist.")
    st.markdown("**5 · Eingefrorene Kurven**")
    kurve5 = st.selectbox("Kurve", C.KURVEN5, key="kurve5_select", help="Genauigkeit gegen die Streuung σ der Äste bzw. der Raten; die Zellen sind vorab gerechnet.")
    st.markdown("**6 · Fehler in den Abständen**")
    e6 = st.slider("Fehler e (mal kürzester Ast)", *bounds("e6_slider"), key="e6_slider", step=C.E6_STEP, help="Jeder Abstand wird um e mal die Länge des kürzesten Astes gestört, Vorzeichen zufällig.")

sync_query_params({"modell_select": modell, "sigma_slider": float(sigma), "daten_select": daten, "tau_slider": float(tau), "laenge_select": int(laenge), "n_slider": int(n), "runs_slider": int(runs),
                   "seed_input": int(seed), "tie_input": int(tie), "eps_slider": float(eps), "p3_slider": float(p3), "q3_slider": float(q3), "i3_slider": float(i3), "kurve5_select": kurve5,
                   "e6_slider": float(e6)})

settings = EV.Settings(modell, round(float(sigma), 4), daten, round(float(tau), 4), int(laenge), int(n), int(runs), int(seed), int(tie), round(float(eps), 4), round(float(p3), 4), round(float(q3), 4),
                       round(float(i3), 4), kurve5, round(float(e6), 4))
zelle = EV.zelle_aus(settings)

# ====================================================================================================================== 1 Rangfolge

st.markdown("## 🎯 Ergebnis: Wie oft finden UPGMA und Neighbor-Joining den wahren Baum?")
with st.spinner(f"Ziehe {EV.ganz(zelle.runs)} Bäume mit {zelle.n} Arten und schätze sie mit beiden Verfahren (Größenordnung {EV.dz(EV.geschaetzte_sekunden(zelle), 1)} s auf dem Entwicklungsrechner, in der Cloud länger) …"):
    a = _lauf(zelle)
    bsp = _beispiel(zelle)
s = a.stat
m1, m2, m3, m4 = st.columns(4)
m1.metric("UPGMA: Baum richtig", EV.dz(s.acc_u, 3), delta=f"SE {EV.dz(s.se_u, 3)}", delta_color="off")
m2.metric("Neighbor-Joining: Baum richtig", EV.dz(s.acc_n, 3), delta=f"SE {EV.dz(s.se_n, 3)}", delta_color="off")
m3.metric("Differenz NJ − UPGMA", EV.vz(s.diff), delta=f"SE {EV.dz(s.se_diff, 3)}, {EV.dz(abs(s.z), 1)} SE", delta_color="off")
m4.metric("Läufe", EV.ganz(s.R), delta=f"{EV.ganz(s.gesaettigt)} mit gesättigtem Paar" if zelle.daten == DATEN_JC else "ohne Sequenzen", delta_color="off")
g1, g2 = st.columns(2)
g1.plotly_chart(V.build_genauigkeit(s), width="stretch", key="genauigkeit")
g2.plotly_chart(V.build_paarung(s), width="stretch", key="paarung")
st.caption("Links: Anteil der Läufe, in denen die Menge der Splits genau stimmt (±1 SE). Rechts: dieselben Läufe nach Paaren sortiert; die Differenz NJ − UPGMA entsteht aus den Läufen, in denen nur eines der Verfahren richtig liegt.")
st.markdown("**Ein gezogener Baum (der erste Lauf)**: wahrer Baum, UPGMA-Baum, NJ-Baum. Grün: Split kommt im wahren Baum vor, rot: nicht; der NJ-Baum hat keine Wurzel und hängt am Blatt A.")
b1, b2, b3 = st.columns(3)
b1.plotly_chart(V.build_baum(bsp.baum.kanten, bsp.baum.wurzel, zelle.n, titel="wahrer Baum"), width="stretch", key="baum_wahr")
uk, uw = EV.upgma_kanten(bsp.upgma_verschmelzungen, zelle.n)
b2.plotly_chart(V.build_baum(uk, uw, zelle.n, wahr=bsp.wahr, titel="UPGMA"), width="stretch", key="baum_upgma")
b3.plotly_chart(V.build_baum(V.richte(bsp.nj_kanten, 0), 0, zelle.n, wahr=bsp.wahr, titel="Neighbor-Joining"), width="stretch", key="baum_nj")

st.markdown("## ❓ Kernfrage: Welches Verfahren liegt vorn, und ist der Unterschied belegt?")
kind, text = EV.verdict_rangfolge(zelle, s)
getattr(st, kind)(text)
st.caption("Genauigkeit = Anteil der Läufe mit genau dem wahren Baum (Zählweise: ungewurzelt, Blätter beschriftet). SE = Standardfehler des Anteils bzw. der gepaarten Differenz je Baum. „Belegt“: Betrag der Differenz mindestens 2 SE, vor den Läufen festgelegt. "
           "**Falle „NJ ist besser“:** Das gilt ohne Uhr; mit Uhr, Rauschen, Kingman-Bäumen und dem festen mittleren Blattabstand 0,6 liegt UPGMA in den meisten Zellen vorn (Experiment 5), bei anderem mittleren Abstand ist das nicht gemessen. Das Preset „Ohne Uhr, exakte Abstände“ zeigt den Gegenfall.")

st.markdown("---")

# ====================================================================================================================== 2 Vierpunktbedingung

st.subheader("🔬 Experiment 2: Sind die Abstände Baumabstände? (Vierpunktbedingung)")
st.caption("Abstände, die die Dreiecksungleichung erfüllen, stammen genau dann aus einem Baum (mit nichtnegativen Astlängen), wenn für je vier Arten die zwei größten der drei Paarsummen gleich sind (Vierpunktbedingung; Pachter und Sturmfels, Satz 13). Hier werden dieselben Läufe wie in Experiment 1 geprüft; "
           "mit Toleranz ε darf die Abweichung dieser beiden Summen bis ε mal die mittlere Astlänge betragen.")
vp = _vierpunkt(zelle, settings.eps)
v1, v2, v3 = st.columns(3)
v1.metric("Vierlinge je Lauf", EV.ganz(vp.je_lauf_gesamt), delta=f"n = {zelle.n}", delta_color="off")
v2.metric("Verletzte Vierlinge", EV.prozent(vp.verletzt / vp.gesamt), delta=f"{EV.ganz(vp.verletzt)} von {EV.ganz(vp.gesamt)}", delta_color="off")
v3.metric("Läufe ohne Verletzung", EV.ganz(vp.alle_erfuellt), delta=f"von {EV.ganz(vp.runs)}", delta_color="off")
st.plotly_chart(V.build_vierpunkt(vp.je_lauf, vp.runs), width="stretch", key="vierpunkt")
kind, text = EV.verdict_vierpunkt(zelle, vp)
getattr(st, kind)(text)

st.markdown("---")

# ====================================================================================================================== 3 Kleinfall

st.subheader("🔬 Experiment 3: Der kleinste Fall: vier Arten, von Hand nachrechenbar")
st.caption("Wahrer Baum AB|CD: lange Äste p an A und C, kurze Äste q an B und D, innere Kante m. Die Abstände sind exakt (Brüche), also gilt die Vierpunktbedingung und NJ findet den Baum. "
           "UPGMA verbindet zuerst das Paar mit dem kleinsten Abstand und liegt falsch genau dann, wenn |p − q| > m ist; bei Gleichheit entscheidet das Los.")
kf = EV.analyse_kleinfall(settings)
st.plotly_chart(V.build_kleinfall(kf), width="stretch", key="kleinfall")
st.dataframe(
    [{"Paar": EV.paarname(p), "Abstand": EV.dz(float(kf.D[p[0]][p[1]]), 3)} for p in ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))] +
    [{"Paar": "Zeilensummen S (A, B, C, D)", "Abstand": ", ".join(EV.dz(float(kf.nj_S[i]), 2) for i in range(4))}],
    hide_index=True, width="stretch",
)
kind, text = EV.verdict_kleinfall(kf)
getattr(st, kind)(text)

st.markdown("---")

# ====================================================================================================================== 4 RF

st.subheader("🔬 Experiment 4: Wie falsch ist ein falscher Baum?")
st.caption("Ein Baum mit genau den wahren Splits ist selten; aber wie viele Splits fehlen, wenn er nicht stimmt? Der Robinson–Foulds-Abstand zählt die Splits, die nur einer der beiden Bäume hat; bei zwei binären Bäumen ist er das Doppelte der fehlenden Splits, "
           "geteilt durch 2 (n − 3) ist es der Anteil falscher Splits. Dieselben Läufe wie in Experiment 1.")
st.plotly_chart(V.build_rf(a.res), width="stretch", key="rf")
r1, r2, r3 = st.columns(3)
r1.metric("Falsche Splits, UPGMA", EV.prozent(s.falsch_u), delta=f"SE {EV.prozent(s.se_falsch_u)}", delta_color="off")
r2.metric("Falsche Splits, NJ", EV.prozent(s.falsch_n), delta=f"SE {EV.prozent(s.se_falsch_n)}", delta_color="off")
r3.metric("Zufallsbaum (exakte Formel)", EV.prozent(s.falsch_zufall), delta="gleichverteilte Topologie", delta_color="off")
kind, text = EV.verdict_rf(zelle, s, a.res)
getattr(st, kind)(text)

st.markdown("---")

# ====================================================================================================================== 5 Raster und Streuung

st.subheader("🔬 Experiment 5: Das Raster und die Streuungskurven (eingefroren)")
st.caption("Zu teuer für einen Klick, deshalb vorab gerechnet (`tools/phy_make_tables.py`, Zufalls-Seeds der Tabelle getrennt von denen der App): n = 6, 12, 24 mit und ohne Uhr, vier verrauschte Datenarten und exakte Abstände; "
           f"je {EV.ganz(T.LAEUFE)} Läufe, bei n = 24 je {EV.ganz(T.LAEUFE_N24)}. "
           "Gezählt wird mit „belegt ab 2 SE“, so wie in Experiment 1.")
raster = EV.raster_stats()
if not raster:
    st.warning("Die eingefrorene Tabelle (phy_eingefroren.json) fehlt.")
else:
    rc1, rc2 = st.columns(2)
    rc1.markdown("**Mit Uhr (Kingman)**")
    rc1.plotly_chart(V.build_raster(raster, "Mit Uhr (Kingman)"), width="stretch", key="raster_uhr")
    rc2.markdown("**Ohne Uhr (gleichverteilt, Äste Exp)**")
    rc2.plotly_chart(V.build_raster(raster, "Ohne Uhr (gleichverteilt, Äste Exp)"), width="stretch", key="raster_exp")
    kind, text = EV.verdict_raster(raster)
    getattr(st, kind)(text)
    st.dataframe([EV.tabelle_zeile(zl, st_) for zl, st_ in raster], hide_index=True, width="stretch")
    st.caption(EV.n24_hinweis(raster))
    punkte = EV.streuung_stats(kurve5)
    st.markdown(f"**Kurve: {kurve5}**")
    xt = "Streuung σ der Astlängen (lognormal)" if kurve5 == C.K_LN else "Ratenstreuung σ auf den Ästen"
    st.plotly_chart(V.build_kurve(punkte, xt), width="stretch", key="kurve")
    kind, text = EV.verdict_streuung(kurve5, punkte)
    getattr(st, kind)(text)
    st.dataframe([{"σ": EV.dz(sg, 2), "UPGMA": EV.dz(st_.acc_u, 3), "NJ": EV.dz(st_.acc_n, 3), "NJ − UPGMA": EV.vz(st_.diff) + f" (SE {EV.dz(st_.se_diff, 3)})", "Urteil": st_.urteil} for sg, st_ in punkte],
                 hide_index=True, width="stretch")

st.markdown("---")

# ====================================================================================================================== 6 Fehlerrand

st.subheader("🔬 Experiment 6: Wie viel Fehler verträgt Neighbor-Joining?")
st.caption("Nach Atteson (1999, hier nach Mihaescu, Levy und Pachter): NJ findet den richtigen Baum, wenn jeder Abstand um weniger als die Hälfte der kürzesten Astlänge vom wahren Wert abweicht. "
           "Die Demo prüft das nur: erst an einem gezielt gebauten Fall mit vier Arten (exakt, Brüche), dann an Zufallsbäumen mit Fehlern der Größe e mal kürzester Ast.")
st.markdown("**Vier Arten, Fehler gezielt gegen den wahren Baum** (innere Kante m = 1, also m/2 = 1/2; Äste 3, 2, 3, 2):")
st.dataframe([{"Fehler e": EV.bruch_text(e), "NJ": text_} for e, text_ in EV.vier_arten_zeilen()], hide_index=True, width="stretch")
with st.spinner(f"Rechne {EV.ganz(EV.LAEUFE_ZUFALLSBAUM)} Zufallsbäume je Fehlerstufe …"):
    fr = _fehlerrand(float(settings.e6), settings.seed, settings.tie_seed)
    kurve6 = _fehlerrand_kurve(settings.seed, settings.tie_seed)
st.plotly_chart(V.build_fehlerrand(kurve6, (float(settings.e6), fr)), width="stretch", key="fehlerrand")
kind, text = EV.verdict_fehlerrand(float(settings.e6), fr)
getattr(st, kind)(text)
st.caption(EV.fehlerrand_hinweis())

st.markdown("---")

# ====================================================================================================================== Grenzen

st.subheader("🚧 Wo die Annahmen enden")
_grenzen = EV.grenzen_tabelle()
if _grenzen:
    st.markdown(_grenzen)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/stammbaum-abstaende-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Arten mit Abständen $d_{ij}$, exakt oder gestört. Gesucht sind die Splits des Stammbaums: die Aufteilungen der Arten, die seine inneren Kanten erzeugen.

| Symbol | Bedeutung |
|---|---|
| $d_{ij}$ | Abstand der Arten $i$ und $j$ |
| $S_i$ | Summe der Abstände der Gruppe $i$ zu allen anderen |
| $r$ | Zahl der Gruppen im aktuellen Schritt |
| $Q_{ij}$ | Auswahlkriterium von Neighbor-Joining; das Paar mit dem kleinsten Wert wird verbunden |
| $\ell_{\min}$ | Länge der kürzesten Kante des Baums |
| $R$ | Zahl der Läufe |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/stammbaum-abstaende-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben:** $n$ Arten mit Abständen $d_{ij}$ (Blattabstände eines unbekannten Baums, exakt oder gestört). **Gesucht:** die Menge der Splits des Baums; ein Baum mit $n$ Blättern hat $n-3$ innere Kanten.

| Symbol | Bedeutung |
|---|---|
| $d_{ij}$, $S_i$ | Abstand der Arten $i$, $j$; Zeilensumme $S_i = \sum_k d_{ik}$ |
| $r$ | Zahl der Gruppen im aktuellen Schritt |
| $\tau$, $\bar\ell$ | Stärke des Gauß-Rauschens; mittlere Astlänge (Gesamtlänge geteilt durch $2n-3$) |
| $L$, $f$ | Zahl der Positionen; Anteil verschiedener Positionen zweier Sequenzen |
| $R$ | Zahl der Läufe |

**Vierpunktbedingung** (Pachter und Sturmfels, Satz 13): Abstände, die die Dreiecksungleichung erfüllen, sind genau dann Baumabstände, wenn von den drei Summen für je vier Arten die zwei größten gleich sind.

$$d_{ij} + d_{kl} \;\le\; \max\bigl(d_{ik} + d_{jl},\; d_{il} + d_{jk}\bigr) \quad \text{für alle } i, j, k, l .$$

**UPGMA** verbindet die Gruppen $A$, $B$ mit kleinstem mittleren Abstand; der Abstand zu einer weiteren Gruppe $C$ ist das gewichtete Mittel:

$$d(A \cup B,\, C) = \frac{|A|\, d(A, C) + |B|\, d(B, C)}{|A| + |B|} .$$

**Neighbor-Joining** verbindet das Paar mit dem kleinsten $Q$:

$$Q_{ij} = (r - 2)\, d_{ij} - S_i - S_j .$$

**Kleinster Fall** (vier Arten, Baum $AB|CD$, Äste $p$ an $A$, $C$, Äste $q$ an $B$, $D$, innere Kante $m$): die Abstände sind

$$d_{AB} = d_{CD} = p + q, \qquad d_{AC} = 2p + m, \qquad d_{BD} = 2q + m, \qquad d_{AD} = d_{BC} = p + q + m ,$$

und UPGMA verbindet ein falsches Paar genau dann, wenn $|p - q| > m$ ist (bei Gleichheit entscheidet das Los); NJ findet den Baum in jedem Fall.

**Jukes–Cantor** (Abstand aus dem Anteil $f$ verschiedener Positionen; ab $f \ge 0{,}74$ auf $0{,}74$ gekappt):

$$d = -\tfrac{3}{4} \ln\!\Bigl(1 - \tfrac{4}{3}\, f\Bigr) .$$

**Zahl der Topologien** ungewurzelter binärer Bäume mit $n$ beschrifteten Blättern (nicht $n^{n-2}$, das zählt beschriftete Bäume):

$$(2n-5)!! = 3 \cdot 5 \cdots (2n-5) .$$

**Robinson–Foulds-Abstand** und Anteil falscher Splits (bei binären Bäumen ist $\mathrm{RF} = 2 \times$ fehlende Splits):

$$\mathrm{RF}(T_1, T_2) = |\Sigma(T_1) \,\triangle\, \Sigma(T_2)|, \qquad \text{Anteil falscher Splits} = \frac{\mathrm{RF}}{2(n-3)} .$$

**Zufallsbaum als Vergleichswert** (eigene Rechnung, exakt in Brüchen): für zwei unabhängige gleichverteilte Topologien ist die erwartete Zahl gemeinsamer Splits $\sum_{s} P(s)^2$ mit der Wahrscheinlichkeit $P(s)$, dass ein Split vorkommt:

$$\mathbb{E}\!\left[\frac{\mathrm{RF}}{2(n-3)}\right] = 1 - \frac{1}{n-3} \sum_{s} P(s)^2 .$$

**Standardfehler und Urteil** (Anteil $\hat a$ über $R$ Läufe; gepaarte Differenz $d_r \in \{-1, 0, +1\}$ je Baum):

$$\mathrm{SE}(\hat a) = \sqrt{\frac{\hat a\,(1-\hat a)}{R}}, \qquad z = \frac{\bar d}{\mathrm{SE}(\bar d)}, \qquad \text{belegt} \iff |z| \ge 2 .$$

**Grenze von Atteson** (1999, hier nach Mihaescu, Levy und Pachter; die Demo prüft sie nur): NJ liefert die richtige Topologie, wenn

$$\max_{i,j} \bigl|\hat d_{ij} - d_{ij}\bigr| \;<\; \tfrac12 \, \ell_{\min} ,$$

mit der Länge $\ell_{\min}$ der kürzesten Kante.

**Literatur** (gelesen): Gascuel und Steel, „Neighbor-Joining Revealed“, Mol. Biol. Evol. 23(11), 1997–2000 (2006): Auswahlkriterium, Längen- und Reduktionsformel von NJ in der Fassung von Studier und Keppler, die mit der von Saitou und Nei (1987) gleichwertig ist.
Mihaescu, Levy und Pachter, „Why neighbor-joining works“ (arXiv cs/0602041): Fehlergrenze von Atteson (1999). Pachter und Sturmfels, „The Mathematics of Phylogenomics“ (arXiv math/0409132): Vierpunktbedingung.
Saitou und Nei sowie Atteson sind nach diesen Arbeiten zitiert, nicht selbst gelesen. Die Messungen und Zählungen dieser Demo sind eigene Umsetzungen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
