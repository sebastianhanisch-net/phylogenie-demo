"""Auswertung: Einstellungen, Analysen der sechs Abschnitte und die Verdikte (reine Funktionen: `verdict_*(…) -> (Art, Text)`).

Art ist "success", "info" oder "warning" (Streamlit-Meldung). Jede Zahl im Text kommt aus der Rechnung; jede Aussage nennt ihre Voraussetzung (Zelle, Läufe, Zähleinheit).
„Belegt“ heißt: Differenz mindestens 2 Standardfehler (Schwelle vor den Läufen festgelegt, siehe `phy_statistik`)."""

from dataclasses import dataclass

import phy_constants as C
import phy_tabellen as T
from phy_baum import M_EXP, M_UHR, MODELLE_MIT_SIGMA
from phy_daten import DATEN_EXAKT, DATEN_GAUSS, DATEN_JC
from phy_fehlerrand import (
    LAEUFE_ZUFALLSBAUM,
    N_ZUFALLSBAUM,
    RAND_E,
    fehlerrand_lauf,
    vier_arten_rand,
)
from phy_kleinfall import kleinfall, paarname
from phy_masse import verletzte_vierlinge, vierlinge
from phy_messung import Zelle, messe_zelle, mix_seed, ziehe_lauf
from phy_nj import nj
from phy_rng import SplitMix64
from phy_statistik import Stat, se_anteil, statistik
from phy_upgma import upgma


# ------------------------------------------------------------------------------------------------------------------------------- Zahlenformate
def dz(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{stellen}f}".replace(".", ",").replace("-", "−")


def vz(x: float, stellen: int = 3) -> str:
    """Zahl mit Vorzeichen (echtes Minuszeichen) und Dezimalkomma."""
    s = dz(abs(x), stellen)
    return ("−" if x < 0 and float(s.replace(",", ".")) != 0 else "+") + s


def ganz(x: int) -> str:
    """Ganze Zahl mit Punkt als Tausendertrenner."""
    return f"{int(x):,}".replace(",", ".")


def prozent(x: float, stellen: int = 1) -> str:
    """Anteil 0 bis 1 als Prozentzahl mit Komma."""
    return dz(100 * x, stellen) + " %"


# ------------------------------------------------------------------------------------------------------------------------------- Einstellungen
@dataclass(frozen=True)
class Settings:
    modell: str = C.DEFAULT_MODELL
    sigma: float = C.DEFAULT_SIGMA
    daten: str = C.DEFAULT_DATEN
    tau: float = C.DEFAULT_TAU
    L: int = C.DEFAULT_L
    n: int = C.DEFAULT_N
    runs: int = C.DEFAULT_RUNS
    seed: int = C.DEFAULT_SEED
    tie_seed: int = C.DEFAULT_TIE
    eps: float = C.DEFAULT_EPS
    p3: float = C.DEFAULT_P
    q3: float = C.DEFAULT_Q
    i3: float = C.DEFAULT_I
    kurve5: str = C.DEFAULT_KURVE5
    e6: float = C.DEFAULT_E6


def zelle_aus(s: Settings) -> Zelle:
    """Die Messzelle zu den Reglern; nicht benutzte Regler (σ ohne Streuungsmodell, τ ohne Rauschen, L ohne Sequenzen) werden auf Standard gesetzt, damit der Cache sie nicht unterscheidet."""
    return Zelle(
        n=s.n, modell=s.modell, sigma=round(s.sigma, 6) if s.modell in MODELLE_MIT_SIGMA else 0.0, daten=s.daten,
        tau=round(s.tau, 6) if s.daten == DATEN_GAUSS else 0.1, L=s.L if s.daten == DATEN_JC else 1000, runs=s.runs, seed=s.seed, tie_seed=s.tie_seed,
    )


def geschaetzte_sekunden(z: Zelle) -> float:
    """Grobe Zeit der Läufe auf dem Entwicklungsrechner (Richtwert aus `MS_JE_LAUF`, wächst mit n², nur eine Größenordnung); in der Cloud dauert es länger, wie viel länger, ist nicht gemessen."""
    return z.runs * C.MS_JE_LAUF[z.daten] * (z.n / 12.0) ** 2 / 1000.0


# ------------------------------------------------------------------------------------------------------------------------------- Analysen
@dataclass
class Lauf:
    zelle: Zelle
    res: object
    stat: Stat


def analyse_lauf(z: Zelle) -> Lauf:
    res = messe_zelle(z, matrizen=True)
    return Lauf(z, res, statistik(res))


@dataclass
class Beispiel:
    baum: object
    wahr: frozenset
    E: list
    upgma_splits: set
    upgma_verschmelzungen: list
    nj_splits: set
    nj_kanten: list


def beispiel(z: Zelle) -> Beispiel:
    """Der erste Lauf der Zelle noch einmal (gleiche Zufalls-Seeds), mit den geschätzten Bäumen, zum Zeichnen."""
    rng = SplitMix64(z.seed)
    tie = SplitMix64(z.tie_seed)
    baum, wahr, E, _ = ziehe_lauf(z, rng)
    su, merges = upgma(E, z.n, tie)
    sn, kanten = nj(E, z.n, tie)
    return Beispiel(baum, wahr, E, su, merges, sn, kanten)


def upgma_kanten(verschmelzungen, n: int):
    """Kanten (Eltern, Kind, Länge) des UPGMA-Baums: der Knoten einer Verschmelzung liegt bei halbem mittleren Abstand; gibt (Kanten, Wurzel)."""
    hoehe = {i: 0.0 for i in range(n)}
    knoten_von = {1 << i: i for i in range(n)}
    kanten = []
    naechster = n
    for a, b, d in verschmelzungen:
        u = naechster
        naechster += 1
        h = d / 2
        for m in (a, b):
            kind = knoten_von[m]
            kanten.append((u, kind, h - hoehe[kind]))
        hoehe[u] = h
        knoten_von[a | b] = u
    return kanten, naechster - 1


@dataclass
class Vierpunkt:
    n: int
    runs: int
    je_lauf: object          # Feld: verletzte Vierlinge je Lauf
    je_lauf_gesamt: int      # Vierlinge je Lauf
    verletzt: int
    gesamt: int
    alle_erfuellt: int       # Läufe, in denen kein Vierling verletzt ist
    eps: float


def analyse_vierpunkt(lauf: Lauf, eps: float) -> Vierpunkt:
    """Vierpunktbedingung auf den Abständen der Läufe: ein Vierling ist verletzt, wenn die zwei größten Paarsummen um mehr als ε × (mittlere Astlänge des Laufs) + 10⁻⁹ auseinanderliegen."""
    res = lauf.res
    schwelle = eps * res.ellen + 1e-9
    v = verletzte_vierlinge(res.matrizen, schwelle)
    q = len(vierlinge(res.zelle.n))
    return Vierpunkt(res.zelle.n, res.R, v, q, int(v.sum()), q * res.R, int((v == 0).sum()), eps)


def analyse_kleinfall(s: Settings):
    from fractions import Fraction

    def f(x):
        return Fraction(round(x * 100), 100)

    return kleinfall(f(s.p3), f(s.q3), f(s.i3))


def analyse_fehlerrand(e: float, seed: int, tie_seed: int):
    return fehlerrand_lauf(e, LAEUFE_ZUFALLSBAUM, mix_seed(seed, 6, round(e * 1000)), mix_seed(tie_seed, 6, round(e * 1000)))


# ------------------------------------------------------------------------------------------------------------------------------- Tabellen (eingefroren)
def raster_stats():
    """[(Zelle, Stat)] des Rasters (30 Zellen) in der Reihenfolge von `phy_tabellen.zellen("raster")`; leer, wenn die Tabelle fehlt."""
    return [(r.zelle, statistik(r)) for r in T.lade().get("raster", [])]


def streuung_stats(kurve: str):
    """[(σ, Stat)] der gewählten eingefrorenen Kurve."""
    block = {C.K_LN: "astlaengen", C.K_RATE_EXAKT: "rate_exakt", C.K_RATE_JC: "rate_jc"}[kurve]
    return [(r.zelle.sigma, statistik(r)) for r in T.lade().get(block, [])]


def tabelle_zeile(z: Zelle, st: Stat) -> dict:
    return {
        "n": z.n, "Baum": "mit Uhr" if z.modell == M_UHR else "ohne Uhr", "Daten": {DATEN_EXAKT: "exakt", DATEN_GAUSS: f"Gauß {dz(z.tau, 1)}", DATEN_JC: f"{z.L} Positionen"}[z.daten],
        "Läufe": z.runs, "UPGMA": dz(st.acc_u, 3), "NJ": dz(st.acc_n, 3), "NJ − UPGMA": vz(st.diff) + f" (SE {dz(st.se_diff, 3)})",
        "Urteil": st.urteil, "falsche Splits UPGMA": prozent(st.falsch_u), "falsche Splits NJ": prozent(st.falsch_n),
    }


# ------------------------------------------------------------------------------------------------------------------------------- Verdikte
def _gesaettigt_satz(st: Stat) -> str:
    return f" Läufe mit mindestens einem gesättigten Paar (Anteil verschiedener Positionen auf 0,74 gekappt): {ganz(st.gesaettigt)}." if st.gesaettigt else ""


def verdict_rangfolge(z: Zelle, st: Stat):
    kopf = f"{z.beschreibung()}, {ganz(st.R)} Läufe:"
    zaehlung = f"beide richtig in {ganz(st.beide)}, nur UPGMA in {ganz(st.nur_u)}, nur NJ in {ganz(st.nur_n)}, keines in {ganz(st.keiner)} Läufen."
    zahlen = (f"UPGMA {dz(st.acc_u, 3)} (SE {dz(st.se_u, 3)}), NJ {dz(st.acc_n, 3)} (SE {dz(st.se_n, 3)}); Differenz NJ − UPGMA {vz(st.diff)} (SE {dz(st.se_diff, 3)}); {zaehlung}")
    u = st.urteil
    if u == "gleich":
        return "info", (f"{kopf} UPGMA und NJ sind in jedem Lauf gleich oft richtig (Genauigkeit {dz(st.acc_u, 3)}; {zaehlung}): hier kein Unterschied.")
    if u == "innerhalb der Streuung":
        return "info", (f"{kopf} {zahlen} Der Unterschied liegt innerhalb der Streuung ({dz(abs(st.z), 1)} SE, belegt erst ab 2 SE): mit mehr Läufen oder einem anderen Zufalls-Seed "
                        f"kann das Urteil kippen.{_gesaettigt_satz(st)}")
    vorn = "UPGMA" if u == "UPGMA vorn" else "NJ"
    return "success", (f"{kopf} {zahlen} {vorn} liegt vorn ({dz(abs(st.z), 1)} SE, belegt ab 2 SE). Das gilt für diese Zelle, nicht für jede Reglerstellung: "
                       f"die Zählung über das Raster steht unten.{_gesaettigt_satz(st)}")


def anteil_hoechstens(hist: list, k: int) -> float:
    """Anteil der Läufe mit höchstens k fehlenden Splits."""
    return sum(hist[: k + 1]) / sum(hist)


def verfehlte_baeume(res) -> dict:
    """Nur die Läufe ohne wahre Topologie (Läufe mit mindestens einem fehlenden Split): Zahl, mittlerer Anteil falscher Splits und Anteil mit nur einem fehlenden Split, je Verfahren.

    Der Mittelwert über alle Läufe (`Stat.falsch_u`) enthält auch die richtig geschätzten Bäume und beschreibt deshalb nicht „einen verfehlten Baum“."""
    nz = res.zelle.n - 3
    out = {}
    for name, hist, m in (("u", res.hist_u, res.m_u), ("n", res.hist_n, res.m_n)):
        verf = res.R - hist[0]
        out[name] = {"anzahl": verf, "falsch": m / (verf * nz) if verf else 0.0, "eins": hist[1] / verf if verf else 0.0}
    return out


def verdict_rf(z: Zelle, st: Stat, res):
    kopf = f"{z.beschreibung()}, {ganz(st.R)} Läufe:"
    nz = z.n - 3
    if st.m_u == 0 and st.m_n == 0:
        return "info", f"{kopf} Beide Verfahren finden in jedem Lauf alle {nz} Splits (0 falsche Splits); ein gleichverteilter Zufallsbaum hätte im Mittel {prozent(st.falsch_zufall)} falsche Splits (Formel)."
    h1u, h1n = anteil_hoechstens(res.hist_u, 1), anteil_hoechstens(res.hist_n, 1)
    vf = verfehlte_baeume(res)
    verfehlt = ""
    if vf["u"]["anzahl"] and vf["n"]["anzahl"]:
        verfehlt = (f" Nur über die verfehlten Bäume gemittelt ({ganz(vf['u']['anzahl'])} bei UPGMA, {ganz(vf['n']['anzahl'])} bei NJ) sind es {prozent(vf['u']['falsch'])} bzw. {prozent(vf['n']['falsch'])} "
                    f"der Splits; bei {prozent(vf['u']['eins'], 0)} bzw. {prozent(vf['n']['eins'], 0)} der verfehlten Bäume ist nur ein Split falsch.")
    return "info", (
        f"{kopf} Genauigkeit UPGMA {dz(st.acc_u, 3)}, NJ {dz(st.acc_n, 3)} (Anteil der Läufe mit genau der wahren Topologie). Im Mittel sind aber nur {prozent(st.falsch_u)} (SE {prozent(st.se_falsch_u)}) "
        f"bzw. {prozent(st.falsch_n)} (SE {prozent(st.se_falsch_n)}) der {nz} Splits falsch (je Lauf fehlen im Mittel {dz(st.m_u)} bzw. {dz(st.m_n)}); in {prozent(h1u, 0)} (UPGMA) bzw. {prozent(h1n, 0)} (NJ) "
        f"der Läufe fehlt höchstens ein Split.{verfehlt} Ein gleichverteilter Zufallsbaum hätte im Mittel {prozent(st.falsch_zufall)} falsche Splits (Formel, exakt)."
    )


def verdict_vierpunkt(z: Zelle, v: Vierpunkt):
    tol = "" if v.eps == 0 else f" bei einer Toleranz von {dz(v.eps, 2)} × mittlere Astlänge"
    kopf = f"{z.beschreibung()}, {ganz(v.runs)} Läufe, {ganz(v.je_lauf_gesamt)} Vierlinge je Lauf:"
    if v.verletzt == 0:
        return "info", f"{kopf} keiner von {ganz(v.gesamt)} Vierlingen verletzt die Vierpunktbedingung{tol}; in allen {ganz(v.runs)} Läufen erfüllen die Abstände sie."
    anteil = v.verletzt / v.gesamt
    text = f"{kopf} {ganz(v.verletzt)} von {ganz(v.gesamt)} Vierlingen ({prozent(anteil)}) verletzen die Vierpunktbedingung{tol}; alle Vierlinge erfüllt in {ganz(v.alle_erfuellt)} von {ganz(v.runs)} Läufen."
    if v.eps == 0 and z.daten != DATEN_EXAKT:
        text += (f" Ohne Toleranz erkennt der Test Baumdaten nur bei exakten Abständen: hier gelten {ganz(v.alle_erfuellt)} von {ganz(v.runs)} Läufen als Baumdaten, obwohl alle aus einem Baum stammen.")
    return "info", text


def verdict_kleinfall(k):
    p, q, i = float(k.p), float(k.q), float(k.i)
    rel = f"|p − q| = {dz(abs(p - q))} gegen i = {dz(i)}"
    erster = " oder ".join(paarname(x) for x in k.upgma_kandidaten)
    nj_erster = " oder ".join(paarname(x) for x in k.nj_kandidaten)
    qmin = min(k.nj_Q.values())
    nj_text = f"NJ (kleinster Q-Wert {dz(float(qmin))} bei {nj_erster}) findet AB|CD" if k.nj_ausgaenge == {True} else "NJ liegt falsch"
    if k.upgma_status == "falsch":
        return "warning", f"{rel}: |p − q| > i, UPGMA verbindet zuerst {erster} (kleinster Abstand {dz(float(k.upgma_kleinster))}) und liegt falsch; {nj_text}."
    if k.upgma_status == "richtig":
        return "success", f"{rel}: |p − q| < i, UPGMA verbindet zuerst {erster} (kleinster Abstand {dz(float(k.upgma_kleinster))}) und liegt richtig; {nj_text}. Hier gibt es keinen Unterschied."
    return "info", f"{rel}: |p − q| = i, Gleichstand zwischen {erster}: je nach Los liegt UPGMA richtig oder falsch; {nj_text}."


def verdict_raster(zeilen):
    """Zählung über alle 30 Zellen des eingefrorenen Rasters; `zeilen` = [(Zelle, Stat)]."""
    if not zeilen:
        return "warning", "Die eingefrorene Tabelle fehlt."

    def zaehle(modell, n=None):
        zs = [(z, st) for z, st in zeilen if z.modell == modell and z.daten != DATEN_EXAKT and (n is None or z.n == n)]
        return len(zs), sum(st.urteil == "UPGMA vorn" for _, st in zs), sum(st.urteil == "innerhalb der Streuung" for _, st in zs), sum(st.urteil == "NJ vorn" for _, st in zs)

    nu, uu, iu, ju = zaehle(M_UHR)
    nu24, uu24, iu24, ju24 = zaehle(M_UHR, 24)
    ne, ue, ie, je = zaehle(M_EXP)
    ex_uhr = [(z, st) for z, st in zeilen if z.modell == M_UHR and z.daten == DATEN_EXAKT]
    ex_exp = [(z, st) for z, st in zeilen if z.modell == M_EXP and z.daten == DATEN_EXAKT]
    return "info", (
        f"Zählung über das eingefrorene Raster (n = 6, 12, 24; Gauß 0,1 und 0,3, 1000 und 200 Positionen; je 600 Läufe, bei n = 24 je 400). Mit Uhr und Rauschen: von {nu} Zellen liegt UPGMA in {uu} belegt vorn, "
        f"in {iu} innerhalb der Streuung, in {ju} liegt NJ vorn; bei n = 24 sind es von {nu24} Zellen {uu24} UPGMA vorn, {iu24} innerhalb der Streuung, {ju24} NJ vorn. "
        f"Ohne Uhr und mit Rauschen: von {ne} Zellen liegt NJ in {je} belegt vorn, UPGMA in {ue}, {ie} innerhalb der Streuung. "
        f"Mit exakten Abständen: mit Uhr sind beide in {sum(st.urteil == 'gleich' for _, st in ex_uhr)} von {len(ex_uhr)} Zellen gleich oft richtig, ohne Uhr liegt NJ in "
        f"{sum(st.urteil == 'NJ vorn' for _, st in ex_exp)} von {len(ex_exp)} Zellen belegt vorn."
    )


def n24_hinweis(zeilen) -> str:
    """Wie die vier verrauschten Uhr-Zellen mit n = 24 ausgehen, mit ihren z-Werten (ehrlich: knapp über 2 SE kann Zufall sein)."""
    zs = [(z, st) for z, st in zeilen if z.n == 24 and z.modell == M_UHR and z.daten != DATEN_EXAKT]
    if not zs:
        return ""
    belegt = [st for _, st in zs if st.urteil == "UPGMA vorn"]
    innerhalb = [st for _, st in zs if st.urteil == "innerhalb der Streuung"]
    nj = [st for _, st in zs if st.urteil == "NJ vorn"]
    teile = []
    if belegt:
        teile.append(f"{len(belegt)} sind „UPGMA vorn“ ({', '.join(dz(abs(st.z), 1) for st in belegt)} SE, also nur knapp über der Schwelle 2)")
    if innerhalb:
        teile.append(f"{len(innerhalb)} liegen innerhalb der Streuung ({', '.join(dz(abs(st.z), 1) for st in innerhalb)} SE)")
    if nj:
        teile.append(f"{len(nj)} sind „NJ vorn“")
    return (f"Bei n = 24 (je {ganz(zs[0][1].R)} Läufe) gehen die {len(zs)} verrauschten Uhr-Zellen so aus: " + "; ".join(teile) + ". Bei so vielen Zellen kann eine knapp über 2 SE liegende Zelle Zufall sein, "
            "und das Urteil einer einzelnen Zelle kann mit einem anderen Zufalls-Seed kippen; die Zählung über das ganze Raster zeigt, wie oft sich dasselbe Muster wiederholt, und gilt wie jede Zelle nur für diese Einstellungen.")


def verdict_streuung(kurve: str, punkte):
    if not punkte:
        return "warning", "Die eingefrorene Tabelle fehlt."
    erste_nj = next((s for s, st in punkte if st.urteil == "NJ vorn"), None)
    u_liste = ", ".join(f"σ = {dz(s, 2)}: {dz(st.acc_u, 3)}" for s, st in punkte)
    lo, hi = min(st.acc_n for _, st in punkte), max(st.acc_n for _, st in punkte)
    n_liste = f"NJ {dz(lo, 3)} in allen Zellen" if lo == hi else f"NJ {dz(lo, 3)} bis {dz(hi, 3)}"
    daten = "Sequenzen mit 1000 Positionen" if kurve == C.K_RATE_JC else "exakte Abstände"
    R = punkte[0][1].R
    if kurve == C.K_LN:
        modell = f"n = 12, ohne Uhr (gleichverteilte Topologie, Astlängen lognormal mit Streuung σ; σ = 0: alle Äste gleich lang), {daten}, je {ganz(R)} Läufe"
        folge = " (alle Äste gleich lang bei σ = 0)"
    else:
        modell = f"n = 12, Uhr-Bäume (Kingman) mit zufälligem Ratenfaktor je Ast (Streuung σ), {daten}, je {ganz(R)} Läufe"
        folge = ""
    nj_sigmas = [s for s, st in punkte if st.urteil == "NJ vorn"]
    bis_ende = erste_nj is not None and nj_sigmas == [s for s, _ in punkte if s >= erste_nj]
    u_sigmas = [s for s, st in punkte if st.urteil == "UPGMA vorn"]
    if erste_nj is None:
        nj_satz = "NJ liegt in keiner Zelle belegt vorn"
    elif bis_ende:
        nj_satz = f"NJ liegt belegt vorn ab σ = {dz(erste_nj, 2)}"
    else:
        nj_satz = "NJ liegt belegt vorn bei σ = " + ", ".join(dz(s, 2) for s in nj_sigmas)
    if u_sigmas:
        nj_satz += "; UPGMA liegt belegt vorn bei σ = " + ", ".join(dz(s, 2) for s in u_sigmas)
    return "info", f"{modell}: Genauigkeit von UPGMA {u_liste}{folge}; {n_liste}; {nj_satz}."


def verdict_fehlerrand(e: float, f, vier=None):
    R = f.runs
    se = se_anteil(f.falsch, R)
    grenze = "unter" if e < C.ATTESON_GRENZE else ("genau auf" if e == C.ATTESON_GRENZE else "über")
    kopf = (f"Fehler ±{dz(e, 2)} × kürzester Ast ({grenze} der Grenze 0,5 der Literatur), n = {N_ZUFALLSBAUM}, {ganz(R)} Zufallsbäume (gleichverteilte Topologie, Äste Exp), Vorzeichen zufällig je Paar:")
    return "info", f"{kopf} NJ liegt in {ganz(f.falsch)} von {ganz(R)} Läufen falsch (Anteil {dz(f.falsch / R, 3)}, SE {dz(se, 3)}). Das ist ein Zufallsfehler, kein gezielter Gegner; der gezielte Vier-Arten-Fall steht in der Tabelle darunter."


FEHLER_GITTER = (0.1, 0.25, 0.4, 0.45, 0.55, 0.7, 0.85, 1.0, 1.25, 1.5)


def bruch_text(e) -> str:
    """Bruch als „2/5“ (ganze Zahlen ohne Nenner)."""
    return str(e.numerator) if e.denominator == 1 else f"{e.numerator}/{e.denominator}"


def fehlerrand_hinweis() -> str:
    return ("Die Grenze 0,5 ist eine Aussage aus der Literatur (Lesestufe K, Zusammenfassung gelesen); die Demo beweist sie nicht. Sie prüft sie an zwei Stellen: gezielt im Vier-Arten-Fall, dort kippt NJ genau bei e = 1/2 (Gleichstand), "
            f"und an {ganz(LAEUFE_ZUFALLSBAUM)} Zufallsbäumen mit {N_ZUFALLSBAUM} Arten je Fehlerstufe. Die Zufallsfehler haben zufälliges Vorzeichen und sind deshalb meist weniger schädlich als der gezielte Fehler; "
            "wie groß der Abstand ist, zeigt die Kurve nur für diese Bäume (gleichverteilte Topologie, Äste Exp, n = 8).")


def vier_arten_zeilen():
    """Der gezielte Fall: [(e, Ausgang)] für e = 2/5, 49/100, 1/2, 51/100, 3/5 (innere Kante i = 1, also i/2 = 1/2)."""
    zeilen = []
    for e in RAND_E:
        _, ausgaenge = vier_arten_rand(e)
        text = "richtig" if ausgaenge == {True} else ("falsch" if ausgaenge == {False} else "Gleichstand")
        zeilen.append((e, text))
    return zeilen


# ------------------------------------------------------------------------------------------------------------------------------- Kernbotschaft
def kernbotschaft() -> str:
    """Die Kernbotschaft mit Zahlen aus der eingefrorenen Tabelle (leerer Text, wenn sie fehlt)."""
    rs = raster_stats()
    if not rs:
        return ""

    def zelle(n, modell, daten, tau=None, L=None):
        for z, st in rs:
            if z.n == n and z.modell == modell and z.daten == daten and (tau is None or z.tau == tau) and (L is None or z.L == L):
                return st
        raise KeyError((n, modell, daten, tau, L))

    uhr = [(z, st) for z, st in rs if z.modell == M_UHR and z.daten != DATEN_EXAKT]
    n_uhr_vorn = sum(st.urteil == "UPGMA vorn" for _, st in uhr)
    n_nj_vorn = sum(st.urteil == "NJ vorn" for _, st in uhr)
    jc12 = zelle(12, M_UHR, DATEN_JC, L=1000)
    ex12 = zelle(12, M_EXP, DATEN_EXAKT)
    vf = verfehlte_baeume(T.finde("raster", n=12, modell=M_UHR, daten=DATEN_JC, L=1000))
    return (
        f"Bei Kingman-Bäumen, in denen alle Äste gleich schnell wachsen (Uhr), mit dem festen mittleren Blattabstand 0,6 und verrauschten Abständen findet das einfachere UPGMA den Baum nicht schlechter als Neighbor-Joining (NJ): "
        f"bei 12 Arten und 1000 Positionen {dz(jc12.acc_u, 2)} gegen {dz(jc12.acc_n, 2)} richtig; in {n_uhr_vorn} von {len(uhr)} verrauschten Uhr-Zellen liegt UPGMA belegt vorn, in {len(uhr) - n_uhr_vorn - n_nj_vorn} liegt der Unterschied innerhalb der Streuung, in {n_nj_vorn} liegt NJ belegt vorn. "
        f"Fehlt die Uhr, gewinnt NJ klar (12 Arten, exakte Abstände: {dz(ex12.acc_n, 2)} gegen {dz(ex12.acc_u, 2)}). "
        f"Und ein verfehlter Baum liegt meist nah an der Wahrheit: bei 12 Arten mit Uhr und 1000 Positionen ist bei {prozent(vf['u']['eins'], 0)} (UPGMA) bzw. {prozent(vf['n']['eins'], 0)} (NJ) der verfehlten Bäume nur ein Split falsch "
        f"(im Mittel {prozent(vf['u']['falsch'])} bzw. {prozent(vf['n']['falsch'])} der Splits der verfehlten Bäume; über alle Läufe {prozent(jc12.falsch_u)} bzw. {prozent(jc12.falsch_n)}), "
        f"bei einem Zufallsbaum {prozent(jc12.falsch_zufall)}. Das gilt nur für diese beiden Verfahren, erfundene Bäume mit höchstens 24 Arten, Sequenzen ohne Ratenunterschiede zwischen den Positionen und den festen mittleren Abstand 0,6."
    )


def grenzen_tabelle() -> str:
    """Markdown-Tabelle „Wo die Annahmen enden“; jede Zahl kommt aus der eingefrorenen Tabelle (leer, wenn sie fehlt)."""
    if not raster_stats():
        return ""
    ohne = T.finde("raster", n=12, modell=M_EXP, daten=DATEN_EXAKT)
    mit_s = T.finde("raster", n=12, modell=M_UHR, daten=DATEN_JC, L=200)
    mit_l = T.finde("raster", n=12, modell=M_UHR, daten=DATEN_JC, L=1000)
    n24 = T.finde("raster", n=24, modell=M_UHR, daten=DATEN_JC, L=1000)
    n24_ohne = T.finde("raster", n=24, modell=M_EXP, daten=DATEN_JC, L=200)
    rate = T.finde("rate_exakt", sigma=0.6)
    rate0 = T.finde("rate_exakt", sigma=0.0)
    so, sm_s, sm_l, s24, s24o, sr, sr0 = (statistik(r) for r in (ohne, mit_s, mit_l, n24, n24_ohne, rate, rate0))
    so6 = statistik(T.finde("raster", n=6, modell=M_EXP, daten=DATEN_EXAKT))
    so24 = statistik(T.finde("raster", n=24, modell=M_EXP, daten=DATEN_EXAKT))
    ohne_uhr_verrauscht = [st for z, st in raster_stats() if z.modell == M_EXP and z.daten != DATEN_EXAKT]
    nj_vorn = sum(st.urteil == "NJ vorn" for st in ohne_uhr_verrauscht)
    return (
        "| Annahme | Was passiert, wenn sie verletzt ist | Gemessen oder geprüft |\n|---|---|---|\n"
        f"| **UPGMA braucht eine Uhr** (alle Äste wachsen gleich schnell). | Ohne Uhr findet UPGMA den Baum bei 12 Arten fast nie, auch mit exakten Abständen: {dz(so.acc_u, 3)} gegen {dz(so.acc_n, 3)} für NJ ({ganz(so.R)} Läufe); bei 6 Arten {dz(so6.acc_u, 3)}, bei 24 Arten {dz(so24.acc_u, 3)}. "
        f"Schon eine Ratenstreuung von 0,6 auf Uhr-Bäumen senkt UPGMA bei exakten Abständen von {dz(sr0.acc_u, 3)} auf {dz(sr.acc_u, 3)}. | Experiment 1 und 5, eingefrorene Tabelle. |\n"
        f"| **„NJ ist die bessere Methode.“** Das gilt ohne Uhr; mit Uhr, Rauschen, Kingman-Bäumen und dem festen mittleren Blattabstand 0,6 nicht. | Mit Uhr und Rauschen liegt UPGMA bei 12 Arten und 1000 Positionen bei {dz(sm_l.acc_u, 3)}, NJ bei {dz(sm_l.acc_n, 3)} ({ganz(sm_l.R)} Läufe, "
        f"{dz(abs(sm_l.z), 1)} SE); bei 200 Positionen {dz(sm_s.acc_u, 3)} gegen {dz(sm_s.acc_n, 3)}. Gegenfall: ohne Uhr liegt NJ in {nj_vorn} von {len(ohne_uhr_verrauscht)} verrauschten Zellen des Rasters belegt vorn. "
        "Bei anderem mittleren Abstand ist die Rangfolge der Sequenzdaten nicht in der Tabelle gemessen (siehe README, Ehrliche Grenzen). | Experiment 1 und 5. |\n"
        f"| **Die Zahl der Arten bleibt klein.** Live bis 12 Arten, eingefroren bis 24. | Bei 24 Arten und 1000 Positionen finden beide den Baum seltener (UPGMA {dz(s24.acc_u, 3)}, NJ {dz(s24.acc_n, 3)}, {ganz(s24.R)} Läufe); "
        f"bei 200 Positionen ohne Uhr liegt NJ bei {dz(s24o.acc_n, 3)}. Größere Bäume sind nicht gemessen. | Experiment 5. |\n"
        "| **Die Sequenzen folgen Jukes–Cantor** (gleiche Rate an allen Positionen, vier Zustände, keine Einfügungen oder Löschungen). | Echte Daten haben Ratenunterschiede zwischen Positionen und Einfügungen; was das ändert, ist nicht gemessen. | Nicht geprüft. |\n"
        "| **Nur zwei Verfahren.** Parsimonie (sparsamster Baum) und Maximum Likelihood sind nicht gebaut. | Über sie sagt die Demo nichts. Dass das beste Ergebnis einer Zielfunktion nicht der wahre Baum sein muss, zeigt schon hier die Genauigkeit unter 1: "
        "Optimum ist nicht notwendig Wahrheit (zur Zielfunktion von Dasgupta: Literatur, hier nicht nachgemessen). | Nicht gebaut. |\n"
        "| **Kingman-Bäume sind erfundene Stammbäume mit Uhr.** Die Bäume der Demo `galton-watson-demo` (Verzweigungsprozess, Wurzelbäume mit Kinderzahlen) sind ein anderes Modell. | "
        "Hier wird nur die Kingman-Koaleszenz benutzt; was bei anderen Baummodellen (z. B. Verzweigungsbäumen) gilt, ist nicht gemessen. | Verweis, nicht gemessen. |\n"
    )
