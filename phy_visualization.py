"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Bäume sind Plotly-Graphen: senkrecht der Abstand von der Wurzel (nach unten wachsend), waagerecht die Reihenfolge der Blätter. Bei Baumschätzungen ohne Wurzel (NJ) hängt der Baum am Blatt A."""

import plotly.graph_objects as go

import phy_constants as C
from phy_masse import norm_split

ARTEN = "ABCDEFGHIJKLMNOPQRSTUVWX"
GRUEN, ROT, GRAU = "#2F6B65", "#c0392b", "rgba(150,150,150,0.8)"


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def richte(kanten, wurzel):
    """Ungerichtete Kanten (a, b, Länge) als gerichtete (Eltern, Kind, Länge) von `wurzel` aus."""
    adj = {}
    for a, b, laenge in kanten:
        adj.setdefault(a, []).append((b, laenge))
        adj.setdefault(b, []).append((a, laenge))
    gerichtet = []
    gesehen = {wurzel}
    stapel = [wurzel]
    while stapel:
        u = stapel.pop()
        for w, laenge in adj.get(u, []):
            if w not in gesehen:
                gesehen.add(w)
                gerichtet.append((u, w, laenge))
                stapel.append(w)
    return gerichtet


def layout_baum(kanten, wurzel, n):
    """Positionen und Blattmengen: x = Reihenfolge der Blätter (innere Knoten: Mitte der Kinder), y = −Abstand von der Wurzel (negative Längen zählen als 0).

    Gibt (x, y, kinder, maske) mit Wörterbüchern je Knoten; maske[v] = Bitmaske der Blätter unter v."""
    kinder = {}
    laenge_zu = {}
    for p, c, laenge in kanten:
        kinder.setdefault(p, []).append(c)
        laenge_zu[c] = max(laenge, 0.0)
    x, y, maske = {}, {wurzel: 0.0}, {}
    zaehler = [0]
    stapel = [(wurzel, False)]
    while stapel:
        v, fertig = stapel.pop()
        if fertig:
            x[v] = sum(x[c] for c in kinder[v]) / len(kinder[v])
            maske[v] = (1 << v if v < n else 0) | sum(maske[c] for c in kinder[v])
            continue
        if v not in kinder:
            x[v] = float(zaehler[0])
            zaehler[0] += 1
            maske[v] = 1 << v if v < n else 0
            continue
        stapel.append((v, True))
        for c in reversed(kinder[v]):
            y[c] = y[v] - laenge_zu[c]
            stapel.append((c, False))
    return x, y, kinder, maske


def build_baum(kanten, wurzel, n, wahr=None, titel="", hoehe=300):
    """Ein Baum als Plotly-Graph. Mit `wahr` (Menge der wahren Splits): innere Kanten, deren Split im wahren Baum vorkommt, grün, sonst rot; Äste grau."""
    x, y, kinder, maske = layout_baum(kanten, wurzel, n)
    fig = go.Figure()
    gruppen = {"ast": ([], []), "richtig": ([], []), "falsch": ([], [])}
    for p, c, _ in kanten:
        art = "ast"
        s = norm_split(maske[c], n) if c in kinder else None
        if s is not None:
            art = "richtig" if (wahr is None or s in wahr) else "falsch"
        gx, gy = gruppen[art]
        gx += [x[p], x[c], None]
        gy += [y[p], y[c], None]
    for art, farbe, name in (("ast", GRAU, "Äste"), ("richtig", GRUEN, "innere Kanten, Split im wahren Baum" if wahr is not None else "innere Kanten"), ("falsch", ROT, "innere Kanten, Split nicht im wahren Baum")):
        gx, gy = gruppen[art]
        if gx:
            fig.add_trace(go.Scatter(x=gx, y=gy, mode="lines", line=dict(color=farbe, width=3 if art != "ast" else 2), name=name, hoverinfo="skip"))
    blaetter = sorted((v for v in x if v < n), key=lambda v: x[v])
    fig.add_trace(go.Scatter(x=[x[v] for v in blaetter], y=[y[v] for v in blaetter], mode="markers+text", text=[ARTEN[v] for v in blaetter], textposition="bottom center",
                             marker=dict(size=9, color=C.COLOR_WAHR), showlegend=False, hovertemplate="Art %{text}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(title_text="Abstand von der Wurzel", showticklabels=False, zeroline=False)
    fig.update_layout(title=dict(text=titel, x=0.5, font=dict(size=14)))
    return _base(fig, height=hoehe)


def build_genauigkeit(st):
    """Genauigkeit beider Verfahren mit ±1 Standardfehler."""
    fig = go.Figure(go.Bar(x=["UPGMA", "Neighbor-Joining"], y=[st.acc_u, st.acc_n], marker_color=[C.COLOR_UPGMA, C.COLOR_NJ], error_y=dict(type="data", array=[st.se_u, st.se_n], visible=True),
                           text=[f"{st.acc_u:.3f}".replace(".", ","), f"{st.acc_n:.3f}".replace(".", ",")], textposition="outside", hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.update_yaxes(title_text="Anteil Läufe mit genau dem wahren Baum", range=[0, 1.12])
    return _base(fig, height=300)


def build_paarung(st):
    """Die vier Klassen je Lauf: beide richtig, nur UPGMA, nur NJ, keiner (Zahlen der Läufe)."""
    namen = ["beide richtig", "nur UPGMA richtig", "nur NJ richtig", "keiner richtig"]
    werte = [st.beide, st.nur_u, st.nur_n, st.keiner]
    fig = go.Figure(go.Bar(y=namen[::-1], x=werte[::-1], orientation="h", marker_color=[GRAU, C.COLOR_NJ, C.COLOR_UPGMA, GRUEN],
                           text=[str(w) for w in werte[::-1]], textposition="outside", hovertemplate="%{y}: %{x} Läufe<extra></extra>"))
    fig.update_xaxes(title_text=f"Zahl der Läufe (von {st.R})", range=[0, max(werte) * 1.15 + 1])
    return _base(fig, height=260)


def build_rf(res):
    """Verteilung der fehlenden Splits je Lauf (0 = Baum richtig): gruppierte Balken, Anteile."""
    ks = [str(k) for k in range(len(res.hist_u))]
    R = res.R
    fig = go.Figure()
    fig.add_trace(go.Bar(x=ks, y=[h / R for h in res.hist_u], name="UPGMA", marker_color=C.COLOR_UPGMA, hovertemplate="%{x} fehlende Splits: %{y:.3f}<extra>UPGMA</extra>"))
    fig.add_trace(go.Bar(x=ks, y=[h / R for h in res.hist_n], name="Neighbor-Joining", marker_color=C.COLOR_NJ, hovertemplate="%{x} fehlende Splits: %{y:.3f}<extra>NJ</extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="fehlende Splits je Lauf (0 = Baum richtig)", type="category")
    fig.update_yaxes(title_text="Anteil der Läufe")
    return _base(fig, height=300)


def build_vierpunkt(je_lauf, runs):
    """Zahl der verletzten Vierlinge je Lauf als Histogramm (Läufe mit 0 verletzten sind der erste Balken)."""
    fig = go.Figure(go.Histogram(x=[int(v) for v in je_lauf], marker_color=C.COLOR_WAHR, hovertemplate="%{x} verletzte Vierlinge: %{y} Läufe<extra></extra>"))
    fig.update_xaxes(title_text="verletzte Vierlinge je Lauf")
    fig.update_yaxes(title_text=f"Zahl der Läufe (von {runs})")
    return _base(fig, height=300)


def build_kleinfall(k):
    """Die sechs Abstände der vier Arten; grün: Paare des wahren Baums (AB, CD), orange: kleinster Abstand (erstes Paar von UPGMA)."""
    from phy_kleinfall import paarname

    paare = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
    kleinster = set(k.upgma_kandidaten)
    farben = [C.COLOR_UPGMA if p in kleinster else (GRUEN if p in ((0, 1), (2, 3)) else GRAU) for p in paare]
    fig = go.Figure(go.Bar(x=[paarname(p) for p in paare], y=[float(k.D[a][b]) for a, b in paare], marker_color=farben,
                           text=[f"{float(k.D[a][b]):.2f}".replace(".", ",") for a, b in paare], textposition="outside", hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.update_xaxes(type="category")
    fig.update_yaxes(title_text="Abstand", rangemode="tozero")
    return _base(fig, height=280)


def build_kurve(punkte, xtitel):
    """Genauigkeit beider Verfahren gegen σ (eingefroren), mit ±1 Standardfehler; `punkte` = [(σ, Stat)]."""
    xs = [s for s, _ in punkte]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[st.acc_u for _, st in punkte], mode="lines+markers", name="UPGMA", line=dict(color=C.COLOR_UPGMA, width=3),
                             error_y=dict(type="data", array=[st.se_u for _, st in punkte], visible=True), hovertemplate="σ = %{x}: %{y:.3f}<extra>UPGMA</extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[st.acc_n for _, st in punkte], mode="lines+markers", name="Neighbor-Joining", line=dict(color=C.COLOR_NJ, width=3),
                             error_y=dict(type="data", array=[st.se_n for _, st in punkte], visible=True), hovertemplate="σ = %{x}: %{y:.3f}<extra>NJ</extra>"))
    fig.update_xaxes(title_text=xtitel)
    fig.update_yaxes(title_text="Anteil Läufe mit genau dem wahren Baum", range=[0, 1.05])
    return _base(fig)


def build_raster(zeilen, modell):
    """Genauigkeit je Zelle des Rasters (nur ein Baummodell): gruppierte Balken über n und Daten; `zeilen` = [(Zelle, Stat)]."""
    z = [(zl, st) for zl, st in zeilen if zl.modell == modell]
    from phy_daten import DATEN_EXAKT, DATEN_GAUSS

    def name(zl):
        d = "exakt" if zl.daten == DATEN_EXAKT else (f"Gauß {str(zl.tau).replace('.', ',')}" if zl.daten == DATEN_GAUSS else f"{zl.L} Pos.")
        return f"n={zl.n}, {d}"

    namen = [name(zl) for zl, _ in z]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen, y=[st.acc_u for _, st in z], name="UPGMA", marker_color=C.COLOR_UPGMA, error_y=dict(type="data", array=[st.se_u for _, st in z], visible=True)))
    fig.add_trace(go.Bar(x=namen, y=[st.acc_n for _, st in z], name="Neighbor-Joining", marker_color=C.COLOR_NJ, error_y=dict(type="data", array=[st.se_n for _, st in z], visible=True)))
    fig.update_layout(barmode="group")
    fig.update_xaxes(type="category", tickangle=-45)
    fig.update_yaxes(title_text="Anteil Läufe mit genau dem wahren Baum", range=[0, 1.05])
    return _base(fig, height=380)


def build_fehlerrand(punkte, e_live=None):
    """Anteil der Zufallsbäume, in denen NJ bei Fehler e × kürzester Ast falsch liegt; senkrecht gestrichelt die Grenze 0,5 der Literatur. `punkte` = [(e, Fehlerrand)]."""
    punkte = sorted(punkte, key=lambda p: p[0])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[e for e, _ in punkte], y=[f.falsch / f.runs for _, f in punkte], mode="lines+markers", name="NJ falsch", line=dict(color=C.COLOR_NJ, width=3),
                             hovertemplate="e = %{x}: %{y:.3f}<extra></extra>"))
    fig.add_vline(x=C.ATTESON_GRENZE, line=dict(color=GRAU, dash="dash"), annotation_text="Grenze 0,5 der Literatur", annotation_position="top left")
    if e_live is not None:
        e, f = e_live
        fig.add_trace(go.Scatter(x=[e], y=[f.falsch / f.runs], mode="markers", name="Ihre Einstellung", marker=dict(symbol="star", size=14, color=ROT), hoverinfo="skip"))
    fig.update_xaxes(title_text="Fehler e (in Vielfachen des kürzesten Astes)")
    fig.update_yaxes(title_text="Anteil Zufallsbäume mit falscher Topologie", range=[0, 1.02])
    return _base(fig)
