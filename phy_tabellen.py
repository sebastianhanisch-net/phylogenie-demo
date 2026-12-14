"""Eingefrorene Messtabellen (`phy_eingefroren.json`): Zellen, die zu teuer für einen Klick sind.

Gespeichert sind nur ganze Zahlen je Zelle (Läufe, Summen, Verteilung der fehlenden Splits); Genauigkeit, Standardfehler, Differenz und z entstehen daraus
(`phy_statistik.statistik`). Erzeuger: `tools/phy_make_tables.py` (`--check` rechnet die kleinen Zellen neu). Die Zellen sind hier festgelegt, damit Erzeuger,
Prüfung und App dieselbe Liste benutzen. Messreihe der Tabellen 200395, die App benutzt eigene Zufalls-Seeds."""

import json
from pathlib import Path

from phy_baum import M_EXP, M_LN, M_RATE, M_UHR
from phy_daten import DATEN_EXAKT, DATEN_GAUSS, DATEN_JC
from phy_messung import Ergebnis, Zelle, mix_seed

DATEI = Path(__file__).resolve().parent / "phy_eingefroren.json"
REIHE = 200395

RASTER_N = (6, 12, 24)
RASTER_MODELLE = (M_UHR, M_EXP)
RASTER_DATEN = ((DATEN_EXAKT, 0.0, 0), (DATEN_GAUSS, 0.1, 0), (DATEN_GAUSS, 0.3, 0), (DATEN_JC, 0.0, 1000), (DATEN_JC, 0.0, 200))
LAEUFE = 600
LAEUFE_N24 = 400
SIGMA_ASTLAENGEN = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
SIGMA_RATE = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6)

BLOECKE = ("raster", "astlaengen", "rate_exakt", "rate_jc")


def _zelle(block: int, index: int, n, modell, sigma, daten, tau, L, runs) -> Zelle:
    return Zelle(n=n, modell=modell, sigma=sigma, daten=daten, tau=tau, L=L if L else 1000, runs=runs,
                 seed=mix_seed(REIHE, block, index, 1), tie_seed=mix_seed(REIHE, block, index, 2))


def zellen(block: str) -> list:
    """Die Zellen eines Blocks in fester Reihenfolge."""
    liste = []
    if block == "raster":
        for n in RASTER_N:
            for modell in RASTER_MODELLE:
                for daten, tau, L in RASTER_DATEN:
                    liste.append(_zelle(1, len(liste), n, modell, 0.0, daten, tau, L, LAEUFE_N24 if n == 24 else LAEUFE))
    elif block == "astlaengen":
        for s in SIGMA_ASTLAENGEN:
            liste.append(_zelle(2, len(liste), 12, M_LN, s, DATEN_EXAKT, 0.1, 1000, LAEUFE))
    elif block == "rate_exakt":
        for s in SIGMA_RATE:
            liste.append(_zelle(3, len(liste), 12, M_RATE, s, DATEN_EXAKT, 0.1, 1000, LAEUFE))
    elif block == "rate_jc":
        for s in SIGMA_RATE:
            liste.append(_zelle(4, len(liste), 12, M_RATE, s, DATEN_JC, 0.1, 1000, LAEUFE))
    else:
        raise KeyError(block)
    return liste


def zu_dict(res: Ergebnis) -> dict:
    z = res.zelle
    return {
        "n": z.n, "modell": z.modell, "sigma": z.sigma, "daten": z.daten, "tau": z.tau, "L": z.L, "runs": z.runs, "seed": z.seed, "tie_seed": z.tie_seed,
        "beide": res.beide, "nur_u": res.nur_u, "nur_n": res.nur_n, "keiner": res.keiner,
        "m_u": res.m_u, "m_n": res.m_n, "m2_u": res.m2_u, "m2_n": res.m2_n, "md": res.md, "md2": res.md2,
        "hist_u": res.hist_u, "hist_n": res.hist_n, "gesaettigt": res.gesaettigt,
    }


def aus_dict(d: dict) -> Ergebnis:
    z = Zelle(n=d["n"], modell=d["modell"], sigma=d["sigma"], daten=d["daten"], tau=d["tau"], L=d["L"], runs=d["runs"], seed=d["seed"], tie_seed=d["tie_seed"])
    return Ergebnis(zelle=z, beide=d["beide"], nur_u=d["nur_u"], nur_n=d["nur_n"], keiner=d["keiner"], m_u=d["m_u"], m_n=d["m_n"], m2_u=d["m2_u"], m2_n=d["m2_n"],
                    md=d["md"], md2=d["md2"], hist_u=list(d["hist_u"]), hist_n=list(d["hist_n"]), gesaettigt=d["gesaettigt"])


_CACHE = {}


def lade(datei: Path = DATEI) -> dict:
    """{Block: [Ergebnis, …]} in der Reihenfolge von `zellen(block)`; leeres Wörterbuch, wenn die Datei fehlt."""
    schluessel = str(datei)
    if schluessel not in _CACHE:
        if not Path(datei).is_file():
            _CACHE[schluessel] = {}
        else:
            roh = json.loads(Path(datei).read_text(encoding="utf-8"))
            _CACHE[schluessel] = {b: [aus_dict(d) for d in roh[b]] for b in BLOECKE if b in roh}
    return _CACHE[schluessel]


def finde(block: str, n=None, modell=None, daten=None, tau=None, L=None, sigma=None) -> Ergebnis:
    """Die Zelle eines Blocks mit den genannten Eigenschaften (genau eine)."""
    treffer = [r for r in lade().get(block, [])
               if (n is None or r.zelle.n == n) and (modell is None or r.zelle.modell == modell) and (daten is None or r.zelle.daten == daten)
               and (tau is None or r.zelle.tau == tau) and (L is None or r.zelle.L == L) and (sigma is None or r.zelle.sigma == sigma)]
    if len(treffer) != 1:
        raise KeyError(f"{block}: {len(treffer)} Treffer für n={n}, {modell}, {daten}, tau={tau}, L={L}, sigma={sigma}")
    return treffer[0]
