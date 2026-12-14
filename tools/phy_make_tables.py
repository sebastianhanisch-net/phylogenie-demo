"""Erzeugt die eingefrorenen Messtabellen `phy_eingefroren.json` (Messreihe 200395) oder prüft sie.

    python tools/phy_make_tables.py                  rechnet alle Blöcke (einige Minuten) und schreibt die Datei
    python tools/phy_make_tables.py --block raster   rechnet nur einen Block neu und ersetzt ihn in der Datei
    python tools/phy_make_tables.py --check          rechnet die kleinen Zellen neu und vergleicht die ganzen Zahlen mit der Datei
    python tools/phy_make_tables.py --check --toleranz 3   erlaubt je Zahl eine Abweichung von höchstens 3 (Plattformen mit anderer Rundung)

Die Zellen und ihre Zufalls-Seeds stehen in `phy_tabellen.zellen`; gespeichert sind nur ganze Zahlen (siehe `phy_tabellen.zu_dict`)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import phy_tabellen as T  # noqa: E402
from phy_messung import messe_zelle  # noqa: E402

ZAHLEN = ("beide", "nur_u", "nur_n", "keiner", "m_u", "m_n", "m2_u", "m2_n", "md", "md2", "gesaettigt")
LISTEN = ("hist_u", "hist_n")


def kleine_zellen():
    """Die Zellen, die `--check` neu rechnet (n = 6 des Rasters, einige n = 12 mit exakten Daten, Stützstellen der beiden Streuungsblöcke): (Block, Index)."""
    auswahl = []
    for i, z in enumerate(T.zellen("raster")):
        if z.n == 6 or (z.n == 12 and z.daten == "Exakte Abstände"):
            auswahl.append(("raster", i))
    for i in (0, 5):
        auswahl.append(("astlaengen", i))
        auswahl.append(("rate_exakt", i))
    return auswahl


def vergleiche(alt: dict, neu: dict, toleranz: int) -> list:
    fehler = []
    for k in ZAHLEN:
        if abs(alt[k] - neu[k]) > toleranz:
            fehler.append(f"{k}: Datei {alt[k]}, neu {neu[k]}")
    for k in LISTEN:
        if len(alt[k]) != len(neu[k]) or any(abs(a - b) > toleranz for a, b in zip(alt[k], neu[k])):
            fehler.append(f"{k}: Datei {alt[k]}, neu {neu[k]}")
    return fehler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--block", choices=T.BLOECKE)
    ap.add_argument("--toleranz", type=int, default=0)
    args = ap.parse_args()
    if args.check:
        roh = json.loads(T.DATEI.read_text(encoding="utf-8"))
        gesamt = abweichungen = 0
        for block, i in kleine_zellen():
            z = T.zellen(block)[i]
            alt = roh[block][i]
            if (alt["n"], alt["modell"], alt["daten"], alt["seed"], alt["runs"]) != (z.n, z.modell, z.daten, z.seed, z.runs):
                print(f"FEHLER: {block}[{i}] gehört nicht zu der Zelle, die der Erzeuger festlegt")
                abweichungen += 1
                continue
            fehler = vergleiche(alt, T.zu_dict(messe_zelle(z)), args.toleranz)
            gesamt += 1
            if fehler:
                abweichungen += 1
                print(f"ABWEICHUNG {block}[{i}] ({z.beschreibung()}): " + "; ".join(fehler))
        print(f"GESAMT: {gesamt} Zellen neu gerechnet, {abweichungen} mit Abweichung")
        return 1 if abweichungen else 0
    roh = json.loads(T.DATEI.read_text(encoding="utf-8")) if T.DATEI.is_file() else {}
    bloecke = [args.block] if args.block else list(T.BLOECKE)
    for block in bloecke:
        t0 = time.time()
        liste = []
        for i, z in enumerate(T.zellen(block)):
            liste.append(T.zu_dict(messe_zelle(z)))
            print(f"{block} {i + 1}/{len(T.zellen(block))}: {z.beschreibung()} ({z.runs} Läufe) [{time.time() - t0:.0f} s]", flush=True)
        roh[block] = liste
        T.DATEI.write_text(json.dumps(roh, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print("fertig:", T.DATEI)
    return 0


if __name__ == "__main__":
    sys.exit(main())
