# Phylogenie: einen Baum aus Abständen schätzen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-phylogenie-demo.streamlit.app/)**

Interaktive Konzept-Demo zur **Baumschätzung aus Abständen** (englisch distance-based phylogeny), ein Stück der Linie „Bäume zählen“ von [Sebastian Hanisch](https://sebastianhanisch.net). Das Repository gehört zu `github.com/sebastianhanisch-net/phylogenie-demo`, die App-Adresse ist `sebastianhanisch-phylogenie-demo`. Die Demo zieht erfundene Bäume, macht aus ihnen Abstände (exakt, mit Gauß-Rauschen oder aus erfundenen Sequenzen) und lässt zwei Verfahren den Baum zurückschätzen: UPGMA (setzt eine molekulare Uhr voraus) und Neighbor-Joining (NJ, ohne Uhr). Sie prüft die Vierpunktbedingung, rechnet den kleinsten Fall mit vier Arten von Hand nach, misst, wie falsch ein falscher Baum ist, und zeigt, wie viel Fehler in den Abständen NJ verträgt. Andere Stücke der Linie (`baum-isomorphie-demo`, `galton-watson-demo`) sind nur genannt, nicht verlinkt. Alle Daten sind erfunden; die Demo gibt keine Beratung. Anwendungsbeispiel: eine erfundene Gruppe von Arten, deren Sequenzen im Rechner aus einem bekannten Baum erzeugt werden; welches Verfahren findet den Baum wieder?

## Kernfrage und Kernbotschaft

**Welches Verfahren findet den wahren Baum, und wie weit liegt es daneben, wenn nicht?** Antwort in einem Absatz (gemessen; Zählweise: ungewurzelte Bäume mit beschrifteten Blättern, „richtig“ = genau dieselbe Menge von Splits):

Bei Kingman-Bäumen, in denen alle Äste gleich schnell wachsen (Uhr), mit dem festen mittleren Blattabstand 0,6 und verrauschten Abständen findet UPGMA den Baum nicht schlechter als NJ: bei 12 Arten und 1000 Positionen 0,65 gegen 0,56 richtig; in 8 von 12 verrauschten Uhr-Zellen liegt UPGMA belegt vorn, in 4 liegt der Unterschied innerhalb der Streuung, in 0 liegt NJ belegt vorn. Fehlt die Uhr, gewinnt NJ klar (12 Arten, exakte Abstände: 1,00 gegen 0,01). Und ein verfehlter Baum liegt meist nah an der Wahrheit: bei 12 Arten mit Uhr und 1000 Positionen ist bei 80 % (UPGMA) bzw. 69 % (NJ) der verfehlten Bäume nur ein Split falsch (im Mittel 13,5 % bzw. 15,6 % der Splits der verfehlten Bäume; über alle Läufe 4,7 % bzw. 6,8 %), bei einem Zufallsbaum 97,7 %.

Was die Aussage **nicht** sagt: nichts über andere mittlere Abstände als 0,6 (siehe „Ehrliche Grenzen“), nichts über Parsimonie oder Maximum Likelihood (nicht gebaut), nichts über echte Sequenzen (Jukes–Cantor ohne Ratenunterschiede zwischen den Positionen, ohne Einfügungen und Löschungen), nichts über mehr als 24 Arten, und bei 24 Arten ist der Vorsprung von UPGMA in zwei von vier verrauschten Uhr-Zellen nur knapp über der Schwelle (siehe „Befunde und Korrekturen“).

## Modell

* **Erfundene Bäume.** *Mit Uhr:* Kingman-Koaleszenz (bei k Linien vergeht eine Exp-Zeit mit Mittel 2/(k(k−1)), dann verschmelzen zwei gleichverteilt gewählte Linien); alle Blätter sind gleich weit von der Wurzel. *Ohne Uhr:* gleichverteilte Topologie (jede der (2n−5)!! ungewurzelten binären Topologien auf beschrifteten Blättern gleich wahrscheinlich, erzeugt durch Einfügen des Blatts k in eine gleichverteilt gewählte Kante), Astlängen Exp(1) oder lognormal mit Streuung σ. *Mit Uhr und Ratenstreuung:* Kingman-Bäume, jeder Ast mit einem Faktor exp(σZ − σ²/2) (Mittel 1) multipliziert; die Uhr geht verloren, die Topologie bleibt Kingman-verteilt. Das Mittel aller Blattabstände ist immer auf 0,6 skaliert.
* **Abstände.** *Exakt:* die Baumabstände. *Gauß:* Rauschen mit Standardabweichung τ mal mittlere Astlänge (Gesamtlänge geteilt durch 2n − 3), nach unten auf 10⁻⁹ begrenzt. *Sequenzen:* vier Zustände an L Positionen, Jukes–Cantor (alle Positionen gleich schnell und unabhängig); der Abstand ist −¾ ln(1 − 4f/3) aus dem Anteil f verschiedener Positionen, ab f ≥ 0,74 wird f auf 0,74 gekappt (Sättigung, die betroffenen Läufe werden gezählt).
* **Verfahren.** UPGMA = Verbinden des Paars mit dem kleinsten Abstand, gewichtetes Mittel der Abstände (auf die Gruppengröße). NJ = Verbinden des Paars mit dem kleinsten Q = (r − 2)d − Sᵢ − Sⱼ. Bei Gleichstand entscheidet ein eigener Zufallsstrom (Zufalls-Seed für Gleichstände).
* **Zählweise.** n beschriftete Blätter (Arten), ungewurzelt, binär; ein Baum hat n − 3 Splits. Eine Schätzung ist **richtig**, wenn die Menge ihrer Splits gleich der des wahren Baums ist. **Falsche Splits (normiert)** = fehlende Splits ÷ (n − 3); bei zwei binären Bäumen ist der Robinson–Foulds-Abstand das Doppelte der fehlenden Splits. Der Vergleichswert „Zufallsbaum“ ist die exakte Erwartung für zwei unabhängige gleichverteilte Topologien (n = 6: 87,3 %, n = 12: 97,7 %, n = 24: 99,3 %).
* Die Formeln stehen vollständig im 📐-Expander der App.

## Methodik

Zufall: ein exakt festgelegter SplitMix64 (`phy_rng.py`, Kopie der Vorlage, per Hash geprüft) und seine blockweise Fassung `phy_block.py` (Kopie aus der Demo `galton-watson-demo` mit Ersetzung des Namenspräfix; der Test `tests/test_block.py` prüft den Hash des Originals und die Gleichheit mit der Vorlage auf mehr als 10.000 Werten). Die Erzeuger der Bäume (Kingman, Einfügen) sind eigene Umsetzungen; sie werden gegen Aufzählungen geprüft, nicht gegen eine Kopie (Aufzählung aller 2700 Verschmelzungsfolgen bei n = 6 und aller 105 Topologien). Jeder Zufalls-Seed einer Messung entsteht aus Messreihe, Abschnitt und Zelle (`mix_seed`); die Reihe der App und die der eingefrorenen Tabelle sind getrennt.

Kriterium (vor den Läufen festgelegt): je Zelle wird je Lauf geprüft, welches Verfahren den Baum richtig hat; die Differenz NJ − UPGMA der Genauigkeiten wird **gepaart je Baum** gebildet und ihr Standardfehler (SE) aus den Läufen mit Unterschied berechnet. **„Belegt“** heißt |Differenz| ≥ 2 SE; sonst steht „innerhalb der Streuung“, und ohne jeden Unterschied „gleich“. Stichproben werden als ganzzahlige Summen gehalten. Teure Zellen liegen eingefroren in `phy_eingefroren.json` (Erzeuger `tools/phy_make_tables.py`; `--check` rechnet die kleinen Zellen neu und vergleicht die ganzen Zahlen, im Test mit einem Band von 3 wegen der Plattform). Live gerechnet wird, was in wenigen Sekunden fertig ist: bis 12 Arten und 600 Läufe; n = 24 steht nur in der Tabelle.

## Befunde (gemessen, keine Behauptungen)

Jede Zahl steht in `tests/test_claims.py` nachgerechnet. Zähleinheit je Befund in der Zeile.

**Raster (eingefroren, Genauigkeit UPGMA / NJ).** Je 600 Läufe, bei n = 24 je 400; mittlerer Blattabstand überall fest 0,6. Zeichen hinter den Zahlen: `=` gleich in jedem Lauf, `U` UPGMA belegt vorn, `N` NJ belegt vorn, `~` innerhalb der Streuung (belegt ab 2 SE).

| n | Baum | exakt | Gauß 0,1 | Gauß 0,3 | 1000 Positionen | 200 Positionen |
|---|---|---|---|---|---|---|
| 6 | Uhr | 1,000 / 1,000 = | 0,875 / 0,872 ~ | 0,710 / 0,640 U | 0,918 / 0,855 U | 0,810 / 0,692 U |
| 6 | ohne Uhr | 0,282 / 1,000 N | 0,267 / 0,890 N | 0,227 / 0,697 N | 0,288 / 0,865 N | 0,267 / 0,710 N |
| 12 | Uhr | 1,000 / 1,000 = | 0,588 / 0,552 U | 0,313 / 0,290 ~ | 0,653 / 0,563 U | 0,417 / 0,225 U |
| 12 | ohne Uhr | 0,007 / 1,000 N | 0,002 / 0,705 N | 0,000 / 0,375 N | 0,002 / 0,643 N | 0,002 / 0,283 N |
| 24 | Uhr | 1,000 / 1,000 = | 0,275 / 0,247 ~ | 0,045 / 0,037 ~ | 0,242 / 0,185 U | 0,062 / 0,025 U |
| 24 | ohne Uhr | 0,000 / 1,000 N | 0,000 / 0,522 N | 0,000 / 0,135 N | 0,000 / 0,338 N | 0,000 / 0,048 N |

| Frage | Befund (Voraussetzung) |
|---|---|
| Wer liegt vorn? | Mit Uhr und Rauschen (12 Zellen) liegt UPGMA in 8 belegt vorn und in 4 innerhalb der Streuung, NJ in keiner. Ohne Uhr und mit Rauschen (12 Zellen) liegt NJ in allen 12 belegt vorn. Mit exakten Abständen und Uhr sind beide in 3 von 3 Zellen in jedem Lauf gleich oft richtig (1,000), ohne Uhr liegt NJ in 3 von 3 Zellen vorn (12 Arten: 1,000 gegen 0,007). |
| n = 24 | Von den 4 verrauschten Uhr-Zellen sind 2 „UPGMA vorn“ (2,4 und 2,6 SE, also knapp über der Schwelle) und 2 innerhalb der Streuung (1,8 und 0,8 SE). Mit nur 400 Läufen je Zelle und 12 verrauschten Uhr-Zellen kann eine Zelle knapp über 2 SE Zufall sein. |
| Wie falsch ist ein falscher Baum? | 12 Arten, Uhr, 1000 Positionen: von 600 Läufen sind 208 (UPGMA) bzw. 262 (NJ) verfehlt; bei diesen sind im Mittel 13,5 % bzw. 15,6 % der 9 Splits falsch (1,2 bzw. 1,4 Splits), bei 80 % bzw. 69 % von ihnen nur ein Split. Über alle 600 Läufe gemittelt (auch die richtig geschätzten) sind es 4,7 % (UPGMA) bzw. 6,8 % (NJ) der 9 Splits falsch; in 93 % (UPGMA) bzw. 87 % (NJ) der Läufe fehlt höchstens ein Split. Ein gleichverteilter Zufallsbaum hätte 97,7 %. Bei 200 Positionen 9,9 % / 17,7 % über alle Läufe, 17,0 % / 22,8 % bei den verfehlten Bäumen. Ohne Uhr und exakten Abständen hat UPGMA 49,2 % der Splits falsch (NJ 0,0 %). |
| Ratenstreuung auf Uhr-Bäumen, exakte Abstände (12 Arten) | Genauigkeit von UPGMA bei σ = 0 / 0,1 / 0,2 / 0,3 / 0,45 / 0,6: 1,000 / 0,790 / 0,602 / 0,507 / 0,348 / 0,250; NJ 1,000 in allen Zellen. Schon bei σ = 0,1 liegt NJ belegt vorn. |
| Dieselbe Streuung mit Sequenzen (1000 Positionen) | UPGMA / NJ bei σ = 0: 0,665 / 0,552 (U), 0,1: 0,657 / 0,595 (U), 0,2: 0,527 / 0,562 (~), 0,3: 0,470 / 0,537 (N), 0,6: 0,235 / 0,472 (N). Die Zelle σ = 0 ist dieselbe Einstellung wie im Raster (dort 0,653 / 0,563), mit anderem Zufalls-Seed. Bei mittlerem Abstand 0,6 (fest) liegt der Wechsel der Rangfolge bei σ zwischen 0,1 und 0,3; bei anderem mittleren Abstand verschiebt er sich (nicht in der Tabelle gemessen). |
| Äste lognormal, ohne Uhr, exakte Abstände (12 Arten) | UPGMA bei σ = 0 (alle Äste gleich lang) 0,088, bei 0,5: 0,032, bei 1: 0,005, bei 3: 0,000; NJ 1,000 in allen Zellen. |
| Kleinster Fall (vier Arten, exakt in Brüchen) | Bei 512 Fällen (p, q, innere Kante m ∈ {¼, ½, …, 2}) liegt UPGMA genau dann falsch, wenn \|p − q\| > m: 112 falsch, 344 richtig, 56 Gleichstände (\|p − q\| = m, das Los entscheidet); NJ liegt in allen 512 richtig. Handbeispiel p = 1, q = m = 0,1: Abstände AB = CD = 1,1, AC = 2,1, BD = 0,3, AD = BC = 1,2; UPGMA verbindet zuerst BD (falsch). |
| Vierpunktbedingung | Von allen 4096 Abstandsmatrizen 4 × 4 mit ganzzahligen Einträgen 1 bis 4 erfüllen 988 die Bedingung, davon 764 auch die Dreiecksungleichung; bei den übrigen 224 liefert NJ eine negative Astlänge. Live (Voreinstellung: 12 Arten, Uhr, 1000 Positionen, 600 Läufe, Zufalls-Seed 395): exakte Abstände 0 verletzte Vierlinge; mit Sequenzen sind es 290.131 von 297.000 (97,7 %) ohne Toleranz, 29.536 (9,9 %) bei ε = 0,5 mal mittlere Astlänge. |
| Wie viel Fehler verträgt NJ? | Vier Arten (innere Kante 1, Fehler gezielt gegen den Baum): NJ richtig bei e = 2/5 und 49/100, Gleichstand bei 1/2, falsch bei 51/100 und 3/5 (die Grenze von Atteson liegt bei e = ½, gemessen in Vielfachen des kürzesten Astes). Zufallsbäume (8 Arten, 300 Bäume, Zufalls-Seed 395, Vorzeichen zufällig): NJ in 0 von 300 falsch bei allen fünf Stufen von e = 0,1 bis 0,55, in 2 bei 0,7, in 15 bei 0,85, in 20 bei 1,0, in 47 bei 1,5. Das widerspricht der Grenze nicht: unter ½ keine falschen Bäume. Die Grenze gilt für den schlimmsten Fall; mit zufälligem Vorzeichen bleiben auch darüber die meisten Bäume richtig (falsch 20 von 300 = 6,7 % bei e = 1,0, 47 von 300 = 15,7 % bei e = 1,5). |
| Zahl der Topologien | (2n − 5)!! ungewurzelte binäre Topologien: 3 (n = 4), 15, 105, 945 (n = 7), 654.729.075 (n = 12); nicht n^(n−2), das zählt beschriftete Bäume. |

## Befunde und Korrekturen gegenüber dem Plan

Die Zahlen der Planung waren Erwartungen aus einer Vormessung; neu gemessen weichen sie ab.

* **n = 24 (A5-B1):** Der Plan erwartete „vier von vier Zellen gleichauf“. Gemessen sind es 2 gleichauf und 2 „UPGMA vorn“ bei 2,4 und 2,6 SE. Die Kernbotschaft sagt deshalb „nicht schlechter“ und zählt die Zellen, statt „gleichauf“ zu behaupten.
* **Gauß-Zellen (A5-B2):** Gauß 0,3 bei 12 Arten war im Plan „UPGMA vorn“ (0,295 / 0,248, 3,1 SE), jetzt 0,313 / 0,290 (1,6 SE, innerhalb der Streuung); Gauß 0,1 bei n = 24 plan 0,310 / 0,270 (2,7 SE), jetzt 0,275 / 0,247 (1,8 SE). Das Urteil dieser Zellen kippt mit dem Zufalls-Seed. Das Preset „Mit Uhr, Gauß-Rauschen 0,1“ läuft deshalb mit 600 Läufen, und sein Test lässt die zwei Ausgänge „UPGMA vorn“ und „innerhalb der Streuung“ zu, nie „NJ vorn“ (6 Zufalls-Seeds).
* **Übrige Zellen:** 12 Arten Uhr, 1000 Positionen: 0,653 / 0,563 (Plan 0,700 / 0,577); 200 Positionen 0,417 / 0,225 (Plan 0,365 / 0,232); ohne Uhr exakt UPGMA 0,007 (Plan 0,002); ohne Uhr UPGMA falsche Splits 49,2 % (Plan 0,513). Die Richtung stimmt überall, die Werte schwanken im Rahmen der Standardfehler (je Zelle rund 0,02).
* **Ratenstreuung (A5-B3):** als Regler „Streuung σ“ aufgenommen, mit zwei eingefrorenen Kurven (exakt und Sequenzen). Mit exakten Abständen bricht UPGMA schon bei σ = 0,1 ein; mit Sequenzen und mittlerem Abstand 0,6 gewinnt UPGMA bei σ unter etwa 0,2 weiter.
* **Verweis (A5-B4):** Die Verbindung zu `galton-watson-demo` ist nur ein Verweis: ein Verzweigungsprozess ist ein anderes Modell als die Koaleszenz; die Demo nimmt von dort nichts.
* **Dasgupta-Reiter entfällt (A5-C1):** Die Zielfunktion von Dasgupta (hierarchisches Clustering) wurde in der Planung nur vorgemessen und hier nicht neu gemessen; die Demo hat keinen Reiter dazu, nennt keine Zahl und macht keine Aussage über diese Zielfunktion.
* **Vierpunkt (Experiment 2)** nutzt die Läufe von Experiment 1 mit Toleranz ε statt einer eigenen Messung; **RF (Experiment 4)** ist in dieselbe Auswertung eingebaut.
* **Der Prüfer-Dekoder** (Handwert A1-H1) wird hier nicht gebraucht: der Plan baut Bäume durch Einfügen von Kanten.

## Ehrliche Grenzen

* Nur zwei Verfahren (UPGMA, NJ); Parsimonie und Maximum Likelihood sind nicht gebaut, und das Optimum einer Zielfunktion ist nicht notwendig der wahre Baum.
* Das Mittel aller Blattabstände ist fest auf 0,6 skaliert, und mit Uhr gibt es nur Kingman-Bäume. Bei Sequenzen hängt die Rangfolge an dieser Skala: eine Nachrechnung mit dem Demo-Code (nur der Skalierungswert geändert; Kingman, 12 Arten, 1000 Positionen; nicht in der Tabelle) ergab UPGMA gegen NJ bei mittlerem Abstand 0,15: 0,45 gegen 0,54 (NJ vorn), 0,3: 0,57 gegen 0,59 (gleichauf), 0,6: 0,67 gegen 0,55 (UPGMA vorn), 1,2: 0,73 gegen 0,37. Die Aussage „UPGMA liegt mit Uhr und Sequenzdaten vorn“ gilt daher für Kingman-Bäume mit mittlerem Abstand 0,6, nicht für Uhr-Bäume allgemein.
* Erfundene Bäume mit Kingman-Zeiten oder Exp- bzw. lognormalen Ästen; Sequenzen nach Jukes–Cantor ohne Ratenunterschiede zwischen Positionen, ohne Einfügungen und Löschungen. Was echte Daten ändern, ist nicht gemessen.
* Höchstens 24 Arten; bei 24 Arten nur eingefroren und mit 400 Läufen je Zelle.
* „Belegt ab 2 SE“ ist bei vielen Zellen großzügig: von 12 verrauschten Uhr-Zellen kann eine knapp darüber Zufall sein. Das Urteil einer einzelnen Zelle kann mit einem anderen Zufalls-Seed kippen.
* Die Grenze von Atteson (1999) wird nur an Beispielen geprüft, nicht bewiesen. Gelesen wurden dafür Mihaescu, Levy und Pachter (arXiv cs/0602041), für NJ Gascuel und Steel (Mol. Biol. Evol. 23(11), 2006) und für die Vierpunktbedingung Pachter und Sturmfels (arXiv math/0409132, Satz 13); die Originale von Saitou und Nei sowie Atteson wurden nicht gelesen.

## Verifikation

- **Kern:** Handwerte H1 bis H7 (vier Arten in Brüchen, 512 und 4096 Fälle, Aufzählung aller Topologien bis n = 7), UPGMA gegen `scipy`, NJ gegen die einzige Topologie mit Fehlerquadratsumme 0 (nichtnegative kleinste Quadrate), Kingman gegen Aufzählung aller Verschmelzungsfolgen, wahre Splits gegen den Vierpunkt-Test, Jukes–Cantor-Abstände gegen den wahren Abstand, Fehlerfinder (NJ ohne S-Term, WPGMA statt UPGMA).
- **Zufall:** Referenzfolge und Hash der Vorlage, Blockzufall gleich Vorlage über mehr als 10.000 Werte.
- **Messung:** Buchführung der Läufe unabhängig neu gezählt, Läufe eines kleineren R sind der Anfang eines größeren, Standardfehler gegen `numpy`.
- **Verdikte:** jede Zahl und jede Schwelle an von Hand gesetzten Werten (`tests/test_verdicts.py`); jeder Preset-Ausgang.
- **Tabelle:** Aufbau, Summen, Neuberechnung kleiner Zellen im Band (`tests/test_tabellen.py`); jede Zahl dieser Datei in `tests/test_claims.py`.
- **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler am Minimum und Maximum, jede Auswahl), Permalink, Footer, Layout (Schnellstart oben in der Seitenleiste, fester Kopf, aktives Preset hervorgehoben, jede Änderung eines Reglers hebt die Markierung auf).
- Insgesamt 283 Tests.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: sechs Abschnitte, Grenzen, Formeln |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `phy_baum.py` | erfundene Bäume (Kingman, Einfügen), Abstände, wahre Splits |
| `phy_block.py` | Blockzufall (Kopie aus `galton-watson-demo`) |
| `phy_constants.py` | Regler-Grenzen, Farben, Presets |
| `phy_daten.py` | Abstandsdaten: exakt, Gauß, Sequenzen (Jukes–Cantor) |
| `phy_eingefroren.json` | eingefrorene Messtabellen (nur ganze Zahlen) |
| `phy_evaluation.py` | Einstellungen, Analysen, Verdikte, Kernbotschaft |
| `phy_fehlerrand.py` | Fehlerrand von NJ (vier Arten exakt, Zufallsbäume) |
| `phy_kleinfall.py` | der kleinste Fall mit vier Arten in Brüchen |
| `phy_layout.py` | Fester Kopf (Stylesheet) |
| `phy_masse.py` | Splits, Robinson–Foulds, Zahl der Topologien, Vierpunktbedingung |
| `phy_messung.py` | Messzellen: Läufe, Buchführung |
| `phy_nj.py` | Neighbor-Joining |
| `phy_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `phy_rng.py` | SplitMix64 (Kopie der Vorlage) |
| `phy_statistik.py` | Genauigkeit, Standardfehler, gepaarte Differenz |
| `phy_tabellen.py` | Zellen und Laden der eingefrorenen Tabelle |
| `phy_upgma.py` | UPGMA |
| `phy_visualization.py` | Plotly-Abbildungen und Baum-Graphen (Achsen gesperrt) |
| `requirements-dev.txt` | Laufzeit plus pytest, scipy (nur Tests) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tools/phy_make_tables.py` | Erzeuger und Prüfer der eingefrorenen Tabelle |
| `tests/` | Handwerte, Orakel, Messung, Verdikte, Tabelle, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* Parsimonie, Maximum Likelihood, weitere Abstandsverfahren (Minimum Evolution): andere Verfahren wären ein eigenes Stück.
* Der Reiter zur Zielfunktion von Dasgupta (siehe Korrekturen).
* Bäume mit mehr als 24 Arten und echte Sequenzdaten.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
