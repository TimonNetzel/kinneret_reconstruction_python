# Taxon-Modell am See Genezareth: erster Lauf

Stand 28.12.2026. Schritt M1 aus [plan_multiproxy.md](plan_multiproxy.md). **Methodenentwurf:** Die Zuordnung der
neun verwendeten Pollentypen hat der Autor am 28.12.2026 bestätigt; geprüft an unabhängigen Klimadaten ist die Kurve noch nicht.

## Was das Modell rechnet

Statt drei Biomen hat jeder Pollentyp eigene Klimawerte $c_k = (T_\mathrm{ANN}, P_\mathrm{ANN})$. Ihr Prior ist die
[Transferfunktion des Typs](taxa_transferfunktionen.md), begrenzt auf ihre 5- bis 95-%-Quantile. Das Klima eines Alters
ist das Mittel der $c_k$, gewichtet mit Pollenanteil mal Gewicht. Kalibriert wird mit der Baumpollenkurve
(Beta($R^2$; 3, 3)) und dem heutigen Klima in der jüngsten Altersstufe ($T_\mathrm{ANN}$ 18,67 ± 1,20 °C,
$P_\mathrm{ANN}$ 521,8 ± 41,4 mm; CRU TS 4.07, 50 km).

Das Biom-Modell bleibt die Voreinstellung. Umgeschaltet wird mit `sampler.modell = "taxa"`:

```
kinneret-recon run -c configs/taxa_kinneret.toml
python tools/taxa_simulation.py configs/taxa_kinneret.toml        # Wiederfinden bekannter Kurven
python tools/taxa_varianten.py configs/taxa_kinneret.toml         # Varianten gegen Standard v3
python tools/taxa_lauf_abbildung.py results/taxa_kinneret docs/abbildungen/taxa_kinneret_lauf.png
```

Neun Typen gehen ein: *Quercus calliprinos*, *Quercus ithaburensis*, *Pistacia*, *Phillyrea*, *Pinus*, *Plantago*,
Amaranthaceae, *Artemisia*, *Sarcopoterium*. Baumpollen zählen nur vor 6,5 ka, weil danach Landnutzung die Kurve mitbestimmt.

**Zur Auswahl:** Der erste Lauf folgte einer vorab festgelegten Regel (brauchbare Transferfunktion, mindestens 0,5 % der
Pollensumme, keine Kulturbäume) und hatte acht Typen. Danach hat der Autor, in Kenntnis der Varianten, zwei Fragen entschieden:

- *Quercus ithaburensis* kommt hinzu, obwohl die Transferfunktion schwach ist: 12,7 % der Pollensumme, heimischer Baum.
- *Olea* bleibt draußen, weil der Anbau die Pollenmenge mitbestimmt.

## Prüfungen

- **Alte Ergebnisse unverändert:** Alter und neuer Kern liefern für acht Biom-Einstellungen bitgleiche Ketten (geprüft
  unter Windows mit demselben Compiler); die Ausgabe von `kinneret-recon katalog` mit den Fingerabdrücken aller 27 Läufe
  ist gleich geblieben.
- **Zielverteilung:** Der Kern stimmt mit einer unabhängigen Rechnung in Python überein; ohne Kalibrierung folgen die
  Klimawerte den Transferfunktionen (`tests/test_taxa_modell.py`).
- **Wiederfinden bekannter Kurven** (30 simulierte Fälle mit den echten Pollendaten, Wahrheit aus dem Prior): Das
  95-%-Intervall enthält die Wahrheit bei $P$ in 96 %, bei $T$ in 94 % der Fälle (50-%-Intervall: 42 und 41 %).
  Korrelation von Median und Wahrheit: $P$ im Median 0,70, $T$ 0,79, bei $T$ aber in 13 % der Fälle negativ. Mit den acht Typen des
  ersten Laufs (60 Fälle): 93 und 96 %, Korrelation 0,88 und 0,54. Die Baumpollenkurve verbessert den mittleren Fehler
  kaum.
- **Konvergenz des Hauptlaufs:** alle 32 Größen mit $\hat{R}$ ≤ 1,01 und ESS ≥ 400 (4 × 2 Mio. Iterationen, 54 s).

## Ergebnis

![Taxon-Modell und Standard v3](abbildungen/taxa_kinneret_lauf.png)

- **Niederschlag:** Median zwischen 435 und 602 mm, trockenster Abschnitt um 2,1 ka. Die Mediane korrelieren mit dem
  Standard v3 zu 0,67; vor 2 ka liegt das Niveau höher als dort. **Zwischen den großen Abschnitten ist kein Unterschied gesichert:** gegenüber
  0–2 ka ergeben sich −31 mm für 2–4 ka (95-%-Intervall −234 bis +145), +5 mm für 4–6,5 ka (−196 bis +219) und
  −17 mm für 6,5–9 ka (−221 bis +177).
- **Temperatur:** ebenfalls kein gesicherter Unterschied (2–4 ka gegen 0–2 ka: +1,1 °C, 95 % −1,6 bis +3,5 °C).
- **Abdeckung:** Die neun Typen machen im Mittel 42 % der Pollensumme aus (mindestens 20 %). Die großen Lücken sind
  Poaceae, *Olea* und Cichorioideae.
- Beide Modelle nutzen dieselben Pollen- und Baumpollendaten; Übereinstimmung ist **keine unabhängige Bestätigung**.

## Varianten

Je 4 × 300 000 Iterationen, $\hat{R}$ höchstens 1,008. $r$ = Korrelation der Mediane von $P$.

| Variante | Typen | Abdeckung | $P$ Spanne [mm] | $r$ mit v3 | $r$ mit v3 vor 6,5 ka | $r$ mit Hauptlauf |
| --- | --- | --- | --- | --- | --- | --- |
| **Hauptlauf** | 9 | 0,42 | 435–602 | 0,67 | 0,93 | 1 |
| ohne jede Kalibrierung | 9 | 0,42 | 529–700 | 0,67 | 0,80 | 0,95 |
| ohne Baumpollen | 9 | 0,42 | 420–596 | 0,53 | 0,83 | 0,97 |
| Baumpollen für alle Alter | 9 | 0,42 | 407–572 | 0,84 | 0,92 | 0,83 |
| mit *Olea* | 10 | 0,60 | 449–572 | 0,90 | 0,95 | 0,86 |
| ohne *Q. ithaburensis* (erster Lauf) | 8 | 0,30 | 374–574 | 0,74 | 0,81 | **0,43** |
| ohne *Plantago* | 8 | 0,39 | 381–606 | 0,49 | 0,92 | 0,93 |
| ohne Amaranthaceae und *Artemisia* | 7 | 0,28 | 515–658 | −0,44 | 0,85 | **−0,16** |
| Grenzen 1/99 % statt 5/95 % | 9 | 0,42 | 432–611 | 0,61 | 0,93 | 0,99 |
| fester Prior der Gewichte Dir(1) | 9 | 0,42 | 422–607 | 0,68 | 0,93 | 1,00 |

Entscheidend ist, **welche** Pollentypen eingehen. **Welche Karte** ein Typ bekommt, ändert dagegen fast nichts: Mit den
geprüften alternativen Zuordnungen bleibt die Korrelation zum Hauptlauf bei 0,98 bis 1,00. Einzige Ausnahme ist die Karte
von *Chenopodium glaucum* aus dem alten Lauf (0,32): Mit ihr wären die Abschnitte vor 2 ka feuchter als heute.

## Offen

- Bessere Transferfunktion für *Q. ithaburensis*, denn sie bestimmt das Niveau vor 2 ka mit.
- Unabhängige Proxys (Soreq für $P$, Medstack für $T$): gebaut, siehe [multiproxy.md](multiproxy.md).
- Die App zeigt Läufe des Taxon-Modells nur mit den privaten App-Daten (`kinneret-recon app --privat`, [App-Konzept](app_konzept.md), Abschnitt 14).
