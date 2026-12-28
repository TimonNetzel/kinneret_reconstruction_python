# Taxon-Modell am See Genezareth: erster Lauf

Stand 28.12.2026. Schritt M1 aus [plan_multiproxy.md](plan_multiproxy.md). **Methodenentwurf:** Die Zuordnung der
Pollentypen zu den Verbreitungskarten ist noch nicht bestätigt; die Kurven sind keine fertige Rekonstruktion.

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

Vor dem Lauf festgelegt: Typen mit brauchbarer Transferfunktion und mindestens 0,5 % der Pollensumme, ohne Kulturbäume;
Baumpollen nur vor 6,5 ka, weil danach Landnutzung die Kurve mitbestimmt. Das ergibt acht Typen: *Quercus calliprinos*,
*Pistacia*, *Phillyrea*, *Pinus*, *Plantago*, Amaranthaceae, *Artemisia*, *Sarcopoterium*.

## Prüfungen

- **Alte Ergebnisse unverändert:** Alter und neuer Kern liefern für acht Biom-Einstellungen bitgleiche Ketten (geprüft
  unter Windows mit demselben Compiler); die Ausgabe von `kinneret-recon katalog` mit den Fingerabdrücken aller 27 Läufe
  ist gleich geblieben.
- **Zielverteilung:** Der Kern stimmt mit einer unabhängigen Rechnung in Python überein; ohne Kalibrierung folgen die
  Klimawerte den Transferfunktionen (`tests/test_taxa_modell.py`).
- **Wiederfinden bekannter Kurven** (60 simulierte Fälle, `taxa_simulation.py … 60`, mit den echten Pollendaten, Wahrheit aus dem Prior): Das
  95-%-Intervall enthält die Wahrheit bei $P$ in 93 %, bei $T$ in 96 % der Fälle (50-%-Intervall: 54 und 48 %).
  Korrelation von Median und Wahrheit: $P$ im Median 0,88, $T$ nur 0,54 und in 32 % der Fälle negativ.
- **Konvergenz des Hauptlaufs:** alle 29 Größen mit $\hat{R}$ ≤ 1,01 und ESS ≥ 400 (4 × 2 Mio. Iterationen, 47 s Rechenzeit).

## Ergebnis

![Taxon-Modell und Standard v3](abbildungen/taxa_kinneret_lauf.png)

- **Niederschlag:** Niveau und grober Verlauf ähneln dem Standard v3 (Mediane korrelieren mit 0,74): feuchter in den letzten
  2000 Jahren, trockener um 2,5 ka. Im Mittel war es 2–4 ka 119 mm trockener als 0–2 ka (95-%-Intervall −302 bis +5 mm).
  Das v3-Maximum um 5,5 ka fällt deutlich schwächer aus. Beide Modelle nutzen dieselben Pollen- und Baumpollendaten;
  die Übereinstimmung ist deshalb **keine unabhängige Bestätigung**.
- **Temperatur:** nicht belastbar. Der Unterschied zwischen den Zeitabschnitten liegt weit innerhalb der Unsicherheit
  (2–4 ka gegen 0–2 ka: +1,4 °C, 95 % −2,1 bis +4,1 °C), und schon in der Simulation wird $T$ schlecht gefunden.
- **Abdeckung:** Die acht Typen machen im Mittel nur 30 % der Pollensumme aus (mindestens 14 %). Der Verlauf hängt vor
  allem am Verhältnis der Amaranthaceae zu den übrigen Typen.

## Varianten

Je 4 × 300 000 Iterationen, $\hat{R}$ höchstens 1,008. Abdeckung als Anteil der Pollensumme, $r$ = Korrelation der
Mediane von $P$ mit dem Standard v3.

| Variante | Typen | Abdeckung | $P$ Spanne [mm] | $r$ alle Alter | $r$ vor 6,5 ka | $r$ mit Hauptlauf |
| --- | --- | --- | --- | --- | --- | --- |
| **Hauptlauf** | 8 | 0,30 | 374–574 | 0,74 | 0,81 | 1 |
| ohne jede Kalibrierung | 8 | 0,30 | 495–674 | 0,72 | 0,50 | 0,94 |
| ohne Baumpollen | 8 | 0,30 | 408–550 | 0,71 | 0,39 | 0,95 |
| Baumpollen für alle Alter | 8 | 0,30 | 361–550 | 0,78 | 0,74 | 0,99 |
| mit *Q. ithaburensis* (schwache Funktion) | 9 | 0,42 | 435–602 | 0,67 | 0,93 | **0,43** |
| mit *Olea* | 9 | 0,48 | 383–555 | 0,92 | 0,92 | 0,85 |
| mit beiden | 10 | 0,60 | 449–572 | 0,90 | 0,95 | 0,57 |
| ohne Amaranthaceae und *Artemisia* | 6 | 0,16 | 477–648 | −0,02 | 0,71 | **0,16** |
| Grenzen 1/99 % statt 5/95 % | 8 | 0,30 | 368–573 | 0,74 | 0,81 | 1,00 |
| fester Prior der Gewichte Dir(1) | 8 | 0,30 | 362–581 | 0,74 | 0,81 | 1,00 |

Rechnerische Einstellungen (Grenzen, Gewichtsprior) und die Kalibrierung ändern den Verlauf kaum. **Entscheidend ist, welche Pollentypen
eingehen**, vor allem die beiden Eichen, *Olea* und die Trockenzeiger. Deshalb hat die fachliche Bestätigung der
Zuordnung Vorrang vor weiterem Feinschliff am Modell. *Q. ithaburensis* fehlt im Hauptlauf nur wegen der schwachen
Transferfunktion, stellt aber 12,7 % der Pollensumme.

## Offen

- Zuordnung bestätigen ([Entwurf](../data/taxa/zuordnung_kinneret.toml)); bessere Funktion für *Q. ithaburensis*.
- *Olea* nur vor dem Anbau zu nutzen, ist noch nicht eingebaut (Altersfenster je Taxon).
- Nächster Schritt M2: weitere Proxys, die von den Pollen unabhängig sind (Soreq für $P$, Medstack für $T$).
- Die App zeigt Läufe des Taxon-Modells noch nicht an.
