# Jahres- oder Wintertemperatur?

Stand 28.12.2026. Frage des Autors: Sehen die Verläufe des Taxon-Modells anders aus als die des Biom-Modells (Standard v3), weil das
eine mit der Jahrestemperatur T_ANN und das andere mit der Wintertemperatur T_DJF rechnet?

**Antwort: nein.** Mit Wintertemperatur zeigt das Taxon-Modell praktisch denselben Niederschlagsverlauf wie mit Jahrestemperatur
(Korrelation der Mediane bei jeder Kalibrierung gerundet 1,0). Der Unterschied zum Biom-Modell hat zwei andere Quellen: die
Vergleichsreihe, an der kalibriert wird, und das Biom-Modell selbst.

## Vergleich

Drei Modelle mit je vier Kalibrierungen, sonst gleiche Einstellungen (4 × 1,8 Mio. Iterationen). Niederschlag gegenüber 0–2 ka in mm,
Median und 95-%-Intervall; r: Korrelation des Medians mit Standard v3.

| Kalibrierung | Modell | 2–4 ka | 4–6,5 ka | 6,5–9 ka | r mit v3 |
|---|---|---|---|---|---|
| Soreq und Medstack | Taxa, Jahr | +65 [−21, 207] | +76 [0, 257] | +88 [2, 233] | −0,58 |
| | **Taxa, Winter** | +67 [2, 194] | +75 [6, 233] | +88 [13, 215] | −0,60 |
| | Biome, Winter | +5 [−183, 40] | +5 [−126, 37] | +10 [−183, 46] | −0,76 |
| nur Baumpollen | Taxa, Jahr | −66 [−255, 36] | −51 [−250, 77] | −74 [−277, 30] | 0,74 |
| | **Taxa, Winter** | −62 [−243, 37] | −50 [−237, 74] | −71 [−267, 32] | 0,73 |
| | Biome, Winter | −126 [−168, −83] | 0 [−22, 26] | −119 [−159, −77] | 0,93 |
| keine Reihe | Taxa, Jahr | −25 [−215, 151] | +10 [−180, 230] | −1 [−202, 204] | 0,50 |
| | **Taxa, Winter** | −26 [−199, 135] | +6 [−167, 205] | −4 [−186, 176] | 0,54 |
| | Biome, Winter | −84 [−199, 4] | −8 [−111, 76] | −83 [−201, 13] | 0,98 |

Alle Zahlen, auch nur mit Soreq: [temperatur.csv](../reference/vergleiche/multiproxy/temperatur.csv).

- **Die Temperaturgröße ändert den Niederschlag kaum:** höchstens 7 mm in den Medianen, bei Unsicherheiten von über 100 mm.
- **Die Vergleichsreihe bestimmt die Richtung im Taxon-Modell:** mit Soreq früher feuchter, mit Baumpollen früher trockener, ohne Reihe unentschieden.
- **Das Biom-Modell zieht von sich aus zu „früher trockener“,** auch ganz ohne Vergleichsreihe (−84 und −83 mm). Mit Soreq und Medstack
  wird sein Verlauf im Median flach, die Intervalle reichen aber weit ins Trockene. Beide Modelle unterscheiden sich in den Transferfunktionen
  (Biome statt einzelner Pollentypen) und in den Pollentypen (alle statt neun); was davon den Ausschlag gibt, ist nicht getrennt geprüft.
- **Mit Winter statt Jahr schließen die Intervalle im Hauptlauf null knapp aus.** Das ist kein neuer Beleg: Die Mediane sind gleich, die Untergrenzen
  liegen nur 2 bis 13 mm über null, und die Empfindlichkeit gegen die Soreq-Datei und die Alter ([Bericht](multiproxy.md)) ist hier nicht neu gerechnet.
- **Temperatur:** Vor 2 ka war es im Winter 2,3 bis 3,0 °C wärmer als danach, im Jahresmittel 1,5 bis 1,8 °C. Beides hängt an Medstack; mit Soreq allein bleibt
  kein gesicherter Unterschied.

Konvergenz: Taxon-Modelle R̂ ≤ 1,002, ESS ≥ 1.880. Biom-Modell R̂ ≤ 1,016, ESS ≥ 264, also mit etwas mehr Rechenrauschen.

## Transferfunktionen mit Wintertemperatur

Gleiche Trainingsdaten, gleiches Verfahren und gleiche räumliche Prüfung, nur T_DJF statt T_ANN. Mittel über die neun Pollentypen des Hauptlaufs:

| | AUC | Brier-Gewinn | log-loss-Gewinn |
|---|---|---|---|
| Jahrestemperatur | 0,882 | 0,219 | 0,309 |
| Wintertemperatur | 0,873 | 0,196 | 0,287 |

Die Jahrestemperatur sagt das Vorkommen etwas besser voraus. Besser mit Winter: immergrüne Eichen und *Pinus*. Schlechter: die übrigen sieben.
Die Jahrestemperatur bleibt deshalb der Standard; für eine Umstellung spricht dieser Vergleich nicht.

## Nachrechnen

```
kinneret-recon taxa-karten <Ordner diss>       # liest zusätzlich cru_winter_temp_europe.nc (CRU TS 4.00, DJF 1961-1990)
kinneret-recon taxa-tf --temperatur djf        # schreibt data/taxa/transferfunktionen_djf.npz und .csv
python tools/temperatur_vergleich.py 1800000 reference/vergleiche/multiproxy/temperatur.csv
```

In einer Konfiguration: `taxa_temperatur = "djf"` und `taxa_tf = "data/taxa/transferfunktionen_djf.npz"`. Der Klimaanker ist dann
T_DJF = 11,09 ± 0,87 °C wie in Standard v3. Passen Datei und Angabe nicht zusammen, bricht der Lauf ab.
