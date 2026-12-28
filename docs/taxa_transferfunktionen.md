# Transferfunktionen je Pollentyp

Stand 28.12.2026. Stufe M0 aus [plan_multiproxy.md](plan_multiproxy.md): Pr(Pollentyp kommt vor | T_ANN, P_ANN).
Die Funktionen sind trainiert, räumlich geprüft und im [Taxon-Modell](taxa_modell.md) verwendet. Die Zuordnung der
Pollentypen hat der Autor am 28.12.2026 **für die neun Typen des [Hauptlaufs](taxa_modell.md) bestätigt**; der Rest ist Entwurf.

![Transferfunktionen](abbildungen/taxa_transferfunktionen.png)

## Ablauf

```
kinneret-recon taxa-karten <Ordner diss>   # einmalig, liest nur; schreibt _local_data/taxa_karten.npz
kinneret-recon taxa-gbif                   # GBIF-Fundkarten, rund 40 s; schreibt _local_data/gbif_karten.npz
# EMPD2.sqlite3 (21 MB, PANGAEA) nach _local_data/empd2/empd2.sqlite3 laden; die Prüfsumme wird kontrolliert
kinneret-recon taxa-tf                     # rund 15 s; mit --vergleich zusätzlich das Netz (rund 4 min)
python tools/taxa_tf_abbildung.py
python tools/taxa_quellen_vergleich.py     # Quellen auf denselben Pollenproben vergleichen
```

| Datei | Inhalt |
| --- | --- |
| [zuordnung_kinneret.toml](../data/taxa/zuordnung_kinneret.toml) | Pollentyp → Quelle und Karten, mit Begründung und Alternativen |
| [transferfunktionen.csv](../data/taxa/transferfunktionen.csv) | Güte und Klimabereiche, auch für die Alternativen |
| `data/taxa/transferfunktionen.npz` | log L auf dem Raster P × T, Parameter, Normierung, Prüfsummen der Quellen |

### Quellen

| Kürzel | Quelle | Vorhanden / fehlend |
| --- | --- | --- |
| `karten` | Dissertation, `diss/src/my_reconst/my_ohrid/data/in/climate_data/taxa_distribution_ww.rdata` (283 Karten, 0,5°) | wie kartiert |
| `gbif` | [GBIF](https://www.gbif.org)-Kartenkacheln, Abruf 28.12.2026 | mindestens ein Fund / kein Fund bei mindestens 20 Gefäßpflanzenfunden in der Zelle |
| `empd2` | Moderne Pollenproben, [EMPD2](https://doi.org/10.1594/PANGAEA.909130), CC BY 4.0 | Anteil an der Landpflanzensumme ab bzw. unter dem Mindestanteil |

Alternativ mit Wintertemperatur: `taxa-tf --temperatur djf` ([Vergleich](temperaturgroesse.md)).

Klima für alle: `cru_tann_europe.nc`, `cru_pann_europe.nc` (CRU 1961–1990) aus demselben Ordner in `diss`. Karten und
EMPD2 sind per SHA256 gebunden, GBIF ändert sich laufend. Die Rohdaten bleiben lokal, weil dieses Repo öffentlich ist
(Atlaskarten, GBIF-Funde teils CC BY-NC); eingecheckt sind nur die angepassten Funktionen.

## Verfahren

- 10.166 Landzellen im Klimafenster (10,75° W–59,75° O, 25,25–80,25° N), Gewicht nach Fläche. GBIF: 8.073 ausreichend
  erfasste Zellen. EMPD2: Proben mit mindestens 100 Pollenkörnern; Proben derselben Zelle teilen sich ein Gewicht.
- Künstliche Absenzen in Klimaten, die im ganzen Fenster nicht vorkommen (Idee aus `all_trafo.R`). Das ist eine Annahme:
  Außerhalb des beobachteten Klimas gilt der Pollentyp als fehlend. Kein SMOTE.
- Prüfung mit 5 Teilen aus ganzen 10°-Blöcken, Training nur mit mehr als 100 km Abstand. Bewertet werden nur echte Zellen
  oder Proben.
- Verglichen wurden eine logistische Regression mit quadratischen Termen (`glm`, Nische mit genau einem Maximum) und
  ein Netz wie in der Dissertation (`nnet`, 6 Knoten, decay 0,015):

| Mittel über 16 Pollentypen | AUC | Brier-Gewinn | log-loss-Gewinn |
| --- | --- | --- | --- |
| glm (**Standard**) | 0,852 | 0,207 | 0,222 |
| nnet | 0,831 | 0,156 | 0,123 |

Gewinn: Verbesserung gegenüber der bloßen Häufigkeit im Training (0 = keine, 1 = perfekt). Eine Funktion heißt
`ok`, wenn beide Gewinne positiv sind, sonst `schwach`. Die Wahl des Verfahrens beruht auf denselben Prüfdaten.

## Welche Quelle für die Trockenzeiger?

Fairer Vergleich auf denselben EMPD2-Zellen, jede Quelle ohne den Testblock trainiert (`tools/taxa_quellen_vergleich.py`).
AUC für „Pollenanteil ab 5 %“:

| Pollentyp | Trainingsquelle | ganzes Fenster | südlich 42° N |
| --- | --- | --- | --- |
| *Artemisia* | **Pollenproben ab 2 %** | 0,83 | 0,81 |
| | GBIF, Steppenarten | 0,63 | 0,64 |
| Amaranthaceae | **Pollenproben ab 2 %** | 0,78 | 0,56 |
| | GBIF, Steppenarten | 0,78 | 0,64 |
| | *Chenopodium glaucum* (alter Lauf) | 0,42 | 0,37 |
| Cichorioideae | Pollenproben ab 2 % | 0,78 | 0,49 |
| Poaceae | Pollenproben ab 10 % | 0,75 | 0,61 |
| *Olea* | **Karten** | 0,93 | 0,74 |
| | Pollenproben ab 2 % | 0,92 | 0,69 |

- *Artemisia*: klar Pollenproben. Amaranthaceae: insgesamt gleich; Pollenproben gewählt, weil sie den Pollentyp selbst
  messen und keine Auswahl von Steppenarten nötig ist. Im Mittelmeerraum trennen beide schwach.
- **Cichorioideae und Poaceae bleiben ohne Funktion:** Im Mittelmeerraum haben sie kein bzw. nur ein schwaches
  Klimasignal. Beide sind als Alternative in der CSV bewertet.
- Die alte Zuordnung Amaranthaceae → *Chenopodium glaucum* sagt den Pollenanteil verkehrt herum voraus (AUC < 0,5).
- Quelle und Schwelle wurden anhand dieser Zahlen gewählt; sie sind also keine unabhängige Bestätigung.
- Trockene Pollenproben stammen überwiegend aus dem Iran, aus Israel gibt es nur eine.

## Ergebnis für Kinneret

- 16 von 33 Pollentypen haben eine Funktion, 14 davon `ok`. Zusammen 60 % der mittleren Pollensumme, nur `ok`: 47 %
  (vorher 45 % bzw. 32 %).
- **Trockenseite jetzt abgedeckt:** *Artemisia* P 55–680 mm, Amaranthaceae 80–780 mm (5–95 %), *Sarcopoterium* 355–1405 mm.
- **Schwach:** *Quercus ithaburensis* type (12,7 % der Pollensumme) mit den Funden der Art selbst; der Brier-Gewinn ist
  0,00, die Trennschärfe gut (AUC 0,89). Klimatisch passt das besser zur Levante als die Zerreichen- oder die Karte
  aller sommergrünen Eichen. Auch *Juglans* ist schwach, *Vitis* nur knapp besser als die Häufigkeit.
- **Keine Funktion, nur Levante-Teilkarte (10–21 Zellen):** *Ceratonia*, *Ziziphus*, *Acacia*, *Ephedra fragilis* type.
- **Keine Daten:** 13 Typen, darunter Poaceae (25,8 %) und Cichorioideae (9,7 %), siehe oben.

In einem Vorversuch (nicht eingecheckt) hing der rekonstruierte Niederschlagsverlauf stark an den Trockenzeigern
(*r* zum Biom-Modell 0,83 mit den alten Teilkarten, −0,14 ohne). Er ist mit den neuen Funktionen zu wiederholen.

## Offen

1. Zuordnung: vom Autor am 28.12.2026 für die neun Typen des Hauptlaufs bestätigt; die übrigen bleiben Entwurf.
2. „Vorhanden“ bedeutet je Quelle etwas anderes (Verbreitung, Fund, Pollenanteil). Die absoluten Wahrscheinlichkeiten
   sind deshalb zwischen Pollentypen nicht vergleichbar; das Modell muss jede Funktion einzeln normieren.
3. Für eine Veröffentlichung: GBIF-Download mit DOI (Konto nötig).
4. Vorkommen einer Art ist nicht dasselbe wie ihr Pollen im Kern (Ferntransport, Pollenproduktion): im Modell prüfen.
