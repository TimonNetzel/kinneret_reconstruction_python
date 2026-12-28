# Transferfunktionen je Pollentyp

Stand 28.12.2026. Stufe M0 aus [plan_multiproxy.md](plan_multiproxy.md): Pr(Pollentyp kommt vor | T_ANN, P_ANN).
Die Funktionen sind trainiert und räumlich geprüft, aber **noch nicht im Modell verwendet**. Die Zuordnung der
Pollentypen ist ein **Entwurf und noch nicht vom Autor bestätigt**.

![Transferfunktionen](abbildungen/taxa_transferfunktionen.png)

## Ablauf

```
kinneret-recon taxa-karten <Ordner diss>   # einmalig, liest nur; schreibt _local_data/taxa_karten.npz
kinneret-recon taxa-tf                     # rund 10 s; mit --vergleich zusätzlich das Netz (rund 2 min)
python tools/taxa_tf_abbildung.py
```

| Datei | Inhalt |
| --- | --- |
| [zuordnung_kinneret.toml](../data/taxa/zuordnung_kinneret.toml) | Entwurf Pollentyp → Karten, mit Begründung und Alternativen |
| [transferfunktionen.csv](../data/taxa/transferfunktionen.csv) | Güte und Klimabereiche, auch für die Alternativen |
| `data/taxa/transferfunktionen.npz` | log L auf dem Raster P × T, Parameter, Normierung, Prüfsummen der Quellen |

Quellen (`diss/src/my_reconst/my_ohrid/data/in/climate_data/`): `taxa_distribution_ww.rdata` (283 Karten, 0,5°),
`cru_tann_europe.nc`, `cru_pann_europe.nc` (CRU 1961–1990). Die SHA256-Werte werden beim Einlesen geprüft. Die Karten
beruhen auf veröffentlichten Atlanten und bleiben lokal, weil dieses Repo öffentlich ist; eingecheckt sind nur die
angepassten Funktionen.

## Verfahren

- 10.166 Landzellen im Klimafenster (10,75° W–59,75° O, 25,25–80,25° N), Gewicht nach Fläche.
- Künstliche Absenzen in Klimaten, die im Fenster nicht vorkommen (Idee aus `all_trafo.R`). Das ist eine Annahme:
  Außerhalb des beobachteten Klimas gilt der Pollentyp als fehlend. Kein SMOTE.
- Prüfung mit 5 Teilen aus ganzen 10°-Blöcken, Training nur mit mehr als 100 km Abstand. Bewertet werden nur echte Zellen.
- Verglichen wurden eine logistische Regression mit quadratischen Termen (`glm`, Nische mit genau einem Maximum) und
  ein Netz wie in der Dissertation (`nnet`, 6 Knoten, decay 0,015):

| Mittel über 13 Pollentypen | AUC | Brier-Gewinn | log-loss-Gewinn |
| --- | --- | --- | --- |
| glm (**Standard**) | 0,857 | 0,221 | 0,223 |
| nnet | 0,837 | 0,171 | 0,131 |

Gewinn: Verbesserung gegenüber der bloßen Häufigkeit im Training (0 = keine, 1 = perfekt). Eine Funktion heißt
`ok`, wenn beide Gewinne positiv sind, sonst `schwach`. Die Wahl des Verfahrens beruht auf denselben Prüfdaten.

## Ergebnis für Kinneret

- 13 von 33 Pollentypen haben eine Funktion, 11 davon `ok`. Zusammen 45 % der mittleren Pollensumme, nur `ok`: 32 %.
- **Schwach:** *Quercus ithaburensis* type (12,7 % der Pollensumme) mit den Karten der Sektion Cerris, und *Juglans*.
  Alle sommergrünen Eichen zusammen sind gut vorhersagbar (Brier-Gewinn 0,58), reichen aber bis Skandinavien und
  passen damit schlechter zur Levante.
- *Vitis* ist nur knapp besser als die Häufigkeit.
- **Keine Funktion, nur Levante-Teilkarte (10–21 Zellen):** Amaranthaceae, *Artemisia*, *Sarcopoterium*, *Ceratonia*,
  *Ziziphus*, *Acacia*, *Ephedra fragilis* type. Außerhalb der Teilkarte ist das Vorkommen unbekannt; eine 0 als
  Absenz zu werten, wäre falsch.
- **Keine Karte:** 13 Typen, darunter Poaceae (25,8 %) und Cichorioideae (9,7 %).

**Folge:** Unter den Typen mit nennenswertem Anteil fehlen gerade die Trockenzeiger. In einem Vorversuch (nicht
eingecheckt) hing der rekonstruierte Niederschlagsverlauf stark davon ab, ob die Teilkarten-Taxa mitliefen
(*r* zum Biom-Modell 0,83 mit, −0,14 ohne). Vor dem Einsatz im Modell braucht es deshalb vollständige Karten
mindestens für *Artemisia*, Amaranthaceae und *Sarcopoterium*.

## Datensuche für die Trockenzeiger (28.12.2026)

Explorativ, noch nicht übernommen. Vorkommen: mindestens ein GBIF-Fund in der 0,5°-Zelle. Absenz: kein Fund, obwohl
mindestens 20 Gefäßpflanzenfunde vorliegen (8.073 Zellen). Verfahren und Prüfung sonst wie oben (`glm`).

| Pollentyp aus GBIF | Zellen | AUC | Brier-Gewinn | log-loss-Gewinn | P 5–95 % [mm] |
| --- | --- | --- | --- | --- | --- |
| *Sarcopoterium spinosum* | 248 | 0,92 | 0,07 | 0,30 | 355–1405 |
| *Artemisia*, Steppenarten (*herba-alba*, *sieberi*) | 259 | 0,88 | 0,10 | 0,23 | 105–855 |
| Amaranthaceae, Steppe (*Haloxylon*, *Anabasis*, *Noaea*, *Atriplex halimus*) | 1075 | 0,80 | 0,13 | 0,17 | 80–1955 |
| *Quercus ithaburensis* | 162 | 0,89 | 0,00 | 0,23 | 455–1205 |
| zum Vergleich: *Artemisia*, ganze Gattung | 5440 | 0,77 | 0,27 | 0,18 | 255–2230 |
| zum Vergleich: Amaranthaceae, ganze Familie | 6324 | 0,75 | 0,08 | 0,08 | 155–2205 |

- Mit höheren Schwellen (100 oder 500 Funde) bleiben die Aussagen für die ersten vier Zeilen gleich, der Brier-Gewinn
  schwankt aber (z. B. *Sarcopoterium* 0,06 und 0,23).
- **Schwäche von GBIF:** Von 732 Nahost-Zellen haben nur 383 mindestens 20 Pflanzenfunde. Die Funde liegen überwiegend
  in Israel, bei *A. herba-alba* in Spanien (4.474 von 4.684); Syrien, Irak und Saudi-Arabien sind kaum erfasst.
- Ganze Gattung bzw. Familie sind keine Trockenzeiger. Der Pollentyp umfasst sie aber: Die Beschränkung auf
  Steppenarten ist eine fachliche Annahme für die Levante.

| Quelle | Lizenz | Eignung |
| --- | --- | --- |
| [GBIF](https://www.gbif.org) | je Datensatz CC0, CC BY oder CC BY-NC | Nahost-Funde fast nur CC BY-NC; zum Zitieren Download mit DOI (Konto nötig) |
| [EMPD2](https://doi.org/10.1594/PANGAEA.909130), moderne Pollenproben | CC BY 4.0 | misst den Pollentyp selbst, auch Poaceae und Cichorioideae. Laut Metadaten (GitHub, `meta.tsv`) 6.449 Proben im Fenster, 201 in Nahost, davon 1 in Israel; bei P < 300 mm 161 Proben in 44 Zellen, meist Iran |
| [Atlas Florae Europaeae](https://tietopankki.luomus.fi/the-database-of-atlas-florae-europaeae/) | nicht frei, Anfrage und Gebühr | nur Europa, für die Levante ungeeignet |

**Empfehlung:** GBIF für *Sarcopoterium* und *Quercus ithaburensis* übernehmen, für *Artemisia* und Amaranthaceae
zusätzlich EMPD2 prüfen. Dort zählt nicht das bloße Vorkommen (Ferntransport), sondern ein Mindestanteil; ungetestet.

## Offen

1. Zuordnung durch den Autor bestätigen (`bestaetigt = true`), vor allem *Quercus ithaburensis* type.
2. Trockenzeiger: Datenquelle wählen (Abschnitt Datensuche).
3. Vorkommen einer Art ist nicht dasselbe wie ihr Pollen im Kern (Ferntransport, Pollenproduktion): im Modell prüfen.
