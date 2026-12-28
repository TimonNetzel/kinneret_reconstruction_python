# Klima-Vergleichsreihen

Übernommen am 28.12.2026 mit `tools/proxydaten.py`: nur Spalten ausgewählt und Alter in Jahre umgerechnet, nichts geglättet oder
korrigiert. Jede Datei nennt im Kopf Quelldatei und Prüfsumme. Spalten: `alter_cal_BP` (Jahre), `d18O` (Promille).

| Datei | Inhalt | Herkunft |
|---|---|---|
| `soreq_grant2012.csv` | Soreq-Höhle, δ18O im Höhlenkalk, 0–161 ka, neuere Chronologie | NOAA, [doi:10.25921/mf4a-k406](https://doi.org/10.25921/mf4a-k406); Grant u. a. 2012 |
| `soreq_barmatthews2003.csv` | Soreq-Höhle, δ18O, 0–184 ka, frühere Chronologie | NOAA, [doi:10.25921/8a4v-ac50](https://doi.org/10.25921/8a4v-ac50); Bar-Matthews u. a. 2003 |
| `medstack_wang2010.csv` | Mittelmeer, δ18O planktonischer Foraminiferen, Stack, 0–5,3 Ma in 1000-Jahr-Schritten | PANGAEA, [doi:10.1594/PANGAEA.790006](https://doi.org/10.1594/PANGAEA.790006), CC BY 3.0; Wang u. a. 2010. Datei in `diss`: `paper/isotopes/medstack/datasets/Mediterranean_stack.tab` |

Bei Benutzung die Originalarbeiten zitieren.

## Auffälligkeiten (nicht korrigiert)

- **Die beiden Soreq-Dateien datieren dieselben Messwerte im jüngeren Holozän verschieden.** Zwei lange, wertgleiche Abschnitte
  (0–790 und 1480–5015 Jahre in der Datei von 2003, 92 Werte) liegen bei Grant 2012 um 15 bis 620 Jahre älter, meist um 60 bis
  120 Jahre; die Alter selbst sind dabei weitgehend dieselben, die Werte stehen einige Zeilen später (−5,25 ‰: Alter 0 gegenüber
  450; −5,48 ‰: 1480 gegenüber 2000). Ob das eine neue Datierung oder ein Versehen in einer der Dateien ist, geht aus ihnen nicht
  hervor.
- **Medstack hat im Holozän nur zehn Werte.** Der Stack ist dort das Mittel aus zwei Kernen (KC01B, MD84-641).
- **`diss` enthält Soreq nur geglättet** (`src/my_reconst/dead_sea_reconstruction_R/data/in/speleo_data.rdata`, 500-Jahr-Schritte, ab
  4000 Jahren vor heute über acht Schritte nachlaufend gemittelt). Diese Fassung wird hier nicht benutzt. Die in der Dissertation für
  Kinneret verwendete Reihe (Nummer 105 in `isotope_speleo_other.rdata`) fehlt in `diss`.
