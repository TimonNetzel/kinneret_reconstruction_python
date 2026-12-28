# Taxon-Modell mit mehreren Klima-Referenzen: Kinneret

Stand 28.12.2026. Schritte M2 und M3 aus [plan_multiproxy.md](plan_multiproxy.md). **Methodenentwurf.** Das Verfahren ist gebaut und
in der Simulation geprüft. Kalibriert wird an Soreq und Medstack; die Baumpollenkurve ist nach Entscheidung des Autors vom 28.12.2026
keine Klima-Referenz mehr und wird nur gezeigt. **Eine belastbare Niederschlagskurve ist das noch nicht:** Sie hängt daran, welcher Reihe
man folgt.

## Was dazugekommen ist

Neben den Pollen gehen zwei Vergleichsreihen ein (Daten und Herkunft: [data/proxy](../data/proxy/README.md)):

| Reihe | folgt | Richtung | Fenster | Stützstellen |
|---|---|---|---|---|
| Soreq-Höhle, δ18O (Grant u. a. 2012) | $P$ | negativ = feucht | 0–9 ka | 37, alle 250 Jahre |
| Medstack, δ18O (Wang u. a. 2010) | $T$ | negativ = warm | 0–9 ka | 10, alle 1000 Jahre |
| Baumpollenkurve des Kerns, **nur zum Vergleich** | $P$ | viel = feucht | 6,5–9 ka (danach Landnutzung) | 26, alle 100 Jahre |

Richtung und Klimagröße sind die der Dissertation. Verglichen wird nur an Stützstellen, die zur Auflösung der Reihe passen. Medstack
zählt also mit seinen zehn echten Werten und nicht mit 181 interpolierten.

**Modell R2.** Je Reihe gilt an den Stützstellen

$$y_i = \mu + \tau\,\bigl[\sigma\sqrt{\rho}\,z_i + \sqrt{1-\rho}\,e_i\bigr]$$

mit der standardisierten Rekonstruktion $z$, der Richtung $\sigma = \pm 1$, dem erklärten Anteil $\rho \sim$ Beta(3, 3) und Abweichungen
$e$, die von Stützstelle zu Stützstelle mit $\phi \sim U(0, 1)$ autokorreliert sind. Anders als im Plan werden Lage $\mu$ und Skala $\tau$
der Reihe nicht vorab durch Standardisieren festgelegt, sondern mitgeschätzt (flache Priors), denn bei stark autokorrelierten kurzen
Reihen weichen Mittel und Streuung der Stichprobe weit von den wahren Werten ab. Eine Reihe liefert nur ihren Verlauf, kein Niveau und keine Spannweite in mm oder °C.

```
kinneret-recon run -c configs/taxa_multiproxy_kinneret.toml
python tools/multiproxy_sbc.py configs/taxa_multiproxy_kinneret.toml           # Simulationsprüfung
python tools/multiproxy_varianten.py configs/taxa_multiproxy_kinneret.toml     # ohne einzelne Reihen
```

Weitere Reihen sind ein Eintrag `[[sampler.referenzen]]` in der Konfiguration und eine CSV, keine Code-Änderung. Mit
`nur_vergleich = true` wird eine Reihe gezeigt, ohne die Rekonstruktion zu beeinflussen.

## Prüfungen

- **Alte Ergebnisse unverändert:** acht Biom- und vier Taxon-Einstellungen bitgleich zum vorigen Kern (Windows), Ausgabe von
  `kinneret-recon katalog` gleich.
- **Likelihood:** stimmt mit einer unabhängigen Matrixrechnung überein, auch mit Lücken; die im Lauf mitgeführte Zielverteilung stimmt
  mit der direkten Rechnung überein (`tests/test_referenzen.py`).
- **Simulation (150 Fälle, Wahrheit und Reihen aus dem Modell):** Die Ränge der wahren Werte sind bei allen 12 geprüften Größen mit der
  Gleichverteilung verträglich (kleinster p-Wert 0,17). Die 95-%-Intervalle enthalten die Wahrheit in 94 bis 97 % der Fälle. Der
  Verlauf wird viel besser wiedergefunden als ohne Reihen: Korrelation von Median und Wahrheit bei $P$ 0,96 statt 0,54, bei $T$ 0,92 statt
  0,62. Das gilt, **wenn** die Reihen dem Klima so folgen, wie das Modell annimmt.
- **Konvergenz:** Hauptlauf: alle 38 Größen mit $\hat{R}$ ≤ 1,01 und ESS ≥ 400. Bei allen Varianten ebenso.

Zahlen: [Simulation](../reference/vergleiche/multiproxy/simulation.csv), [Varianten](../reference/vergleiche/multiproxy/varianten.csv).

## Ergebnis 1: Niederschlag

![Lauf mit Soreq und Medstack](abbildungen/multiproxy_kinneret.png)

Änderung gegenüber 0–2 ka in mm, Median und 95-%-Intervall (Varianten: 4 × 1,8 Mio. Iterationen):

| Lauf | 2–4 ka | 4–6,5 ka | 6,5–9 ka |
|---|---|---|---|
| **Hauptlauf: Soreq und Medstack** | +65 [−21, 207] | +76 [0, 257] | +88 [2, 233] |
| ohne Medstack | +83 [−31, 299] | +103 [−6, 341] | +106 [5, 364] |
| ohne Soreq | −57 [−242, 100] | −19 [−204, 173] | −42 [−238, 140] |
| ohne jede Reihe | −25 [−215, 151] | +10 [−180, 230] | −1 [−202, 204] |
| Soreq, Datei von 2003 | +53 [−86, 175] | +87 [−49, 273] | +93 [−76, 249] |
| Soreq 200 Jahre älter | +55 [−142, 182] | +58 [−120, 224] | +70 [−136, 207] |
| Soreq 200 Jahre jünger | +62 [−145, 192] | +101 [−110, 275] | +85 [−137, 239] |
| flacher Prior für $\rho$ | +41 [−206, 184] | +58 [−168, 248] | +62 [−197, 222] |
| zusätzlich Baumpollen | −103 [−328, 133] | −95 [−318, 165] | −112 [−348, 134] |

- **Hauptlauf: vor 2 ka eher feuchter als danach.** Die Intervalle beginnen knapp bei null oder darunter. Mit der anderen Soreq-Datei, um 200 Jahre
  verschobenen Altern oder einem flachen Prior für $\rho$ schließen sie auch „trockener“ ein. Der Median bleibt in diesen Varianten positiv.
  Gesichert ist der Unterschied also nicht.
- **Der Unterschied kommt von Soreq, nicht aus den Pollen.** Ohne jede Reihe ist er etwa null.
- **Soreq erklärt nur einen Teil:** $\rho$ = 0,25 [0,05, 0,52]. Die feuchteste Zeit in Soreq um 7,5 ka taucht in der Rekonstruktion nicht als
  Gipfel auf; Pollen und Soreq gemeinsam zeigen vor allem den Wechsel um 2 ka.
- **Die Baumpollen widersprechen.** Der Hauptlauf korreliert zwischen 6,5 und 9 ka mit ihnen zu −0,63 [−0,87, 0,83]. Nimmt man sie als
  Referenz hinzu, kehrt sich der Verlauf um: Rund 85 % der Stichproben folgen dann den Baumpollen, 15 % Soreq.
- **Der Widerspruch steckt in den Reihen selbst.** Zwischen 6,5 und 9 ka laufen Baumpollen und Soreq gegeneinander (Korrelation in
  erwarteter Richtung −0,23, mit der Datei von 2003 −0,63; nur 11 Punkte). Erst wenn Soreq um 500 bis 750 Jahre jünger wäre, liefen sie
  parallel (0,7 bis 0,8). Das ist aus elf Punkten nachträglich ausgesucht und kein Beleg für einen Altersfehler.
- **Auch der Standard v3 (Biom-Modell) zeigt den umgekehrten Verlauf** (Korrelation der Mediane −0,58). Er ist an allen Baumpollen kalibriert.
  An der Wintertemperatur, mit der v3 rechnet, liegt das nicht ([Vergleich](temperaturgroesse.md)).

**Warum die Baumpollen keine Referenz mehr sind:** Sie stammen aus denselben Proben wie die Pollentypen und prüfen sie deshalb nicht
unabhängig. Die Entscheidung fiel nach dem ersten Lauf, also in Kenntnis des Widerspruchs. Sie löst ihn nicht auf: Der Wald könnte
verzögert auf mehr Niederschlag reagieren oder durch Feuer und Beweidung klein gehalten worden sein; δ18O in Soreq folgt auch dem
Oberflächenwasser des Mittelmeers und nicht nur der Regenmenge; auch Altersfehler sind möglich. Geprüft ist davon hier nichts.

## Ergebnis 2: Temperatur nur unter Vorbehalt

Vor 2 ka war es wärmer als danach: +1,6 °C [0,2, 3,5] für 2–4 ka, +1,4 [0,1, 3,5] für 4–6,5 ka, +1,8 [0,2, 4,1] für 6,5–9 ka. Ohne Medstack
bleibt kein gesicherter Unterschied (0,5 [−5,0; 3,2] °C; 0,5 [−5,0; 3,5] °C; 0,5 [−5,9; 3,5] °C).

Das Ergebnis hängt also an der Annahme, dass Medstack die Temperatur am See anzeigt. Dagegen spricht: Im frühen Holozän macht auch
Süßwasser aus dem Nil (Sapropel S1) das δ18O negativer, vor etwa 7 ka zudem das Schmelzwasser der Eisschilde. Und die Reihe hat nur zehn
Punkte. Ohne Medstack gerechnet, trifft der Median zwar seine Richtung (Korrelation 0,40), das Intervall reicht aber fast von −0,9 bis 0,9.

## Offen

- Zweiter Standort: gerechnet ([Birkat Ram](birkat_ram.md)). Der Gegenlauf der Baumpollen kommt am Kinneret von *Olea*; ob es vor 2 ka
  feuchter war, entscheidet der zweite Kern nicht.
- Medstack: Eisvolumen und Sapropel-Effekt abziehen oder das Fenster auf die Zeit nach 6 ka begrenzen.
- Altersunsicherheit der Reihen im Modell (bisher nur über Verschiebungen geprüft); sie entscheidet hier mit.
- Die App zeigt Läufe des Taxon-Modells noch nicht an.
