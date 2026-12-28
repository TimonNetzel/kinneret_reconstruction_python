# Taxon-Modell mit mehreren Klima-Referenzen: Kinneret

Stand 28.12.2026. Schritte M2 und M3 aus [plan_multiproxy.md](plan_multiproxy.md). **Methodenentwurf.** Das Verfahren ist gebaut und
in der Simulation geprüft. Die Vergleichsreihen widersprechen sich am See Genezareth beim Niederschlag; eine
Niederschlagskurve lässt sich daraus noch nicht ableiten.

## Was dazugekommen ist

Neben den Pollen gehen drei Vergleichsreihen ein (Daten und Herkunft: [data/proxy](../data/proxy/README.md)):

| Reihe | folgt | Richtung | Fenster | Stützstellen |
|---|---|---|---|---|
| Baumpollenkurve des Kerns | $P$ | viel = feucht | 6,5–9 ka (danach Landnutzung) | 26, alle 100 Jahre |
| Soreq-Höhle, δ18O (Grant u. a. 2012) | $P$ | negativ = feucht | 0–9 ka | 37, alle 250 Jahre |
| Medstack, δ18O (Wang u. a. 2010) | $T$ | negativ = warm | 0–9 ka | 10, alle 1000 Jahre |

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

Weitere Reihen sind ein Eintrag `[[sampler.referenzen]]` in der Konfiguration und eine CSV, keine Code-Änderung.

## Prüfungen

- **Alte Ergebnisse unverändert:** acht Biom- und vier Taxon-Einstellungen bitgleich zum vorigen Kern (Windows), Ausgabe von
  `kinneret-recon katalog` gleich.
- **Likelihood:** stimmt mit einer unabhängigen Matrixrechnung überein, auch mit Lücken; die im Lauf mitgeführte Zielverteilung stimmt
  mit der direkten Rechnung überein (`tests/test_referenzen.py`).
- **Simulation (150 Fälle, Wahrheit und Reihen aus dem Modell):** Die Ränge der wahren Werte sind bei allen 14 geprüften Größen mit der
  Gleichverteilung verträglich (kleinster p-Wert 0,04 bei 14 Tests). Die 95-%-Intervalle enthalten die Wahrheit in 92 bis 98 % der Fälle.
  Der Verlauf wird viel besser wiedergefunden als ohne Reihen: Korrelation von Median und Wahrheit bei $P$ 0,97 statt 0,54, bei $T$ 0,94
  statt 0,62. Das gilt, **wenn** die Reihen dem Klima so folgen, wie das Modell annimmt.
- **Konvergenz:** im Hauptlauf alle 41 Größen mit $\hat{R}$ ≤ 1,01 und ESS ≥ 400; bei den kürzeren Varianten ebenso, außer „ohne
  Medstack“ ($\hat{R}$ 1,014, ESS 267), deren Zahlen daher ungenauer sind.

Zahlen: [Simulation](../reference/vergleiche/multiproxy/simulation.csv), [Varianten](../reference/vergleiche/multiproxy/varianten.csv).

## Ergebnis 1: Baumpollen und Soreq widersprechen sich

![Lauf mit drei Vergleichsreihen](abbildungen/multiproxy_kinneret.png)

Änderung des Niederschlags gegenüber 0–2 ka in mm, Median und 95-%-Intervall (Varianten: 4 × 600 000 Iterationen):

| Lauf | 2–4 ka | 4–6,5 ka | 6,5–9 ka | Korrelation mit Soreq |
|---|---|---|---|---|
| alle drei Reihen (Hauptlauf) | −105 [−331, 131] | −97 [−321, 165] | −114 [−350, 133] | −0,51 [−0,60, 0,42] |
| ohne Soreq | −90 [−287, 13] | −75 [−278, 53] | −98 [−307, 9] | −0,52 [−0,62, −0,04], nicht benutzt |
| **ohne Baumpollen** | **+64 [−20, 201]** | **+75 [1, 250]** | **+87 [3, 229]** | 0,54 [0,11, 0,68] |
| ohne jede Reihe | −28 [−218, 142] | +9 [−179, 218] | −3 [−204, 189] | −0,01 [−0,54, 0,51], nicht benutzt |

- **Ohne die Baumpollenkurve dreht sich das Bild um:** Dann war es vor 2 ka eher feuchter als danach (Intervalle knapp über null), mit ihr eher trockener
  (nicht gesichert). Die Mediane der beiden
  Kurven korrelieren mit −0,90.
- **Der Hauptlauf ist kein Kompromiss, sondern ein Gemisch:** Rund 85 % der Stichproben folgen den Baumpollen und laufen Soreq
  entgegen, rund 15 % folgen Soreq. Seine Mediankurve beschreibt deshalb keinen der beiden Fälle zuverlässig.
- **Der Widerspruch steckt in den Reihen selbst.** Zwischen 6,5 und 9 ka haben Baumpollen und Soreq gegenläufige Verläufe (Korrelation in
  erwarteter Richtung −0,23, mit der Datei von 2003 −0,63; nur 11 Punkte). Soreq zeigt um 7,5 ka seine feuchteste Zeit, die Baumpollen
  zeigen dort ein Minimum. Der erklärte Anteil von Soreq sinkt von 0,5 im Prior auf 0,09 [0,02, 0,31].
- **Alterswahl und Prior ändern das nicht:** Datei von 2003, Schritte von 500 Jahren, Alter ±200 Jahre und ein flacher Prior für $\rho$
  führen alle zum selben Bild. Erst wenn Soreq um 500 bis 750 Jahre jünger wäre, liefen beide Reihen parallel (0,7 bis 0,8). Das ist aus
  elf Punkten nachträglich ausgesucht und kein Beleg für einen Altersfehler.

Mögliche Erklärungen, hier nicht geprüft: Der Wald reagiert verzögert auf mehr Niederschlag oder wird von Feuer und Beweidung klein
gehalten; δ18O in Soreq folgt auch dem Oberflächenwasser des Mittelmeers und nicht nur der Regenmenge; Altersfehler im Kern oder in der
Höhle. Die Baumpollenkurve stammt außerdem aus denselben Proben wie die Pollentypen und ist keine unabhängige Bestätigung.

## Ergebnis 2: Temperatur nur unter Vorbehalt

Mit Medstack war es vor 2 ka wärmer als danach: +1,7 °C [0,2, 3,9] für 2–4 ka, +1,5 [0,1, 3,6] für 4–6,5 ka, +1,9 [0,2, 4,2] für
6,5–9 ka. Das ist in allen Varianten mit Medstack nahezu gleich. Ohne Medstack bleibt kein gesicherter Unterschied (+0,4 bis +0,6 °C, Intervalle von
etwa −3,5 bis +3,5).

Das Ergebnis hängt also an der Annahme, dass Medstack die Temperatur am See anzeigt. Dagegen spricht: Im frühen Holozän macht auch
Süßwasser aus dem Nil (Sapropel S1) das δ18O negativer, vor etwa 7 ka zudem das Schmelzwasser der Eisschilde. Und die Reihe hat nur zehn
Punkte. Als die Pollen Medstack ohne Hilfe vorhersagen sollten, traf der Median die Richtung (Korrelation 0,49 bis 0,64), die Unsicherheit
reicht aber von −0,88 bis 0,89.

## Folgerung

Mehr Reihen machen die Kurve hier nicht genauer, sie legen einen Widerspruch offen. In der Dissertation ging Soreq nur über
Schwankungsmuster (Wavelets) ein, nicht mit dem Verlauf selbst; dort war er so nicht zu sehen.

## Offen

- **Entscheidung des Autors:** Soll die Baumpollenkurve Klima-Referenz für den Niederschlag bleiben? Dafür spricht der Ort (derselbe See),
  dagegen die fehlende Unabhängigkeit von den Pollentypen und eine mögliche Verzögerung des Waldes. Bis dahin beide Fassungen
  nebenstellen, nicht nur den Hauptlauf.
- Medstack: Eisvolumen und Sapropel-Effekt abziehen oder das Fenster auf die Zeit nach 6 ka begrenzen.
- Altersunsicherheit der Reihen im Modell (bisher nur über Verschiebungen geprüft).
- Zweiter Standort (Birkat Ram) als Prüfung, ob der Widerspruch am Kern oder an Soreq liegt.
- Die App zeigt Läufe des Taxon-Modells noch nicht an.
