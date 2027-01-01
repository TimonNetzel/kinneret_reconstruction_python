# Birkat Ram als zweiter Standort: Liegt der Widerspruch am Kinneret-Kern?

Stand 28.12.2026. **Methodenentwurf**, keine geprüfte Fossilrekonstruktion. Die Zuordnung der acht Pollentypen
hat der Autor am 01.01.2027 bestätigt.

Anlass: Am Kinneret laufen vor 6,5 ka die Baumpollen und das Soreq-δ18O gegeneinander ([Bericht](multiproxy.md)). Birkat Ram (Golan,
940 m, rund 50 km weiter nördlich) wird hier mit demselben Taxon-Modell gerechnet, um zu prüfen, ob das am Kinneret-Kern oder an den
Vergleichsreihen liegt.

## Ergebnis in Kürze

- **Der Gegenlauf der Baumpollen am Kinneret kommt von den Oliven.** *Olea* steigt dort zwischen 7,4 und 6,5 ka stark an, vermutlich durch
  Anbau. Ohne *Olea* laufen die Baumpollen nicht mehr gegen Soreq, stützen Soreq aber auch nicht. Als
  Hinweis auf einen Fehler in Soreq taugt der Gegenlauf damit nicht; ein kleiner Rest des Widerspruchs bleibt (siehe Rekonstruktion).
- **Birkat Ram widerspricht Soreq nicht**, wenn man die veröffentlichte Chronologie nimmt. Das stützt sich auf nur fünf Proben und ein 14C-Alter.
- **„Vor 2 ka feuchter“ bestätigt der zweite Kern nicht.** Ohne Vergleichsreihe zeigt Birkat Ram zwar +96 bis +130 mm, aber alle Intervalle enthalten
  null, und mit dem Niederschlag am See als Anker oder ohne *Quercus ithaburensis* dreht das Vorzeichen. Der Bezug 0–2 ka ist dort außerdem durch
  Rodung geprägt.

- **Nachtrag 31.12.2026: Aus den Pollen allein ist auch hier nichts gesichert.** Dass es vor 2 ka wärmer war, ergibt sich nur mit Medstack (6,5–9 ka: +2,2 °C [0,3; 5,5], nur Pollen +1,8 °C [−2,6; 6,8]). Werden Soreq oder Medstack
  zurückgehalten, trifft das Modell sie nicht. Den Blindtest am heutigen Klima bestehen die acht Pollentypen nicht ([Zahlen](multiproxy.md#nachtrag-31122026-woher-kommt-der-verlauf)).

![Baumpollen beider Kerne, Soreq und Änderung des Niederschlags](abbildungen/birkat_ram.png)

## Daten

Alle Quelldateien liegen im Dissertationsordner unter `src/my_reconst/my_birkat_ram/data/` und wurden nur gelesen:

| Datei | Inhalt |
|---|---|
| `in/core/pollen_counts_composite.csv` | Kompositprofil: Kern 1999 (Neumann u. a. 2007) bis 525,5 cm, Kern 2010 (Schiebel 2013) ab 539 cm |
| `in/core/pollen_counts_epd_taxanomy.csv` | Kern 1999, alle Pollentypen |
| `in/core/pollen_counts2.csv` | Kern 2010 |
| `out/age_depth/age_depth_218.*`, `age_depth_99.*` | Stichproben zweier Bacon-Läufe |

**Die Rohdaten sind nicht im Repo.** Es sind Zählungen Dritter; ob sie öffentlich sein dürfen, ist ungeklärt. Umgewandelte Daten liegen
nur lokal in `_local_data/` und im privaten Repo `kinneret_reconstruction_daten`. Im Repo stehen Zeitmittel, Korrelationen und die geglätteten Baumpollenkurven der Abbildung.

145 Proben von 2,5 bis 703 cm. Auf 0–2, 2–4, 4–6,5 und 6,5–9 ka entfallen 67, 43, 29 und **nur 5** Proben. Darunter beginnt eine
Schichtlücke, die Rekonstruktion endet deshalb mit der untersten Probe.

**Altersmodell:** Bacon-Lauf 218 (IntCal20). Er setzt 539 cm auf 6459 und 703 cm auf rund 9570 cal BP, wie die beiden Arbeiten. Vor 6,5 ka
hängt er an einem einzigen 14C-Alter in 703 cm. Zwei Punkte sind dem Autor vorzulegen:

- Das Skript `main_v1.2.R` der Dissertation lädt ein älteres Altersmodell, das 542 cm auf 8675 cal BP setzt. Hier ist es nicht verwendet.
  Zur Prüfung läuft der ältere Bacon-Lauf 99 mit; er setzt 703 cm auf rund 15.300 Jahre und passt damit nicht zum dortigen 14C-Alter.
- KIA-11667 steht bei Neumann und Schiebel mit 2685, in der Bacon-Eingabe mit 2680 Jahren. Nicht korrigiert.

**Die beiden Kerne sind im Überlappungsbereich nicht gleich:** Baumpollen im Mittel 49 gegen 67 %, *Quercus calliprinos* 8,4 gegen 16,8 %.
An der Nahtstelle bei 539 cm, also gerade bei 6,5 ka, ist ein künstlicher Sprung möglich. Deshalb gibt es auch Läufe mit jedem Kern allein.

## Zuordnung der Pollentypen

[Datei](../data/taxa/zuordnung_birkat_ram.toml), für die acht Typen des Hauptlaufs am 01.01.2027 vom Autor bestätigt. Transferfunktionen und Karten sind die des Kinneret-Laufs.
Dazu gehören drei Festlegungen:

- ***Quercus ithaburensis*:** Der Pollentyp umfasst alle laubwerfenden Eichen. Auf 940 m kommt auch *Q. boissieri* in Frage. Der Typ macht vor
  2,5 ka meist mehr als die Hälfte der Pollen aus, und seine Transferfunktion ist als „schwach“ eingestuft. Sie beruht weiter nur auf *Q. ithaburensis*; mit der Karte aller
  laubwerfenden Eichen ist auch die höhere Temperatur vor 2 ka nicht mehr gesichert (6,5–9 ka, mit Soreq und Medstack: +1,8 °C [−5,8; 4,9]).
- ***Plantago*:** nur *P. lanceolata*, weil der Kern 2010 nur diesen Typ nennt.
- ***Sarcopoterium*:** fehlt im Kern 2010 und deshalb im Hauptlauf. Er rechnet mit acht statt neun Typen; zum Vergleich läuft auch Kinneret mit
  denselben acht.

## Klimaanker

`cru-prior --standort birkat_ram --temperatur ann` ergibt 16,21 ± 1,20 °C und 587,7 ± 50,1 mm (CRU, 50 km Umkreis wie bei Kinneret). Am See selbst fallen nach
Schiebel (2013) 1042 mm, am Kinneret 400 mm. Der Umkreis glättet das steile Gefälle am Hermon weg. Eine Variante rechnet deshalb mit den
örtlichen Werten (Standardabweichung 10 % angenommen).

## Pollensignale ohne Klimamodell

Korrelation der Baumpollen mit Soreq in erwarteter Richtung (positiv = gleicher Verlauf), 6,5–9 ka, 11 Punkte alle 250 Jahre:

| Kurve | Soreq (Grant 2012) | Soreq (Bar-Matthews 2003) |
|---|---|---|
| Kinneret, alle Baumpollen | −0,23 | −0,63 |
| Kinneret ohne *Olea* | +0,23 | −0,06 |
| Birkat Ram, alle Baumpollen | +0,54 | +0,41 |
| Birkat Ram, Bacon-Lauf 99 | −0,62 | −0,80 |

- **Der Gegenlauf am Kinneret kommt von *Olea*.** Der Olivenanteil steigt dort von 1–4 % vor 7,4 ka auf 22–31 % zwischen 7,0 und 6,5 ka, genau
  während Soreq trockener wird. Die übrigen Baumpollen bleiben bei 18–29 %. Schiebel (2013, Abschnitt 6.4.2) deutet den Olivenanstieg als Anbau und
  hält ihn vor rund 6500 cal BP für unwahrscheinlich. Die Alter an dieser Stelle des Kinneret-Kerns könnten also zu hoch sein.
- **Ohne *Olea* fehlt der Widerspruch, eine Übereinstimmung ist es aber auch nicht.** Die Korrelation liegt um null.
- **Rechenfalle:** Zieht man *Olea* nur vom Zähler ab, ergeben sich am Kinneret +0,49 und +0,53. Das ist zum großen Teil künstlich, weil viele Olivenpollen die Anteile
  aller anderen Bäume drücken. Hier zählt *Olea* deshalb auch in der Pollensumme nicht mit.
- **Birkat Ram läuft mit Soreq, aber auf dünner Grundlage:** fünf Proben, und mit dem Bacon-Lauf 99 kehrt sich das Vorzeichen um. Elf
  Stützstellen aus fünf Proben sind keine elf unabhängigen Punkte.
- Der Blick auf *Olea* entstand nach Kenntnis der Ergebnisse. Der Autor hatte den Typ aber schon vorher wegen des Anbaus aus dem Modell genommen.

## Rekonstruktion

Niederschlag gegenüber 0–2 ka in mm, Median und 95-%-Intervall (4 × 1,8 Mio. Iterationen):

| Lauf | 2–4 ka | 4–6,5 ka | 6,5–9 ka |
|---|---|---|---|
| Kinneret, ohne Reihe | −25 [−215, 151] | +10 [−180, 230] | −1 [−202, 204] |
| **Birkat Ram**, ohne Reihe | +96 [−82, 370] | +122 [−85, 443] | +130 [−132, 466] |
| Kinneret, Soreq + Medstack | +65 [−21, 207] | +76 [0, 257] | +88 [2, 233] |
| **Birkat Ram**, Soreq + Medstack | +152 [−13, 395] | +181 [−3, 468] | +216 [−91, 501] |
| Kinneret, nur Baumpollen | −66 [−255, 36] | −51 [−250, 77] | −74 [−277, 30] |
| **Birkat Ram**, nur Baumpollen | +94 [−58, 354] | +125 [−43, 426] | +115 [−83, 430] |

Temperatur gegenüber 0–2 ka in °C:

| Lauf | 2–4 ka | 4–6,5 ka | 6,5–9 ka |
|---|---|---|---|
| Kinneret, ohne Reihe | +0,9 [−1,7; 3,4] | +0,8 [−1,9; 3,5] | +0,8 [−2,3; 3,6] |
| **Birkat Ram**, ohne Reihe | +1,0 [−2,0; 4,5] | +1,3 [−2,3; 5,4] | +1,2 [−2,9; 5,6] |
| Kinneret, Soreq + Medstack | +1,6 [0,2; 3,5] | +1,5 [0,1; 3,6] | +1,8 [0,3; 4,2] |
| **Birkat Ram**, Soreq + Medstack | +1,4 [0,2; 4,1] | +1,5 [0,2; 4,7] | +2,1 [0,4; 5,4] |

**Bezugszeit ohne die großen Rodungen.** Neumann u. a. (2007) und Schiebel (2013, Abschnitt 6.4.3) führen den Einbruch der laubwerfenden Eichen am Birkat Ram
auf Rodung in hellenistischer Zeit zurück. *Q. ithaburensis* fällt von 57 % (2–4 ka) auf 4 % (0–2 ka). Der Bezug 0–2 ka misst dort also
zum großen Teil Landnutzung. 6,5–9 ka gegenüber 2,5–6,5 ka, in mm:

| Lauf | Kinneret (8 Typen) | Birkat Ram |
|---|---|---|
| ohne Reihe | −5 [−52, 52] | −1 [−95, 88] |
| Soreq + Medstack | +10 [−23, 47] | +15 [−87, 133] |
| nur Baumpollen | −19 [−55, −1] | −12 [−83, 24] |

Diese zweite Bezugszeit kam erst nach den ersten Läufen hinzu. Auch in ihr gibt es Olivenanbau, aber keinen vergleichbaren Einbruch.

- **Ohne Reihe sind die Unterschiede an keinem der beiden Standorte gesichert**, bei Niederschlag wie Temperatur. Auch zwischen den Kernen ist kein Unterschied gesichert
  (Birkat Ram minus Kinneret mit acht Typen, 6,5–9 ka: +123 [−207, 504] mm).
- **Mit Soreq und Medstack** zeigen beide mehr Niederschlag vor 2 ka. Das ist zu erwarten, weil beide an dieselben Reihen angepasst sind.
- **Nur mit Baumpollen** laufen die Standorte auseinander: Kinneret eher trockener, Birkat Ram eher feuchter. Nimmt man am Kinneret *Olea* heraus, wird auch
  dort der Median positiv (+34 [−69, 195] mm für 6,5–9 ka).
- **Gegenüber 2,5–6,5 ka** ist ohne Reihe an beiden Orten kein Unterschied zu sehen. Am Kinneret ergibt die Baumpollenkurve hier etwas *weniger* Regen vor
  6,5 ka, auch ohne *Olea* (−20 [−56, −2] mm, neun Typen), Soreq dagegen eher etwas mehr (+10 [−23, 47] mm). Ein kleiner Rest des Widerspruchs bleibt also.

## Prüfvarianten für Birkat Ram und Kinneret

Niederschlag gegenüber 0–2 ka in mm:

| Lauf | Kalibrierung | 2–4 ka | 4–6,5 ka | 6,5–9 ka |
|---|---|---|---|---|
| Kinneret mit denselben acht Typen | nur Baumpollen | −19 [−153, 65] | −8 [−116, 118] | −29 [−156, 63] |
| Kinneret, Baumpollen ohne *Olea* | nur Baumpollen | +26 [−76, 174] | +63 [−45, 251] | +34 [−69, 195] |
| Kinneret, Baumpollen alle 500 Jahre | nur Baumpollen | −32 [−236, 109] | +5 [−194, 178] | −22 [−225, 135] |
| Kinneret, Anker 400 mm | ohne Reihe | −31 [−203, 126] | +3 [−174, 208] | −6 [−196, 183] |
| Birkat Ram, nur Kern 1999 | ohne Reihe | +95 [−93, 369] | +123 [−98, 445] | – |
| Birkat Ram, nur Kern 2010 | ohne Reihe | +98 [−71, 365] | +107 [−78, 403] | +113 [−132, 438] |
| Birkat Ram, Bacon-Lauf 99 | ohne Reihe | +89 [−95, 360] | +127 [−93, 463] | +95 [−127, 400] |
| Birkat Ram, Anker 1042 mm | ohne Reihe | −42 [−285, 197] | −31 [−313, 244] | −73 [−395, 253] |
| Birkat Ram, Anker 1042 mm | Soreq + Medstack | −18 [−223, 220] | −11 [−233, 262] | −160 [−453, 272] |
| Birkat Ram ohne *Q. ithaburensis* | ohne Reihe | −29 [−116, 19] | −18 [−123, 49] | −63 [−282, 151] |
| Birkat Ram ohne *Q. ithaburensis* | Soreq + Medstack | +14 [−81, 56] | +24 [−74, 71] | +43 [−291, 144] |
| Birkat Ram, Karte aller laubwerfenden Eichen | ohne Reihe | +231 [−63, 792] | +278 [−61, 932] | +308 [−119, 1004] |

- **Birkat Ram hängt am Anker.** Mit 1042 mm liegt der Median bei allen drei Zeitfenstern unter null, selbst mit Soreq und Medstack.
- **Birkat Ram hängt an einem Pollentyp.** Ohne *Q. ithaburensis* verschwindet die Zunahme. Mit der Karte aller laubwerfenden Eichen wird sie
  größer, zugleich wird es 3 bis 4 °C kälter: Die Karte entscheidet mit, was die Eichen anzeigen.
- **Am Kern und am Altersmodell hängt der Vergleich mit 0–2 ka kaum**, der Verlauf vor 6,5 ka (siehe oben) dagegen sehr.
- **Auch die Abtastung zählt:** Mit Stützstellen alle 500 statt 100 Jahre schrumpft die Abnahme am Kinneret von −74 auf −22 mm. Dichte Stützstellen geben
  der geglätteten Pollenkurve vermutlich mehr Gewicht, als sie an unabhängiger Information hat.

## Was offen bleibt

- **Kein unabhängiger Beleg aus dem Vergleich mit Soreq und Medstack:** Beide Standorte nutzen dieselben Reihen.
- **Die Feuchte vor 6,5 ka bleibt am Kinneret umstritten.** Schiebel (2013, Abschnitt 6.4.1) deutet die wenigen Mittelmeerbäume dort als Trockenheit, gestützt auf
  niedrige Stände des Toten Meeres zwischen 9 und 7 ka, und nimmt an, dass Birkat Ram davon nicht betroffen war. Das spräche gegen die
  übliche Lesart von Soreq als Regenmenge. Dieser Vergleich entscheidet das nicht.
- **Alter:** Beide Kerne sind vor 6,5 ka schwach datiert; Altersunsicherheit der Reihen ist nicht im Modell.
- **Entscheidungen des Autors:** Freigabe der Rohdaten, Klimaanker (588 oder 1042 mm).

## Prüfungen

- Kompositprofil und EPD-Tabelle stimmen in 13 Spalten bei allen 138 gemeinsamen Proben überein.
- Alter je Tiefe weichen höchstens 0,5 Jahre von den Tabellen ab, die Bacon selbst abgelegt hat.
- Alte Kinneret-Ergebnisse sind unverändert: Die Läufe ergeben dieselben Werte wie im [Kinneret-Bericht](multiproxy.md), und die Ausgabe von
  `kinneret-recon katalog` ist gleich geblieben. Der C++-Kern wurde nicht geändert.
- Konvergenz: Hauptlauf Birkat Ram (4 × 2 Mio. Iterationen) $\hat{R}$ ≤ 1,0004 und ESS ≥ 6155. Alle 34 Vergleichsläufe $\hat{R}$ ≤ 1,008 und
  ESS ≥ 802.

Zahlen: [Läufe](../reference/vergleiche/birkat_ram/laeufe.csv), [Pollenanteile](../reference/vergleiche/birkat_ram/pollen.csv),
[Vergleich mit Soreq](../reference/vergleiche/birkat_ram/reihen.csv).

## Nachrechnen

```
python tools/birkat_ram_daten.py <Ordner diss>
kinneret-recon run -c configs/taxa_multiproxy_birkat_ram.toml
python tools/standort_vergleich.py 1800000 reference/vergleiche/birkat_ram
python tools/standort_abbildung.py reference/vergleiche/birkat_ram/laeufe.csv docs/abbildungen/birkat_ram.png
```

Die Variante „alle laubwerfenden Eichen“ braucht eine zusätzliche Karte: in einer lokalen Kopie von `data/taxa/zuordnung_kinneret.toml` bei *Quercus ithaburensis*
`quelle` löschen, die Karten `["Quercus deciduous", "Quercus Ithaburensis"]` eintragen und `kinneret-recon taxa-tf _local_data/zuordnung_laubeichen.toml -o
_local_data/transferfunktionen_laubeichen.npz` rechnen.

Quellen: Neumann u. a. (2007), *Holocene vegetation and climate history of the northern Golan heights*; Schiebel (2013), Dissertation Universität
Bonn.
