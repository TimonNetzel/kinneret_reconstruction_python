# Netzel-Projekt: kurzer Arbeitsstand

## Stand 31.12.2026, App (Branch `claude/vibrant-franklin-08tieq`, ohne PR)

- **Fertig:** Die App zeigt das Taxon-Modell an Kinneret und Birkat Ram (je sechs Läufe; Birkat Ram nur privat, Zuordnung unbestätigt) und die Ansicht „Woher kommt die Kurve?“ mit Kennzeichen je Änderung
  ([App-Konzept](../app_konzept.md), Abschnitt 14). Das Biom-Modell bleibt unverändert als zweite Gruppe. Die App-Daten liegen im privaten Daten-Repo,
  die öffentliche App enthält sie nicht. Methodenentwurf, keine geprüfte Fossilrekonstruktion.
- **Fertig:** Ansicht „Prüfungen“ mit bestandenen und nicht bestandenen Tests (Inhalt nur in den privaten Daten).
- **Fertig:** Abschluss der App: allgemeiner Titel, Abbildungen im Druckformat (`tools/app_abbildungen.js`). Der Methodentext für die Dissertation liegt als Entwurf im privaten Daten-Repo.
- **Als Nächstes:** Prüfung des Methodentexts durch den Autor. Zusammenführung der Branches nur mit ausdrücklichem Auftrag.

## Stand 28.12.2026 (Branch `claude/taxa-transferfunktionen`, noch ohne PR)

Der Nutzer hat die Priorität geändert: Der bitgenaue Nachbau der alten R-Läufe endet, stattdessen entsteht direkt
die verbesserte Taxon-Methode. #31–#77 bleiben ungemergt als Archiv.

- **Fertig:** Tests laufen unter Windows; Transferfunktionen für 16 Kinneret-Pollentypen trainiert und räumlich
  geprüft, 14 davon brauchbar; Trockenzeiger aus Pollenproben (EMPD2) und GBIF-Funden ([Bericht](../taxa_transferfunktionen.md)).
- **Fertig:** Zuordnung der neun Pollentypen des Hauptlaufs vom Autor bestätigt
  ([Datei](../../data/taxa/zuordnung_kinneret.toml)); *Quercus ithaburensis* aufgenommen, *Olea* wegen Anbau nicht.
- **Fertig (Methodenentwurf):** Taxon-Modell im C++-Kern (`sampler.modell = "taxa"`) mit Kinneret-Lauf
  ([Bericht](../taxa_modell.md)). Alte Biom-Ketten bitgleich, Intervalle in der Simulation zutreffend. Aus den Pollen allein sind
  weder bei P noch bei T Unterschiede zwischen den großen Zeitabschnitten gesichert. Keine geprüfte Fossilrekonstruktion.
- **Fertig (Methodenentwurf):** mehrere Klima-Referenzen mit autokorrelierten Abweichungen ([Bericht](../multiproxy.md)). Der Autor hat am
  28.12.2026 entschieden: kalibriert wird an Soreq und Medstack, die Baumpollenkurve dient nur zum Vergleich. Simulationsprüfung bestanden,
  alte Ketten bitgleich. **Befund:** vor 2 ka eher feuchter als danach, aber nicht gesichert; die Baumpollen widersprechen. Keine geprüfte
  Fossilrekonstruktion.
- **Fertig:** Vergleich Jahres-/Wintertemperatur ([Bericht](../temperaturgroesse.md)). Die Temperaturgröße ändert den Niederschlagsverlauf des
  Taxon-Modells kaum; der Unterschied zum Biom-Modell kommt von der Vergleichsreihe und vom Biom-Modell selbst.
- **Fertig:** Test von P/PET statt Jahresniederschlag ([Bericht](../feuchtegroesse.md)): kein gesicherter Gewinn, deshalb kein Kinneret-Lauf damit.
- **Idee, nicht begonnen:** Sommertrockenheit aus Monatswerten; braucht den Monatsniederschlag (CRU TS 4.00, 55,5 MB).
- **Fertig (Methodenentwurf):** zweiter Standort Birkat Ram im Taxon-Modell ([Bericht](../birkat_ram.md)), noch ohne PR. Der Gegenlauf der
  Kinneret-Baumpollen zu Soreq vor 6,5 ka kommt von *Olea*; ohne *Olea* fehlt der Widerspruch weitgehend, eine Bestätigung von Soreq ist das nicht.
  Birkat Ram widerspricht Soreq nicht, sichert „feuchter vor 2 ka“ aber auch nicht: fünf Proben vor 6,5 ka, abhängig von Klimaanker und
  Eichentyp. Keine geprüfte Fossilrekonstruktion.
- **Fertig (31.12.2026):** Beiträge von Pollen, heutigem Klima und Isotopenreihen getrennt gerechnet, dazu ein Blindtest am heutigen Klima ([Nachtrag](../multiproxy.md#nachtrag-31122026-woher-kommt-der-verlauf)). Blindtest nicht
  bestanden; aus den Pollen allein ist an beiden Seen nichts gesichert, „vor 2 ka wärmer“ hängt an Medstack. Der Autor hat zugestimmt, die beiden Hauptläufe so gekennzeichnet abzuschließen.
- **Fertig:** privates Daten-Repo `TimonNetzel/kinneret_reconstruction_daten` (28.12.2026, vom Autor beauftragt) mit dem Inhalt von `_local_data/`.
  Damit laufen Birkat Ram und das Training der Transferfunktionen ohne `diss`: beide Repos klonen, `einrichten.sh` aus dem Daten-Repo ausführen.
  Unter Windows mit frischen Klonen geprüft, Ergebnisse bitgleich.
- **Fertig:** Rechnen ohne den lokalen PC, für beide Standorte geprüft. Branch gepusht, Tests unter Linux bestanden (Commit `19ea0e5`; der lange Vergleich
  mit dem alten R-Code lief dort nicht). Der volle Kinneret-Lauf dauerte in einer Claude-Cloud-Sitzung 90 s; alle 24 verglichenen Mittel und
  Quantile weichen höchstens 4,3 mm bzw. 0,03 °C vom PC-Lauf ab, 0 von 38 Größen mit Konvergenzproblem.
  Birkat Ram (Sitzung auf dem privaten Daten-Repo, Code dazu geklont): 89 s, 0 von 35 Größen auffällig, alle 24 Werte in den vorher
  festgelegten Grenzen. Größte Abweichung 11,4 mm (erlaubt 15) beim 2,5-%-Quantil des Niederschlags für 6,5–9 ka, sonst höchstens 3,5 mm.
- **Fertig:** Ablage für Ergebnisse im privaten Daten-Repo (`ergebnis_sichern.py`, Ordner `ergebnisse/`; Ablauf für Cloud-Sitzungen in dessen
  `CLAUDE.md`). Aus der Cloud getestet: Beide Hauptläufe (Commit `19ea0e5`) liegen dort auf `main`.
  Cloud-Sitzungen dürfen Ergebnisse dort direkt auf `main` ablegen (Nutzer, 28.12.2026); dieser direkte Weg ist noch nicht erprobt.
- **Wartet auf den Autor:** Freigabe der Rohdaten von Birkat Ram für das öffentliche Repo (bisher nur lokal und im privaten Daten-Repo), Zuordnung der Pollentypen
  ([Entwurf](../../data/taxa/zuordnung_birkat_ram.toml)), Klimaanker (588 mm im Umkreis oder 1042 mm am See).
- **Vorbereitet, nicht begonnen:** Ausweitung auf Europa. Stufenplan (`EUROPA.md`), offene Fragen an den Autor (`OFFENE_FRAGEN.md`) und die dafür nötigen
  Eingaben aus der Dissertation liegen im privaten Daten-Repo; dort geht die Arbeit in einer eigenen Cloud-Sitzung weiter. Gerechnet ist dazu noch nichts.
- **Nicht begonnen:** Totes Meer, Anzeige in der App.

## Früherer Stand

Stand 30.10.2026. Vor Fortsetzung aktuellen PR-/Merge-Stand prüfen.
Ziel: überprüfbare App für taxonbasierte Multiproxy-Klimarekonstruktionen
europäischer Fundstellen, mit belegter Kalibrierung und Unsicherheiten.

| Bereich | Stand |
| --- | --- |
| Moderne Analog-Baseline #18 | Fertig; #18 auf main gemergt. Unveränderte Referenz f9acc16. |
| Erste sieben Artenfunktionen #28 | Fertiger experimenteller Trainingsstand aus Meusel/BfN + WorldClim 2.1; feste Referenz. |
| SMOTE + einfaches Netz #29 | **Berechnet und unabhängig geprüft:** sieben Arten, identische äußere räumliche Tests; deutlich bessere Balanced Accuracy, zugleich schlechtere rohe SMOTE-Wahrscheinlichkeiten im Brier. |
| Historische 279 Funktionen | Nicht wiederhergestellt; keine bitgleiche historische R-/caret-Reproduktion. |
| Taxonverfahren insgesamt | Weitere Taxa, Fossiltyp-Zuordnung, unabhängige Wahrscheinlichkeitskalibrierung und Unsicherheiten offen. |
| Monticchio-P1 | Weiter offen: physischer LGM90D→MON16-Crosswalk samt Korrelationsunsicherheit fehlt. |
| Proben und Quellen aus #26/#27 | Unverändert: 28 numerische Kandidaten, 41 native Nichttreffer, 47 offene Herkunftsfragen. |
| Fossilrekonstruktion / Multiproxy-App | Kein fertiger Gesamtdurchlauf, keine neue fossile Klimakurve und keine P2-Freigabe. Claude betreut CLI/App; Integration #19 in den gemeinsamen Stand übernommen. |

**Fertig:** [SMOTE-/Netzvergleich](./smote_nnet_2026_10_30/README.md),
[PR #29](https://github.com/TimonNetzel/kinneret_reconstruction_python/pull/29),
ursprünglicher Ergebnisbranch `codex/netzel-smote-nnet-comparison`.
Die Ergebnisse aus #18–#29 werden auf ausdrücklichen Nutzerauftrag gemeinsam
auf `main` gesichert ([Integrations-PR #30](https://github.com/TimonNetzel/kinneret_reconstruction_python/pull/30)); [gemeinsame Übergabe](./HANDOFF.md) und
[Integrationsnachweis](./consolidation_2026_10_30/README.md). Vorabdesign veröffentlicht
in `d47129c6b8be8bd5e73701f6137ffb196dab9d91`, bevor neuronale Fits begannen.

Artenmittel der Balanced Accuracy bei Schwelle 0,5: ohne SMOTE 71,64/69,20 %,
mit SMOTE 90,41/89,74 % (5°/10°-Blöcke, 100-km-Puffer). Gewinn in allen 14
Art×Block-Fällen. Flächengewichteter Brier dagegen im Artenmittel 0,03975/0,04438
ohne SMOTE und 0,07747/0,08245 mit SMOTE: Verschlechterung in allen 14 Fällen.
Die vorab vorgesehene Prior-Odds-Diagnose hilft, garantiert aber keine Kalibrierung
und schlägt das Netz ohne SMOTE im Brier nur in zwei von 14 Fällen.

14 vollständige neue Artennetze und alle Foldparameter gespeichert.
198.680 Art-Zell-Labels, 397.360 Testzeilen mit 1.589.440 Wahrscheinlichkeiten,
1.274.548 synthetische Elternpaare und sämtliche 462 Optimierungsstarts separat
geprüft. Zwei vollständige Läufe in allen zehn Ergebnisdateien bytegleich.
Sechs neue Kerntests bestanden. Gemeinsame GIS-/Numerikbibliotheken benannt.

**Aktuell:** Die Klassifikationsverbesserung aus der Dissertation wurde auf den
neuen sieben Arten nachgebildet. Experimentelle Arealindikatoren sind noch
keine validierten fossilen Auftretenswahrscheinlichkeiten. Keine automatische
Variantenübernahme oder Pollentyp-Zuordnung. Die #28-Referenz wird ausdrücklich
am gesperrten Commit `8f02794434f561f5b30228360247935f3c025cc8` bezogen; die ursprünglichen getrennten
PR-Branches enthielten nicht automatisch alle Vorarbeiten. Der gemeinsame
Integrationsstand enthält jetzt alle zwölf PR-Historien.

**Als Nächstes:** neue trainingsinterne Wahrscheinlichkeitskalibrierung mit inneren
räumlichen Teilungen und unabhängiger äußerer Bewertung vorab festlegen; weitere
Arten/Areale und eine belegte Typ–Art-/Gattungs-Zuordnung bearbeiten. Äußere
Testergebnisse dieses PR nicht zur weiteren Optimierung verwenden. Moderne
Kalibrierung kann parallel zur weiterhin offenen Monticchio-Quellenfrage laufen.

Die frühere Merge-Sperre wurde für die Zusammenführung #18–#29 durch den
aktuellen ausdrücklichen Nutzerauftrag aufgehoben. Das ändert keine fachlichen
Freigaben: keine stillen Quellenkorrekturen, Pilotfreigaben oder Autorennachrichten.
Wissenschaftliche Berichte, Quellenregister, Modellparameter und Ergebniswerte
werden unverändert erhalten. Der gemeinsame Einstieg ist [HANDOFF.md](./HANDOFF.md).
