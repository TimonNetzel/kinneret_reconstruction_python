# App-Konzept: Rekonstruktion und Sensitivitätsanalyse im Browser

Stand: 28.10.2026. Grundlage für die Entwicklung der App. Die Antworten des Autors vom 28.10.2026 sind
eingearbeitet (Abschnitt 1). Schritte 1 bis 4 sind umgesetzt (Abschnitte 7, 9, 10 und 12). Vor dem Weiterarbeiten außerdem
`docs/projektstand.md` lesen.

## 1. Rahmen (vom Autor festgelegt)

| Frage | Festlegung |
|---|---|
| Nutzer | nur der Autor, lokal |
| Rechnen | vorerst nur **fertige Läufe anzeigen**; Läufe werden per Kommandozeile gerechnet |
| Plattform | Browser, optimiert für **PC und Handy** (Handy: **Android**) |
| Offline | Die App läuft **ohne Netz** (28.10.2026): auf dem PC als Ordner per Doppelklick auf `index.html` (kein Server nötig), auf dem Handy als **eine einzige HTML-Datei** zum Kopieren. Keine Abhängigkeiten aus dem Netz (Bibliotheken im Repo). Dazu Manifest und Service Worker, damit sie über `localhost` oder HTTPS auch als installierbare Web-App (PWA) offline läuft |
| Sprache | Oberfläche **Deutsch und Englisch** (umschaltbar) |
| Inhalt | **alle bisherigen Läufe** und künftige; die App muss in weiteren Sitzungen **leicht erweiterbar** sein (Ansichten, Läufe, Faktoren) |
| Standorte | **leicht für weitere Standorte erweiterbar** |
| Vergleichsdaten (Overlay) | noch keine Daten; nur eine Schnittstelle vorsehen, nicht bauen |
| Abbildungsexport | im Format der Zeitschrift *Climate of the Past* (Copernicus) |
| Kulturbäume | „AP ohne Kulturbäume“ als **Variante** anbieten; Standard bleibt v3 (Begründung: Prüfbericht 3.11, die Einordnung von *Olea* im Mittelholozän ist fachlich offen) |

## 2. Architektur

Rechnen und Anzeigen sind getrennt. Ein Lauf dauert 4–11 min, eine Ansicht muss sofort reagieren.

```
configs/*.toml ──kinneret-recon run──▶ results/<lauf>/ (Ketten, ~60 MB)
                                            │
                          kinneret-recon app-daten  (neu)
                                            ▼
                     reference/laeufe/<lauf>/app.json (klein, im Repo)
                                            │
                          kinneret-recon app  (neu)
                                            ▼
                         App im Browser (PC und Handy)
```

1. **Lauf-Katalog.** Jeder Lauf ist ein Ordner mit `config.toml`, `meta.json` und Ergebnissen. Neu
   kommt eine **Beschreibung je Lauf** hinzu (z. B. `lauf.toml`): Titel und Kurzbeschreibung (de/en),
   Standort, Rolle (Referenz, Sensitivität, Validierung, Experiment), Basislauf, Faktor und Stufe (z. B.
   Faktor „CRU-Radius“, Stufe „25 km“). So kann die App Läufe gruppieren und Sensitivitäten automatisch
   zusammenstellen.
2. **Kompakte Zusammenfassung je Lauf** (`app.json` oder `app.npz`, Ziel < 1 MB, im Repo). Enthält alles,
   was die Ansichten brauchen: Quantile von T und P je Alter und Tiefe (Mittelwert und Mischverteilung),
   Dichten der Mischverteilung auf einem groben Raster, Biomanteile, AP-Kurve, Quantile der
   Taxa-Gewichte, R², T0/P0, CI-Verhältnisse, Diagnostik. Die großen Ketten bleiben außerhalb des Repos.
3. **Faktor-Register im Code.** Jeder Sensitivitätsfaktor ist ein Eintrag (Schlüssel, Bezeichnung de/en,
   Konfigurationsfeld, Stufen, Gruppe). Ein neuer Faktor ist ein neuer Eintrag plus Läufe, keine neue
   Ansicht.
4. **Standort-Register.** Ein Standort ist ein Ordner mit Kerndaten, Altersmodell, Transferfunktion,
   Koordinaten, Seehöhe und den Einstellungen für den CRU-Prior (umgesetzt in Schritt 5, Abschnitt 13:
   `data/in/standort.toml`). Die App zeigt einen Standort-Wähler, sobald es mehr als einen gibt.
5. **Overlay-Schnittstelle** (nur vorsehen): CSV mit Alter, Wert, Unsicherheit, Einheit, Quelle; wird
   auf der Zeitachse über die Rekonstruktion gelegt.

**Technik (entschieden 28.10.2026, Abschnitt 8):** statische, offline-fähige Web-App. Ursprünglicher
Vorschlag: Da vorerst nur angezeigt wird, genügt eine **statische Web-App**: `kinneret-recon app` erzeugt aus dem Katalog einen Ordner mit HTML, JS und den
Zusammenfassungen und startet einen kleinen lokalen Server. Das Handy greift über das heimische WLAN
darauf zu (oder der Ordner wird aufs Handy kopiert). Diagramme mit Plotly.js oder ECharts (interaktiv,
responsiv). Vorteile: volle Kontrolle über das responsive Layout, keine Serverlogik, später leicht um
ein Backend (Läufe starten) erweiterbar. Alternative: Python-Frameworks wie Panel, Dash oder Streamlit
(schneller gebaut, auf dem Handy aber weniger gut gestaltbar).

## 3. Ansichten

1. **Rekonstruktion:** T und P über Alter oder Tiefe, Median mit 50- und 95-%-Bändern; Mischverteilung
   als Dichte statt Quantilen (sonst irreführend, Prüfbericht 3.10). Darunter AP-Kurve und Biomanteile.
   Verknüpft: Detail zu einem Alter mit Biomanteilen, Spektrum und Verteilung von T und P dort (seit 29.10.2026
   über eine Auswahl, Antippen zeigt nur die Werte; Abschnitt 13, „Gesten“).
2. **Sensitivität (Kern der App):** Basislauf wählen, Varianten überlagern; Differenz zur Basis über
   das Alter; Übersicht je Faktor mit Niveau-Verschiebung, Änderung des IQR und Korrelation der
   Anomalien (wie die Tabellen in Prüfbericht 3.8–3.11). Faktoren gruppiert, z. B.:
   - Sampler-Korrekturen (Original, A–C, Standard)
   - Prior der Taxa-Gewichte (Dir(0,5), Dir(1), Dir(2), hierarchisch)
   - Prior des rezenten Klimas (Paper, Gitterpunkt, enge Sd, CRU 25/50/100 km)
   - R²-Prior (0,25 / 0,5 / 0,75; Beta(2,62; 2,62))
   - Baumpollenkurve (mit/ohne Kulturbäume, Kalibrierung 4–9 ka)
   - Modellform (Mittelwert/Mischverteilung, N_t als Prior, Trunkierung 5/95 % gegen 1/99 %)
3. **Taxa-Gewichte:** je Lauf und im Vergleich, mit Prior-Median.
4. **Transferfunktionen:** Klimaräume der Biome, CI-Verhältnis Posterior/Prior.
5. **Diagnostik** (eingeklappt): R̂, ESS, Akzeptanz, Spuren.
6. **Lauf-Steckbrief:** Einstellungen, Methodentext (aus `report.py`), Code-Stand, Laufzeit.
7. **Export:** Abbildungen als PDF, SVG und PNG im Copernicus-Format, CSV der angezeigten Daten (umgesetzt in
   Schritt 4, Abschnitt 12).

**Gestaltung:** eine Farbe je Lauf über alle Ansichten, farbsehschwächen-tauglich; Hell- und
Dunkelmodus; auf dem Handy eine Spalte mit Reitern, auf dem PC Seitenleiste plus Diagramme;
Erklärungen zu Optionen als aufklappbare Hinweise (de/en).

## 4. Läufe

**Bestand** (24 Konfigurationen in `configs/`, Ergebnisse in `reference/laeufe/`): Original, A–C, E,
F1/F2, G, H25/H75, I25/I75, K, L, M (3), O (3), P (2), Standard v2, Standard v3, Mischverteilung v2 und
v3.

**Wichtig:** Im Repo liegen je Lauf nur Quantil-Tabellen und Diagnostik. Für Gewichte,
Mischverteilungsdichten und Transferfunktionen braucht die App die vollständigen Ergebnisse. Die neue
Sitzung muss die Läufe daher neu rechnen und daraus die kompakten Zusammenfassungen erzeugen
(Batch-Befehl vorsehen). Geschätzte Rechenzeit auf 4 Kernen: etwa 2 h im Hintergrund (v2-basierte Läufe
je ~4 min, v3-basierte je ~11 min, Original-Läufe je ~1 min). Mit gleichem Code-Stand sind die Läufe
bitgleich zu den bisherigen.

**Erweiterungen für das Anbieten von Läufen:**

- Voreinstellungen für einen Klick (Original, v2, v3, v3 ohne Kulturbäume, CRU-Radien, R²-Prior).
- Sensitivitäts-Entwurf: Faktoren und Stufen wählen, Konfigurationen erzeugen („ein Faktor nach dem
  anderen um den Standard“ als Vorgabe, volles Raster optional). Vorerst als Kommandozeile, später in
  der App.
- Fingerabdruck je Konfiguration, damit gleiche Läufe nicht doppelt gerechnet werden.
- Auswertungsvarianten ohne neues Sampling (Mittelwert/Mischverteilung, Quantil-Methode).
- Prior-Referenzlauf kürzen (halbiert die Laufzeit der v3-Läufe; offener Punkt im Projektstand).

## 5. Vorgeschlagene Reihenfolge

1. Lauf-Beschreibungen (`lauf.toml`), Faktor-Register, kompakte Zusammenfassung, Batch-Befehl; alle
   Läufe neu rechnen und Zusammenfassungen ins Repo.
2. App-Grundgerüst (statisch, responsiv, de/en) mit Rekonstruktion und Sensitivität.
3. Taxa-Gewichte, Transferfunktionen, Diagnostik, Steckbrief.
4. Abbildungsexport im Copernicus-Format.
5. Standort-Register (Kinneret als erster Standort).
6. Später: Läufe aus der App starten, Overlays.

## 6. Offene Entscheidungen

- ~~Technik~~: statische, offline-fähige Web-App mit Plotly.js (Abschnitt 8).
- ~~Format der Zusammenfassung und Rasterauflösung~~: entschieden in Schritt 1 (Abschnitt 7): JSON, Raster
  T −10…30 °C in 0,5 °C und P 0…1500 mm in 20 mm.
- ~~Zugriff vom Handy~~: Android, eine kopierte HTML-Datei (offline); über das WLAN optional
  (`kinneret-recon app --serve`).

## 7. Umsetzung Schritt 1 (28.10.2026)

**Lauf-Katalog.** Jeder Lauf ist ein Ordner `reference/laeufe/<id>/` mit `lauf.toml`; die `id` ist der
Ordnername. Felder:

| Feld | Bedeutung |
|---|---|
| `config` | Konfiguration, z. B. `"configs/o_cru_r25.toml"` |
| `standort` | Schlüssel im Standort-Register (`"kinneret"`) |
| `rolle` | `referenz`, `variante`, `sensitivitaet`, `validierung` oder `experiment` |
| `basis` | Basislauf (optional); die Konfiguration darf von ihm nur in den Feldern des Faktors und in Laufzeit-Feldern (Länge, Burn-in, Ausdünnung, Seed) abweichen |
| `faktor`, `stufe` | Schlüssel im Faktor-Register; die Konfiguration muss die Werte der Stufe haben |
| `quelle` | Abschnitt im Prüfbericht |
| `[titel]`, `[beschreibung]` | je `de` und `en`; der Titel dient als Legende |
| `[hinweis]` | optional, je `de` und `en` (z. B. „Kette hängt“) |

`kinneret-recon katalog` prüft alle Regeln. Der Katalog umfasst 27 Läufe: die 24 bisherigen Konfigurationen,
das Original (`configs/original.toml`, gleichwertig zu `--legacy`) und die beiden Mischverteilungen
(`configs/n_mixture_v2.toml`, `configs/v3_mixture.toml`). Standard v3 hat den neuen Ordner
`reference/laeufe/standard_v3/`. Nicht im Katalog ist `reference/laeufe/standard`: derselbe Lauf wie
`standard_aktuell` (Standard v2) mit einem älteren Code-Stand.

**Faktor-Register** (`FAKTOREN` in `src/kinneret_recon/katalog.py`): Schlüssel, Gruppe, Bezeichnung und
Beschreibung (de/en), erlaubte Konfigurationsfelder und Stufen mit ihren Werten. Faktoren: `standardversion`,
`korrekturen`, `gewichte_prior`, `klima_prior`, `r2_prior`, `ap_taxa`, `kalibrierung_alter`,
`rekonstruktion`, `tf_prior`, `tf_grenzen` (Gruppen wie in Abschnitt 3). Die Stufe jedes Laufs für jeden
Faktor wird aus seiner Konfiguration bestimmt; so steht z. B. Standard v2 automatisch als Stufe „Dir(0,5)“
in der Reihe der Gewichte-Priors.

**Fingerabdruck.** Prüfsumme der wirksamen Einstellungen (Prior des rezenten Klimas aus den Eingangsdaten
aufgelöst) und der Eingangsdaten. Ein zweiter Fingerabdruck nur über die Sampler-Einstellungen erkennt Läufe
mit gleichen Ketten (Mittelwert/Mischverteilung, `c_hastings_gamma`/`standard_aktuell`); `batch` sampelt sie
nur einmal.

**Befehle:** `kinneret-recon katalog`, `kinneret-recon batch` (fehlende oder veraltete Läufe rechnen, dann
App-Daten), `kinneret-recon app-daten` (nur Zusammenfassungen schreiben).

**Ausgaben:**

- `reference/laeufe/<id>/app.json` je Lauf (Modul `app_daten.py`): Beschreibung, wirksame Einstellungen,
  Fingerabdrücke, Metadaten, Methodentext (de); Rekonstruktion je Alter und Tiefe als Mittelwert *und*
  Mischverteilung (Quantile 2,5/25/50/75/97,5 % und Mittel; Mischverteilung zusätzlich als Dichte auf dem
  groben Raster), die Quartile, wie der Lauf sie berichtet; Biomanteile (Quantile); Baumpollenkurve, wie sie
  in R² eingeht; R², T0, P0 mit Quantilen, Prior-Parametern und Kurven (Posterior/Prior); Taxa-Gewichte
  (Quantile, Prior-Quantile, α); Transferfunktionen (Quantile Posterior und Prior-Referenz, Grenzen,
  CI-Verhältnis, 2D-Dichte der Posterior); Diagnostik (Tabelle, Akzeptanz, Spuren mit 300 Punkten je Kette);
  Kennzahlen. Dichten sind je Zeile auf 100 normiert und ganzzahlig.
- `reference/app/standort_kinneret.json`: Taxa mit Biom, Gehölz- und Kulturbaum-Kennung, Spektren je Alter und
  Tiefe, Baumpollenkurve mit und ohne Kulturbäume, Prior der Transferfunktion als 2D-Dichte.
- `reference/app/katalog.json`: Register (Gruppen, Rollen, Faktoren mit Stufen, Standorte) und alle Läufe
  mit Beschreibung, Stufen je Faktor, Kennzahlen und Vergleich mit dem Basislauf (Niveau, IQR, Korrelation
  der Anomalien wie in Prüfbericht 3.8–3.11).

**Fehler behoben:** `write_toml` ließ `recent_* = None` (Prior aus den Eingangsdaten) weg; seit v3 las
`Config.from_toml` das als CRU-Prior (betroffen: geschriebene `config.toml` von Läufen mit dem Original-Prior, z. B.
bei `--from-run` mit `results/legacy`). Jetzt steht dort `"daten"`. Gesicherte `reference/laeufe/*/config.toml` aus
der Zeit vor v3 ohne `recent_*` bedeuten den Prior aus den Eingangsdaten.

Fehlende Tabellen und Metadaten eines Laufs (bisher nur bei `standard_v3`) kopiert `app-daten` in den
Katalog-Ordner. Die gesicherten Tabellen der übrigen Läufe bleiben, wie sie im Prüfbericht ausgewertet
wurden (`--ueberschreiben` ersetzt sie); `app.json` beschreibt den neu gerechneten Lauf mit seinem
Code-Stand (`meta.git`).

**Ergebnis (28.10.2026):** Alle 27 Läufe neu gerechnet (~2 h auf 4 Kernen), `app.json` je 284–381 KB,
`katalog.json` 53 KB, `standort_kinneret.json` 115 KB. 21 Läufe sind bitgleich mit den gesicherten Tabellen,
darunter Original, Standard v2 und v3. Fünf Läufe aus älteren Code-Ständen (`b_hastings`, `c_hastings_gamma`,
`e_tf_grenzen_1_99`, `f_dir_alpha_1`, `f_dir_alpha_2`) und die Mischverteilung v2 (Ketten des alten
Standardlaufs) weichen nur durch eine andere Zufallszahlenfolge ab: Mediane im Mittel ≤ 0,03 °C und 3 mm,
höchstens 0,06 °C und 3,1 mm (Mischverteilung 7,6 mm). Die Vergleiche mit dem Basislauf in `katalog.json`
reproduzieren die Tabellen in Prüfbericht 3.8–3.11.


## 8. Offline-Fähigkeit (Festlegung vom 28.10.2026)

Der Autor nutzt ein Android-Handy und möchte die App ohne Netz verwenden. Umsetzung:

- **Keine Netz-Abhängigkeiten:** Plotly.js (Cartesian-Paket, MIT-Lizenz) liegt im Paket
  (`src/kinneret_recon/app/vendor/`), Schriften vom System, keine externen Aufrufe.
- **PC:** `kinneret-recon app` baut einen Ordner (Standard `results/app/`). `index.html` per Doppelklick
  öffnen; die Daten liegen als JS-Dateien bei, weil Browser über `file://` kein JSON nachladen. Die Daten
  eines Laufs werden erst geladen, wenn er angezeigt wird.
- **Handy (Android):** `kinneret-recon app --eine-datei` schreibt eine einzige HTML-Datei mit allem Nötigen;
  die Daten der Läufe sind gzip-komprimiert eingebettet und werden im Browser entpackt
  (`DecompressionStream`). Datei aufs Handy kopieren und in Chrome oder Firefox öffnen.
- **Installierbar (PWA):** Manifest und Service Worker sind dabei. Sie greifen nur über `localhost` oder
  HTTPS (Vorgabe der Browser), nicht über `file://` oder einfaches `http://` im WLAN, und stören dort nicht.
- **WLAN (optional):** `kinneret-recon app --serve` startet einen kleinen lokalen Server; das Handy öffnet die
  angezeigte Adresse (dann online im heimischen Netz, ohne Offline-Speicher).

## 9. Umsetzung Schritt 2 (28.10.2026)

**Quellen** in `src/kinneret_recon/app/`: `index.html`, `style.css`, `i18n.js` (Texte de/en), die Logik
(seit Schritt 3 aufgeteilt, Abschnitt 10), `manifest.webmanifest`, `icon.svg`, `vendor/plotly-cartesian.min.js` (Plotly.js 2.35.2, MIT-Lizenz,
`vendor/LICENSE-plotly.txt`). Kein Build-Werkzeug nötig, klassische Skripte (ES-Module laden über `file://`
nicht). Gebaut wird mit `kinneret-recon app` (Modul `app_bauen.py`); das Ergebnis liegt in `results/` und
ist nicht im Repo.

**Ansichten:**

- *Rekonstruktion:* Lauf (gruppiert nach Rolle, ★ = Standard), Achse Alter/Tiefe, Mittelwert oder
  Mischverteilung (Voreinstellung: Standard des Laufs). Vier verknüpfte Diagramme: T und P (Median mit
  50-/95-%-Bändern bzw. Dichte der Mischverteilung), Biomanteile, Baumpollenkurve wie in R² (gestrichelt die
  volle Kurve, grau die Alter außerhalb der Kalibrierung). Detail zu einem Alter (seit 29.10.2026 Auswahl „Detail“ statt Antippen): Verteilung von T und P
  (Dichte der Mischverteilung, darüber Median, 50 % und 95 % des Mittelwerts), Biomanteile, häufigste Taxa.
  Beschreibung, Faktor, Basislauf, Quelle und Kennzahlen aufklappbar, Hinweise (z. B. „Kette hängt“) immer
  sichtbar.
- *Sensitivität:* Faktor (gruppiert), Basislauf (Voreinstellung: Wurzel der Reihe mit den meisten
  Varianten), Läufe der Reihe zum An- und Abwählen, weitere beliebige Läufe hinzufügbar, 50-%-Bänder
  optional. Diagramme: Median von T und P, Differenz zum Basislauf; Tabelle mit Stufe, Niveau, ΔNiveau, IQR
  (mit relativer Änderung), *r* der Anomalien und min. ESS. Die Werte rechnet die App aus den Laufdaten, für
  jeden Basislauf; sie stimmen mit Prüfbericht 3.8–3.11 überein.

**Gestaltung:** eine Farbe je Lauf über alle Ansichten (Paletten nach Tol und Okabe-Ito), der Basislauf in
Schwarz bzw. Weiß; Hell/Dunkel/Automatisch; ab 1000 px Seitenleiste plus Diagramme, darunter eine Spalte;
Einstellungen bleiben im Browser gespeichert (`localStorage`, ohne Speicher Voreinstellungen).

**Geprüft** (`tools/app_pruefen.js`, Chromium ohne Netz, auch in `tests/test_app.py`): Ordner und eine Datei,
Handy (390 px) und PC (1366 px), hell und dunkel, ohne Fehler in der Konsole und ohne Netzanfragen. Über
`--serve` und `localhost` speichert der Service Worker alle Dateien; die App lädt danach auch offline neu.

## 10. Umsetzung Schritt 3 (28.10.2026)

**Aufbau der Logik** (erweiterbar): `kern.js` (Zustand, Laden der Daten, Farben, Plotly-Helfer, Texte,
Vergleichsauswahl) und je Ansicht eine Datei, die sich mit `KR.ansicht({key, init, zeige})` anmeldet:
`rekonstruktion.js`, `sensitivitaet.js`, `gewichte.js`, `transferfunktionen.js`, `lauf.js`; `start.js`
erzeugt daraus die Reiter. **Eine neue Ansicht** ist eine neue Datei plus ein `<section id="ansicht-<key>">` in
`index.html`, ein Eintrag in `SKRIPTE` (`app_bauen.py`) und die Texte in `i18n.js` (`ansicht_<key>` usw.).

*Moderne Validierung* (`validierung.js`, 29.10.2026): gespeicherte Fehler der räumlich blockierten
Shared37-Baseline aus `docs/thesis_research/baseline2025_2026_10_29/` (`baseline.py` → `daten/validierung.js`),
unabhängig von Lauf und Standort. Blockgröße 5°/10°, Gewichtung Proben/Orte gleich; beschriftet mit Probenzahl,
Gitter, 100-km-Puffer, Einheiten (Tann °C, Pann mm/Jahr) und Trainingsmittel als Vergleich. `analog_k5` ist das
vorab festgelegte Hauptmodell, k = 1/15 Sensitivitäten; RMSE-Balken mit Punkten je Fold, Tabellen der Fehler und
Folds, die regionale Teilansicht ausdrücklich als nachgelagert. Keine fossilen Klimakurven.

**Neue Ansichten:**

- *Taxa-Gewichte:* Posterior der 33 Gewichte (Median, 50 %, 95 %) eines Laufs und von bis zu sechs
  Vergleichsläufen; Prior-Median je Lauf (gestrichelt) und 50-%-Bereich des Priors (grau), 1/33 gepunktet;
  Biom als Farbe am Namen; Sortierung nach Median, Biom oder Name; lineare oder logarithmische Achse; α des
  Priors (fest oder Posterior des hierarchischen α).
- *Transferfunktionen:* je Biom der Klimaraum: Prior der TF (Pr = 0,5, gestrichelt), Posterior der
  Klimawerte als Fläche, Vergleichsläufe als Linien, Median mit 95 %, Trunkierungsbereich; darunter das
  CI-Verhältnis Posterior/Prior für T und P und eine Tabelle; Erklärung der Prior-Referenz.
- *Lauf* (Steckbrief): Beschreibung, Rolle, Faktor und Stufe, Basislauf, Quelle, Konfiguration,
  Fingerabdrücke, Code-Stand, Umgebung, Ketten und Laufzeit; **Methodentext auf Deutsch und Englisch** mit
  Kopierknopf (für Manuskripte); Kalibrierung (R², T0, P0: Posterior gegen Prior); alle wirksamen
  Einstellungen, Abweichungen vom Basislauf markiert; eingeklappt die **Konvergenzdiagnostik** (Status,
  Akzeptanz, Spuren aller Ketten mit Ende des Burn-in, R̂ und ESS aller Größen, Tabelle).

Der Vergleich ist für Gewichte und Transferfunktionen gemeinsam, der gewählte Lauf für alle Ansichten außer
der Sensitivität. Der englische Methodentext entsteht in `report.methods_text(run, "en")`; der deutsche ist
unverändert.

Der Export der Abbildungen und Daten folgte in Schritt 4 (Abschnitt 12).

## 11. Formelschreibweise (28.10.2026, vom Autor gewünscht)

Formelzeichen stehen in allen Texten in **LaTeX-Schreibweise** zwischen `$...$`, z. B. `$T_\mathrm{DJF}$`,
`$P_\mathrm{ANN}$`, `$\Delta T_\mathrm{DJF}$`, `$T_0$`, `$R^2$`, `$\hat{R}$`, `$N_\mathrm{t}(\mu, \sigma)$`.
Das gilt für die Oberflächentexte (`i18n.js`), Faktor-Register, Lauf-Beschreibungen (`lauf.toml`), den
Methodentext und den HTML-Bericht.

- **Umsetzung:** `formel.py` (Python) und `formel()` in `kern.js` (App) setzen eine kleine LaTeX-Teilmenge um,
  nach HTML mit kursiven Variablen und echten Indizes (`<i>T</i><sub>DJF</sub>`), nach Unicode-Text
  (`T_DJF`, `T₀`, `R²`; für Auswahllisten und Tooltips, die kein HTML können) oder nach LaTeX (Text außerhalb
  der Formeln maskiert, z. B. `%` → `\%`). Plotly versteht dieselbe HTML-Auszeichnung; Diagramme und Text
  sehen daher gleich aus, ohne MathJax (die App bleibt klein und offline). Beide Umsetzungen werden
  gegeneinander getestet (`tests/test_formel.py`).
- **Methodentext:** „Kopieren“ legt ihn formatiert (HTML, z. B. für Word) und als Unicode-Text in die
  Zwischenablage, „LaTeX“ als LaTeX-Quelltext (für die Copernicus-Vorlage).
- **Diagnostik:** Parameternamen werden gesetzt angezeigt (`T0` → $T_0$, `T_Med` → $T_\mathrm{Med}$,
  `w[…]` → $w$[…]); in `diagnostik.csv` bleiben die Bezeichner.
- **Matplotlib:** Neue Abbildungen (Spuren, R̂/ESS, Vergleiche) verwenden `$T_\mathrm{DJF}$` usw. Die
  Abbildungen des Originals behalten `$\mathregular{T_{DJF}}$` (aufrecht, aber ebenfalls mit Index), damit sie
  bitidentisch zum Originalskript bleiben.
- **Nicht geändert:** Spaltennamen der Tabellen (`T_DJF_q50` …) und Bezeichner im Code.

## 12. Umsetzung Schritt 4: Abbildungs- und Datenexport (28.10.2026)

**Format von *Climate of the Past*.** Die Seiten von Copernicus (`publications.copernicus.org`,
`www.climate-of-the-past.net`) waren aus der Cloud-Sitzung nicht erreichbar. Die Werte stammen daher aus dem
veröffentlichten Paper (`docs/paper/cp-21-357-2025.pdf`, nachgemessen) und aus Suchergebnissen zu den
Copernicus-Richtlinien:

| Vorgabe | Wert | Quelle |
|---|---|---|
| Satzspiegel | zwei Spalten, je 8,5 cm, gesamt 17,7 cm (Seite 21,0 × 27,7 cm) | Paper, Textpositionen |
| Abbildungsbreite | eine Spalte 8,3 cm; volle Breite 17,5 cm; im Paper 12, 14, 15, 16 und 17,5 cm | Paper (Bildgröße/Auflösung), Copernicus-LaTeX-Vorlage (8,3 und 12 cm) |
| Mindestbreite, Auflösung | nicht unter 8 cm; 300 dpi | Copernicus, Manuscript preparation (laut Suche) |
| Dateiformate | PDF, PS, EPS, JPG, PNG, TIF | ebenda |
| Farben | auch bei Farbsehschwäche richtig lesbar (Prüfung z. B. mit Coblis) | ebenda, Hinweise an Autoren |
| Mehrteilige Abbildungen | eine Datei je Abbildung, Teile mit (a), (b), … | Copernicus-LaTeX-Vorlage |
| Schrift | keine feste Vorgabe gefunden; Fließtext im Paper 10 pt, Bildunterschriften etwa 8,5 pt | Paper |

**Gewählt:** Breiten 8,3 / 12 / 17,5 cm zum Antippen, frei 4–17,5 cm; Höhe je Abbildung voreingestellt, frei
3–23 cm; Schrift serifenlos (Helvetica/Arial), 8 pt, Achsenzahlen und Legende 7 pt (6–12 pt einstellbar); weißer
Hintergrund, schwarze Achsen mit Teilstrichen nach außen, Linien und Punkte um 40 % bzw. 35 % schmaler als am
Bildschirm. Bitte vor der Einreichung mit den aktuellen Richtlinien abgleichen.

**Bedienung.** In jeder Ansicht unten in der Seitenleiste „Abbildung oder Daten exportieren“, außerdem das
Diskettensymbol in der Plotly-Leiste jedes Diagramms. Der Dialog zeigt die sichtbaren Diagramme der Ansicht, Breite,
Höhe, Schrift und eine Vorschau in Originalgröße (die Einstellungen bleiben gespeichert).

- **PDF:** öffnet den Druckdialog des Browsers; Ziel „Als PDF speichern“. Die Seite hat genau die Größe der
  Abbildung (`@page`), die Grafik bleibt Vektor, Text bleibt Text, Schriften sind eingebettet; Chrome und Edge
  schlagen den Dateinamen vor. Auf Android: Chrome → Drucken → „Als PDF speichern“. Kein PDF-Paket nötig
  (jsPDF und svg2pdf hätten die App vergrößert und können Griechisch und Indizes nur mit eingebetteter Schrift).
- **SVG:** Vektorgrafik mit physischer Größe (`width="17.5cm"`, `viewBox` in pt), z. B. für Inkscape oder
  Illustrator und zur Umwandlung in EPS.
- **PNG:** 300 oder 600 dpi; die Breite in Pixeln ist genau Breite × Auflösung (17,5 cm bei 300 dpi: 2067 px wie
  im Paper), die Auflösung steht im `pHYs`-Block, damit Word und LaTeX die richtige Größe annehmen.
- **CSV:** die Daten des Diagramms, je Tabelle ein Knopf; „Komma, Dezimalpunkt“ oder „Semikolon, Dezimalkomma“ (mit
  BOM für Excel). Kopfzeilen mit `#` nennen Abbildung, Datum und je Lauf Titel, Konfiguration, Fingerabdruck und
  Code-Stand (abschaltbar; einlesen mit `pandas.read_csv(datei, comment="#")`). Spaltennamen ohne Formelsatz
  (`T_DJF_q50`, `alter_cal_a_bp`).

| Ansicht | Diagramm | CSV |
|---|---|---|
| Rekonstruktion | T, P, Biome, Baumpollen; Detail: Verteilung, Biome, Spektrum | Quantile von T und P (gezeigte Rekonstruktion), Biomanteile, AP; bei der Mischverteilung auch die Dichte (lang); Detail: Dichten und Quantile, Biome, ganzes Spektrum |
| Sensitivität | Median, Differenz zur Basis (mit Legende) | Kurven je Lauf (Spalten mit Lauf-ID) und die Kennzahlentabelle |
| Taxa-Gewichte | Gewichte (Legende bei Vergleich) | Quantile je Lauf und Taxon mit Prior-Quantilen |
| Transferfunktionen | Klimaräume, CI-Verhältnis | Posterior und Prior von T und P, Trunkierung, CI je Lauf und Biom |
| Lauf | Kalibrierung, Spur, R̂/ESS (nur bei offener Diagnostik) | Kurven Posterior/Prior, Spuren je Kette, Diagnostik-Tabelle |
| Moderne Validierung | RMSE von Tann und Pann je Modell, Punkte je Fold | Fehler (RMSE, MAE, Bias, MSE-Skill) je Gitter, Gewichtung, Modell und Ziel; dieselben je Fold |

**Umsetzung.** Jede Ansicht zeichnet ihre Diagramme mit `KR.plot(div, baue, info)`: `baue()` liefert Spuren und
Layout, `info` Dateiname, Titel, Voreinstellung der Höhe, Läufe und `csv()`. Für den Export ruft `export.js`
`baue()` erneut im **Druckstil** auf (`KR.mitDruck`): `css()` liefert dann helle Druckfarben, `layout()`, `achse()`
und `titel()` setzen Maße in pt (1 Einheit = 1 pt), Schriftgrößen, Achsen und Ränder; schmale Abbildungen ordnen
die Transferfunktionen wie am Handy untereinander an. Die Legende setzt `export.js` als Textzeilen über das
Diagramm (Plotlys Legende ist für 8,3 cm zu sperrig). **Ein neues Diagramm** ist exportierbar, sobald es mit
`KR.plot` gezeichnet wird; im Druckstil abweichende Teile fragen `KR.druck` ab (z. B. Legende an, Markierung des
gewählten Alters aus).

**Geprüft** (`tools/app_pruefen.js`, in `tests/test_app.py`): in allen acht Kombinationen (Ordner/eine Datei, Handy/PC,
hell/dunkel) Dialog und Vorschau in jeder Ansicht, SVG 17,5 cm mit weißem Hintergrund auch im Dunkelmodus, PNG mit
2067 px und 300 dpi, CSV mit 181 Zeilen und Kopfzeilen, ohne Netzanfragen; am PC zusätzlich der PDF-Weg (eine Seite
von 17,5 × 17 cm). Alle exportierbaren Diagramme in 8,3 und 17,5 cm wurden angesehen.

**Offen (Entscheidung des Autors):** Die Biomfarben aus dem Paper (*Med* #A2CD5A, *IT* #EE8262, *SA* #FFB90F,
`standort_kinneret.json`) sind bei Deuteranopie nur schwach unterscheidbar (simuliert nach Machado et al. 2009:
ΔE *Med*–*IT* ≈ 12, sonst ≥ 19). Copernicus verlangt Lesbarkeit bei Farbsehschwäche. Möglich: Palette für
Biome im Standort-Register ändern (z. B. Okabe-Ito: Blaugrün #009E73, Zinnoberrot #D55E00, Gelb #F0E442) oder die
Biome zusätzlich durch Strichart unterscheiden. Seit Schritt 5 stehen die Farben in `data/in/standort.toml` (Abschnitt
13); eine neue Palette ist dort ein Eintrag je Biom plus `kinneret-recon app-daten`.

## 13. Umsetzung Schritt 5: Standort-Register (28.10.2026)

**Register.** Ein Standort ist ein Ordner `data/<ordner>/` mit den Eingangsdaten (Altersmodell
`age_depth_relationship.npz`, Kerndaten `core_data.npz`, Transferfunktion `nnet_fit_params.npz`, CRU-Ausschnitt)
und einer Beschreibung `standort.toml`. `lade_standorte()` in `katalog.py` liest alle `data/*/standort.toml`; ein
neuer Standort braucht keine Code-Änderung. Kinneret liegt weiter in `data/in/` (Voreinstellung `Config.data_dir`,
Original und Tests), damit bleiben `data_dir` in den Einstellungen und alle Fingerabdrücke gleich. Felder:

| Feld | Bedeutung |
|---|---|
| `key`, `[name]` | Schlüssel (in `lauf.toml` unter `standort`), Name je `de` und `en` |
| `lat`, `lon`, `hoehe_m` | Lage (Kinneret: Seemitte) und Seehöhe; Mittelpunkt des Einzugsgebiets und Bezugshöhe der Höhenkorrektur im CRU-Prior |
| `raster_T`, `raster_P` | Raster der Dichten in den App-Daten (von, bis, Schritt; optional) |
| `[[biome]]` | je Biom in der Reihenfolge der Kerndaten `label`, `name` und `farbe` (#RRGGBB) |
| `[cru]` | `datei` (im Ordner), `ausschnitt` (Zellmitten lat/lon), `radius_km`, `kernel`, `alt_radii` (optional) |

**Prüfungen:** Name in beiden Sprachen, Farben als #RRGGBB, eindeutige Biom-Kurznamen und Schlüssel; die Zahl der
Biome muss zu den Kerndaten passen (`kinneret-recon katalog` meldet sonst einen Fehler je Lauf).

**Verwendung.** `standort_kinneret.json` (Biome mit Farben, Lage, Raster) und die Biom-Kurznamen in `app.json`
kommen aus dem Register. `cru-prior` und `cru-extract` lesen Lage, Höhe, Ausschnitt, Datei und Einzugsgebiet daraus
(`--standort`, Standard: der einzige Standort; die übrigen Optionen überschreiben einzelne Werte);
`cru.PriorSettings.fuer_standort()` tut dasselbe in Python. `cru.py` enthält keine Standortwerte mehr. Die Werte
des CRU-Priors im Standardlauf bleiben fest in `config.py` (`CRU_PRIOR_50KM`, Teil des Fingerabdrucks); ein Test
prüft, dass das Register sie reproduziert. `katalog.json` nennt je Standort seinen Standardlauf.

**Noch fest:** Die Abbildungen und der Bericht eines Laufs (`plots.py`, `report.py`, Diagnostik in `pipeline.py`)
verwenden weiter die Biomnamen und -farben des Papers, damit die Abbildungen des Originals bitgleich bleiben. Für
einen Standort mit anderen Biomen ist das vor dem ersten Lauf umzustellen.

**App.** Der Standort ergibt sich aus dem gewählten Lauf. Ab zwei Standorten im Katalog erscheint im Kopf ein
Standort-Wähler statt des Namens; ein Wechsel wählt den Standardlauf des Standorts und leert Vergleiche. Alle
Lauflisten (Auswahl, Vergleich, Sensitivität, weitere Läufe) zeigen nur Läufe des gewählten Standorts; ohne
Sensitivitätsreihe zeigt die Ansicht einen Hinweis.

**Geprüft:** Fingerabdrücke aller 27 Läufe unverändert (`kinneret-recon katalog`), `standort_kinneret.json` bitgleich
(auch als Test), `katalog.json` nur um `standard_lauf` je Standort und den Git-Stand geändert, `app.json` nicht
berührt. `tools/app_pruefen.js` prüft den Kopf mit einem Standort und mit `--zwei-standorte` den Wähler an einer
Kopie der App mit einem künstlichen zweiten Standort (in `tests/test_app.py`).

**Gesten (29.10.2026).** Grundsatz: Tippen oder Klicken in ein Diagramm zeigt nur die Werte, sonst ändert sich
nichts. Gefundene Fehler: (1) Ein Finger zog einen Zoom-Rahmen auf (`dragmode: "zoom"` für alle Geräte), über den
Diagrammen ließ sich auf dem Handy nicht scrollen. (2) Der Browser schickt einem Tipp Maus-Ereignisse nach; Plotly
zählte zwei Klicks, wertete das als Doppelklick und setzte die Achsen zurück (Taxa-Gewichte, Transferfunktionen,
Lauf). In der Rekonstruktion zeichnete der erste Klick das Diagramm mit dem Detail neu, der Doppelklick fiel
dazwischen, und $P_\mathrm{ANN}$ und die Baumpollenkurve verschwanden. (3) Das folgende `mouseout` blendete die
Werte sofort wieder aus; auf dem Handy erschienen nie Werte.

Umsetzung (`kern.js`): Auf Touch-Geräten (`pointer: coarse`) `dragmode: false` und `doubleClick: false`; ein Tipp
auf die Zeichenfläche unterdrückt die nachgeschickten Maus-Ereignisse (`preventDefault` bei `touchend`) und zeigt
die Werte an der Stelle (`Plotly.Fx.hover`), sie bleiben bis zum nächsten Tipp stehen. Wischen scrollt die Seite;
Zoomen und Zurücksetzen über die Leiste des Diagramms. Mit der Maus: Ziehen zieht einen Zoom-Rahmen, Doppelklick
setzt ihn zurück (bewusste Gesten), ein Klick zeigt nur die Werte. Das Detail der Rekonstruktion öffnet nicht mehr
ein Klick, sondern die Auswahl „Detail“ in der Seitenleiste (je Alter bzw. Tiefe). Geprüft in
`tools/app_pruefen.js`: Touch-Emulation in allen Ansichten (Wischen scrollt ohne Zoom; Antippen ändert weder
Achsen noch Kurven, zeigt Werte und öffnet kein Detail), Maus (Ziehen zoomt, Klick öffnet kein Detail), Detail über
die Auswahl.

## 14. Taxon-Modell und „Woher kommt die Kurve?“ (31.12.2026)

Die App zeigt neben dem Biom-Modell (27 Läufe, Gruppe „Paper“) die Läufe des Taxon-Modells am Kinneret. Alle Ergebnisse sind Methodenentwürfe.

**Trennung.** Zusammenfassungen des Taxon-Modells sind Ergebnisse und bleiben im privaten Daten-Repo (`_local_data/app/`: `index.json` und je Lauf
`laeufe/<id>.json`). Dieses Repo enthält nur den Code (`app_taxa.py`). `kinneret-recon app-taxa` schreibt den Ordner aus fertigen Läufen,
`kinneret-recon app --privat` liest ihn; ohne `--privat` wird er nie gelesen (Test mit einer Markierung im Ordner). Die private App trägt oben „privat“.

**Daten.** Aufbau wie `app.json`, dazu `modell`, `temperatur` (`T_ANN`), `gruppen` (Pollentypen), `reihen` (Soreq, Medstack, Baumpollen: standardisierter
Verlauf, Korrelation, $\rho$, $\phi$ und ob die Reihe in die Rechnung eingeht), `abdeckung` (Anteil der benutzten Typen an der Pollensumme) und `aenderung`.
Das Raster der Klimawerte reicht bis 2.200 mm und 30 °C, die Achse von $T_0$ bis 30 °C. Ohne wirksamen Klimaanker steht kein Prior für $T_0$ und $P_0$.
`app-taxa` prüft, ob Ergebnisse und Konfiguration zusammenpassen und die Schalter des Laufs stimmen.

**Ansichten.** Texte, Spalten und CSV-Köpfe richten sich nach dem Modell des gewählten Laufs („Pollentypen“, $T_\mathrm{ANN}$). Neun Typen stehen in
eigenen Feldern statt in neun Farben. Läufe beider Modelle erscheinen nie in einem Diagramm: Sie rekonstruieren verschiedene Temperaturgrößen. Die Ansicht
Sensitivität bleibt beim Biom-Modell.

**Woher kommt die Kurve?** Schalter für Klimaanker, Soreq und Medstack. Sechs der acht Stellungen sind gerechnet; bei den beiden anderen (nur Soreq, nur
Medstack, jeweils ohne Anker) sagt die App das und bietet die nächsten gerechneten an. Je Zeitfenster (2–4, 4–6,5, 6,5–9 ka) und Größe steht ein
Kennzeichen für die Änderung gegen 0–2 ka. Gesichert heißt: Der 95-%-Bereich schließt 0 aus. Es gilt der erste Lauf, in dem das zutrifft:

| Lauf | Kennzeichen |
|---|---|
| nur Pollen | aus den Pollen |
| Pollen und Klimaanker | erst mit Anker |
| Hauptlauf | erst mit den Isotopenreihen |
| keiner davon | nicht gesichert |

Das Kennzeichen gehört zur Änderung im Hauptlauf und wechselt nicht mit den Schaltern.

**Zweiter See, nur privat (31.12.2026).** Birkat Ram steht nicht im öffentlichen Katalog, weil die Kerndaten nicht freigegeben sind. `kinneret-recon app-taxa
--standort birkat_ram` schreibt neben den Läufen `standort_birkat_ram.json` (Taxa, Spektren, Baumpollen) in den privaten Ordner und trägt den See dort in
`index.json` ein. Mit `--privat` erscheint im Kopf der Standort-Wähler; Lauflisten zeigen nur den gewählten See, ein Biom-Modell gibt es dort nicht. Jeder Lauf
trägt den Zusatz zu den fünf Proben vor 6,5 ka und zur unbestätigten Zuordnung. Beide Seen stehen nie in einem Diagramm, und die App sagt, dass ähnliche Kurven
einander nicht stützen: Beide sind an dieselben Isotopenreihen angepasst.

**Prüfungen, nur privat (31.12.2026).** Die Ansicht zeigt bestandene und nicht bestandene Tests: oben alle Urteile, darunter je Prüfung Frage, Ergebnis, Werte mit
95-%-Bereich und die Regel. Der Code hier stellt nur dar. Inhalt, Texte und Urteile stehen in `pruefungen.json` im privaten Ordner; das Daten-Repo erzeugt die Datei aus
seinen Tabellen. Sätze enthalten Platzhalter wie `{fehler}`, die Zahl steht daneben und wird erst in der App gerundet. Fehlt die Datei, fehlt der Reiter. Ergebnisse, die
`wiederholung` tragen, stehen in der Liste, zählen aber nicht in der Summe.

**Abschluss (31.12.2026).** Die App heißt überall „Klimarekonstruktion“, auch im Seitentitel vor dem Laden und als installierte App. Im Export (Abschnitt 12) stehen
Gattungen und Arten kursiv, jede Abbildung beginnt mit (a), die Legende nennt den Lauf statt „gewählt“, und die Urteile der Prüfungen haben immer genug Rand.
`tools/app_abbildungen.js` schreibt dieselben Abbildungen nach einer Liste als Vektor-PDF. Es bricht ab, wenn ein Text über den Rand ragt.

**Geprüft.** `tests/test_app_taxa.py` (kurze Ketten mit öffentlichen Daten; Birkat Ram mit einem künstlichen Kern daraus) und `tools/app_taxa_pruefen.js` (Browser, PC und Handy, hell und dunkel, alle acht
Schalterstellungen); die Zahlen der echten Läufe gegen die abgelegten Tabellen im Daten-Repo (`tests/test_app_daten.py`). App-Daten des Biom-Modells: für
alle 27 Konfigurationen mit kurzen Ketten vor und nach der Änderung bytegleich, `reference/` unverändert.
