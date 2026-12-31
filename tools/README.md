# Hilfsskripte

Diese Skripte wurden bei der Prüfung und Abstimmung verwendet. Sie werden aus dem Hauptverzeichnis
aufgerufen, nachdem das Paket installiert ist (`pip install -e .`).

| Skript | Zweck | Aufruf |
|---|---|---|
| `analyse.py` | Kennzahlen mehrerer Läufe (Mediane, IQR, R², Gewichte, CI-Verhältnisse, ESS, R̂) | `python tools/analyse.py legacy standard g_dir_hierarchisch` (Namen der Ordner in `results/`) |
| `tune.py` | Sampler-Einstellungen vergleichen (Akzeptanz, min. ESS, max. R̂), nur Sampling | `python tools/tune.py '{"weights_proposal": "log_gamma"}' '{"dirichlet_spread_factor": 4}'` |
| `prior_only.py` | Prior-only-Validierung: Dirichlet-Vorschlag mit und ohne korrekte Hastings-Korrektur | `python tools/prior_only.py 400000` |
| `legacy_post.py` | Originalskript ohne erneutes MCMC (nur Auswertung und Abbildungen) | `cd legacy && python ../tools/legacy_post.py` |
| `runtimer.py` | Laufzeit und Spitzenspeicher eines Befehls messen | `python tools/runtimer.py python3 main.py` |
| `anomalien.py` | Niveau, IQR und Korrelation der Anomalien mehrerer Läufe (Tabellen in Prüfbericht 3.8 und 3.9); liest `results/` oder `reference/laeufe/` | `python tools/anomalien.py standard o_cru_r25 o_cru_r50 o_cru_r100` |
| `karte_cru.py` | Karte des CRU-Ausschnitts mit den Einzugsgebieten | `python tools/karte_cru.py` |
| `ap_kurven.py` | Baumpollenkurve mit und ohne Kulturbäume | `python tools/ap_kurven.py` |
| `app_abbildungen.js` | Abbildungen der App als Vektor-PDF oder PNG nach einer Liste; bricht ab, wenn Text über den Rand ragt | `node tools/app_abbildungen.js APP.html LISTE.json ZIEL/ [--png]` |
| `app_taxa_pruefen.js` | Browser-Test der privaten App mit dem Taxon-Modell („Woher kommt die Kurve?“, „Prüfungen“, Pollentypen, Wechsel zum Biom-Modell, Export, de/en) | `node tools/app_taxa_pruefen.js APP.html --fotos fotos/` |
| `app_pruefen.js` | Browser-Test der gebauten App (Playwright, ohne Netz, Handy/PC, hell/dunkel), optional Bildschirmfotos | `node tools/app_pruefen.js results/app/index.html results/kinneret-app.html --fotos fotos/` |
| `thesis_import/` | Import von EMPD2 und Monticchio aus gesperrten Quellen (Dissertation); siehe `thesis_import/README.md` | `kinneret-recon thesis-import --raw-dir roh/netzel --output-dir results/thesis_import --download` |
| `thesis_import/evaluate_shared2025.py` | Moderne räumliche Shared37-Baseline (Bericht: `docs/thesis_research/baseline2025_2026_10_29/`) | `kinneret-recon thesis-baseline --input-dir results/shared37 --output-dir results/baseline2025` |
