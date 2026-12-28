"""Kommandozeile: ``kinneret-recon run|compare|config|cru-extract|cru-prior|katalog|batch|app-daten|app|ketten|thesis-import|thesis-baseline|taxa-karten|taxa-gbif|taxa-tf|taxa-lernen``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config, legacy_config


def _apply_overrides(cfg: Config, a: argparse.Namespace) -> Config:
    s = cfg.sampler
    if a.output:
        cfg.output_dir = a.output
    if a.data:
        cfg.data_dir = a.data
    for name in ("chains", "samples", "burn_in", "thin", "seed"):
        v = getattr(a, name)
        if v is not None:
            setattr(s, {"chains": "n_chains", "samples": "sample_length"}.get(name, name), v)
    if a.no_hastings_fix:
        s.dirichlet_hastings_fix = False
    if a.quantiles:
        cfg.postprocess.quantile_method = a.quantiles
    if a.reconstruction:
        cfg.postprocess.reconstruction = a.reconstruction
    if a.no_plots:
        cfg.plots = cfg.report = False
    if a.no_report:
        cfg.report = False
    cfg.validate()
    return cfg


def cmd_run(a: argparse.Namespace) -> int:
    from .pipeline import execute

    if a.legacy:
        cfg = legacy_config(output_dir="results/legacy")
    elif a.config:
        cfg = Config.from_toml(a.config)
    else:
        cfg = Config()
    execute(_apply_overrides(cfg, a), Path.cwd(), reuse=a.from_run)
    return 0


def cmd_compare(a: argparse.Namespace) -> int:
    import numpy as np

    from .data import load_inputs
    from .pipeline import write_csv
    from .plots import plot_comparison, plot_weights_comparison
    from .postprocess import Results

    runs = {}
    for spec in a.runs:
        label, _, path = spec.partition("=") if "=" in spec else (Path(spec).name, "", spec)
        runs[label] = Results.load(Path(path) / "results.npz")
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    plot_comparison(runs, out)
    names = load_inputs(a.data).taxa_names
    plot_weights_comparison(runs, list(names), out)
    labels = list(runs)
    base = runs[labels[0]]
    rows = []
    for lab in labels[1:]:
        r = runs[lab]
        for v, unit in (("temp", "°C"), ("pann", "mm")):
            d = getattr(r, f"{v}_age_q")[1] - getattr(base, f"{v}_age_q")[1]
            rows.append(dict(vergleich=f"{lab} - {labels[0]}", groesse=f"{v} Median [{unit}]",
                             mittlere_diff=round(float(d.mean()), 4), max_abs_diff=round(float(np.abs(d).max()), 4)))
    if rows:
        write_csv(rows, out / "vergleich.csv")
        for r in rows:
            print(f"{r['vergleich']:40s} {r['groesse']:16s} mittl. Diff {r['mittlere_diff']:9.3f}  "
                  f"max |Diff| {r['max_abs_diff']:9.3f}")
    print(f"Vergleich in {out}")
    return 0


def cmd_config(a: argparse.Namespace) -> int:
    from .pipeline import write_toml

    cfg = legacy_config() if a.legacy else Config()
    path = Path(a.path)
    write_toml(cfg, path)
    print(f"Konfiguration geschrieben: {path}")
    return 0


def _standort_mit_cru(key):
    from .katalog import standort

    try:
        st = standort(key)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if st.cru is None:
        raise SystemExit(f"Standort {st.key}: keine CRU-Einstellungen ([cru] in {st.data_dir}/standort.toml)")
    return st


def cmd_cru_extract(a: argparse.Namespace) -> int:
    from . import cru

    st = _standort_mit_cru(a.standort)
    if a.download:
        cru.download(a.raw)
    out = cru.extract(a.raw, a.output or st.cru_pfad(Path.cwd()), st.cru.ausschnitt)
    print(f"Ausschnitt geschrieben: {out}")
    return 0


def cmd_cru_prior(a: argparse.Namespace) -> int:
    import csv
    import json

    from . import cru

    st = _standort_mit_cru(a.standort)
    data = cru.CruData.load(a.cru or st.cru_pfad(Path.cwd()))
    radien = a.radius or [st.cru.radius_km]
    if a.toml and len(radien) > 1:
        raise SystemExit("--toml nur mit einem Radius")
    # nur angegebene Werte ueberschreiben die Einstellungen des Standorts
    kw = {k: v for k, v in dict(kernel=a.kernel, ref_elevation=a.ref_elevation,
                                alt_radii=a.alt_radii and tuple(a.alt_radii)).items() if v is not None}
    if a.lat is not None or a.lon is not None:
        kw["center"] = (st.lat if a.lat is None else a.lat, st.lon if a.lon is None else a.lon)
    rows = []
    for radius in radien:
        s = cru.PriorSettings.fuer_standort(
            st, **kw, radius_km=radius, period=tuple(a.period),
            target_period=None if a.no_target_period else tuple(a.target_period), lapse_rate=a.lapse_rate,
            extra_temp_sd=a.extra_temp_sd, extra_pann_rel_sd=a.extra_pann_rel_sd, temperatur=a.temperatur)
        res = cru.recent_prior(data, s)
        print(res.table())
        rows.append(res)
    if a.toml:
        Path(a.toml).write_text(rows[0].toml(), encoding="utf-8")
        print(f"Prior-Einstellungen geschrieben: {a.toml}")
    if a.json:
        Path(a.json).write_text(json.dumps([r.as_dict() for r in rows], indent=2, ensure_ascii=False), encoding="utf-8")
    if a.cells:
        with open(a.cells, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["radius_km", *rows[0].cells[0]])
            w.writeheader()
            for r in rows:
                for c in r.cells:
                    w.writerow({"radius_km": r.settings.radius_km, **{k: round(v, 4) for k, v in c.items()}})
    return 0


def _katalog_pruefen(ids):
    from .katalog import lade_katalog, pruefe_katalog, reihenfolge

    kat = lade_katalog()
    unbekannt = [i for i in ids or () if i not in kat]
    if unbekannt:
        raise SystemExit(f"nicht im Katalog: {', '.join(unbekannt)}")
    pr = pruefe_katalog(kat)
    return kat, pr, reihenfolge(kat, ids or None)


def _ergebnis_status(lauf, pruefung, outdir: Path) -> str:
    """'vorhanden', wenn results/<lauf>/ vollstaendig ist und zur Konfiguration des Katalogs passt."""
    from .katalog import daten_hash, fingerabdruck, flache_einstellungen

    if not all((outdir / f).exists() for f in ("config.toml", "posterior.npz", "results.npz", "meta.json")):
        return "fehlt"
    try:
        cfg = Config.from_toml(outdir / "config.toml")
    except (OSError, ValueError, TypeError):
        return "veraltet"
    fp = fingerabdruck(flache_einstellungen(cfg, pruefung.recent_climate), daten_hash(Path(cfg.data_dir)))
    return "vorhanden" if fp == pruefung.fingerabdruck else "veraltet"


def cmd_katalog(a: argparse.Namespace) -> int:
    from .formel import zu_text
    from .katalog import FAKTOREN

    kat, pr, ids = _katalog_pruefen(a.laeufe)
    if a.faktoren:
        for f in FAKTOREN.values():
            print(f"{f.key:20s} [{f.gruppe}] {zu_text(f.label['de'])}: " + ", ".join(s.key for s in f.stufen))
        return 0
    res = Path(a.results)
    n_fehler = 0
    print(f"{'Lauf':24s} {'Rolle':13s} {'Basis':18s} {'Faktor = Stufe':34s} {'Ergebnisse':10s} {'app.json':8s} Ketten")
    for i in ids:
        l, p = kat[i], pr[i]
        st = _ergebnis_status(l, p, res / i) if not p.fehler else "–"
        fs = f"{l.faktor} = {l.stufe}" if l.faktor else ""
        app = "ja" if (l.ordner / "app.json").exists() else "nein"
        print(f"{i:24s} {l.rolle:13s} {l.basis or '':18s} {fs:34s} {st:10s} {app:8s} {p.fingerabdruck_ketten}")
        for e in p.fehler:
            print(f"    FEHLER: {e}")
        n_fehler += len(p.fehler)
    print(f"{len(ids)} Laeufe, {n_fehler} Fehler")
    return 1 if n_fehler else 0


def _schreibe_app_daten(ids, kat, pr, res: Path, ueberschreiben: bool, log=print) -> None:
    from .app_daten import (APP_DIR, LaufDaten, abgleich_referenz, katalog_index, kopiere_referenz, schreibe_json,
                            standort_daten, zusammenfassung)
    from .katalog import standort

    root = Path.cwd()
    for i in ids:
        if _ergebnis_status(kat[i], pr[i], res / i) != "vorhanden":
            log(f"{i}: keine passenden Ergebnisse in {res / i} (kinneret-recon batch {i})")
            continue
        ab = abgleich_referenz(res / i, kat[i].ordner)
        kopiert = kopiere_referenz(res / i, kat[i].ordner, ueberschreiben)
        n = schreibe_json(zusammenfassung(kat[i], LaufDaten.load(res / i, root), root, pr[i]), kat[i].ordner / "app.json")
        info = "" if ab is None else (" (Tabellen bitgleich mit der Referenz)" if ab["bitgleich"] else
                                      f" (Abweichung zur Referenz: T {ab['T_DJF_q50']}, P {ab['P_ANN_q50']})")
        log(f"{i}: app.json {n / 1024:.0f} KB{info}" + (f"; kopiert: {', '.join(kopiert)}" if kopiert else ""))
    for key in sorted({kat[i].standort for i in kat}):
        n = schreibe_json(standort_daten(standort(key, root), root), APP_DIR / f"standort_{key}.json")
        log(f"Standort {key}: {n / 1024:.0f} KB")
    n = schreibe_json(katalog_index(kat, pr, root), APP_DIR / "katalog.json")
    log(f"Katalog-Index {APP_DIR / 'katalog.json'}: {n / 1024:.0f} KB")


def cmd_app_daten(a: argparse.Namespace) -> int:
    kat, pr, ids = _katalog_pruefen(a.laeufe)
    bad = [i for i in ids if pr[i].fehler]
    if bad:
        raise SystemExit(f"Katalog fehlerhaft ({', '.join(bad)}); siehe kinneret-recon katalog")
    _schreibe_app_daten(ids, kat, pr, Path(a.results), a.ueberschreiben)
    return 0


def cmd_batch(a: argparse.Namespace) -> int:
    """Rechnet alle (oder die genannten) Laeufe des Katalogs, deren Ergebnisse fehlen oder veraltet sind, und
    schreibt danach die App-Daten. Laeufe mit gleichen Ketten (gleicher Fingerabdruck der Sampler-Einstellungen)
    werden nur einmal gesampelt und sonst neu ausgewertet. Mit --ketten werden abgelegte Ketten (Daten-Repo)
    neu ausgewertet, statt zu sampeln."""
    from .ketten import vorhanden
    from .pipeline import execute

    kat, pr, ids = _katalog_pruefen(a.laeufe)
    bad = [i for i in ids if pr[i].fehler]
    if bad:
        raise SystemExit(f"Katalog fehlerhaft ({', '.join(bad)}); siehe kinneret-recon katalog")
    res = Path(a.results)
    status = {i: ("neu" if a.neu else _ergebnis_status(kat[i], pr[i], res / i)) for i in ids}
    plan = []
    ketten: dict[str, str] = {}  # Fingerabdruck der Ketten -> Lauf mit vorhandenen oder geplanten Ketten
    for i in kat:
        if i not in ids and _ergebnis_status(kat[i], pr[i], res / i) == "vorhanden":
            ketten.setdefault(pr[i].fingerabdruck_ketten, i)
    for i in ids:
        if status[i] == "vorhanden":
            ketten.setdefault(pr[i].fingerabdruck_ketten, i)
    ablage = Path(a.ketten) if a.ketten else None
    for i in ids:
        if status[i] == "vorhanden":
            continue
        fp = pr[i].fingerabdruck_ketten
        spender = res / ketten[fp] if fp in ketten else vorhanden(ablage, fp)
        plan.append((i, spender))
        ketten.setdefault(fp, i)
    for i, spender in plan:
        print(f"{i:24s} " + (f"Ketten aus {spender} neu auswerten" if spender else "rechnen"))
    print(f"{len(plan)} von {len(ids)} Laeufen zu rechnen")
    if a.dry_run:
        return 0
    for i, spender in plan:
        cfg = kat[i].lade_config(Path.cwd())
        cfg.output_dir = str(res / i)
        cfg.plots = cfg.report = a.plots
        print(f"\n=== {i} ({kat[i].config})", flush=True)
        execute(cfg, Path.cwd(), reuse=spender)
    _schreibe_app_daten(ids, kat, pr, res, a.ueberschreiben)
    return 0


def cmd_ketten(a: argparse.Namespace) -> int:
    from .ketten import sichern

    kat, pr, ids = _katalog_pruefen(a.laeufe)
    res = Path(a.results)
    auswahl = [i for i in ids if _ergebnis_status(kat[i], pr[i], res / i) == "vorhanden"]
    fehlt = sorted(set(ids) - set(auswahl))
    if fehlt:
        print(f"ohne passende Ergebnisse in {res} (nicht gesichert): {', '.join(fehlt)}")
    neu = sichern({i: kat[i] for i in auswahl}, pr, res, Path(a.ablage))
    print(f"{len(neu)} Kettensaetze neu abgelegt, {len(auswahl)} Laeufe im Index von {a.ablage}")
    return 0


def cmd_app(a: argparse.Namespace) -> int:
    from .app_bauen import baue_eine_datei, baue_ordner, serve

    if a.eine_datei:
        p = baue_eine_datei(Path(a.eine_datei))
        print(f"App als eine Datei: {p} ({p.stat().st_size / 1e6:.1f} MB); aufs Handy kopieren und im Browser oeffnen")
    if not a.eine_datei or a.serve:
        index = baue_ordner(Path(a.output))
        print(f"App gebaut: {index} (per Doppelklick oeffnen, laeuft offline)")
        if a.serve:
            serve(Path(a.output), a.port)
    return 0


THESIS_IMPORTER = Path("tools/thesis_import/import_data.py")
THESIS_REFERENZ = Path("tools/thesis_import/reference_run.json")
THESIS_QUELLEN = Path("docs/thesis_research/source_audit_2026_10_29/sources.json")


def lade_thesis_importer(root: Path):
    """Laedt den Importer unveraendert aus tools/ (seine Pruefsumme steht im Manifest jedes Imports)."""
    import importlib.util

    pfad = root / THESIS_IMPORTER
    if not pfad.is_file():
        raise SystemExit(f"Importer nicht gefunden: {pfad} (aus dem Hauptverzeichnis des Repositorys aufrufen)")
    spec = importlib.util.spec_from_file_location("thesis_import_data", pfad)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def cmd_thesis_import(a: argparse.Namespace) -> int:
    import sqlite3

    root = Path.cwd()
    imp = lade_thesis_importer(root)
    referenz = None if a.ohne_referenz else Path(a.reference or root / THESIS_REFERENZ)
    try:
        report = imp.run(Path(a.raw_dir), Path(a.output_dir), Path(a.catalog or root / THESIS_QUELLEN),
                         a.download, referenz)
    except (imp.ImportFailure, OSError, sqlite3.Error, KeyError) as e:
        raise SystemExit(f"Import fehlgeschlagen: {e}") from None
    e, m = report["empd"], report["monticchio"]
    print(f"EMPD2: {e['samples']} Proben, {e['measurements']} Messungen, {e['taxon_codes']} Taxoncodes, "
          f"{e['samples_with_fractional_counts']} Proben mit gebrochenen Zaehlungen")
    print(f"Monticchio LGM90D: {m['retained_samples']} von {m['source_samples']} Proben zugeordnet "
          f"({m['exact_depth_matches']} exakt, {m['rounded_depth_matches']} gerundet), {m['excluded_samples']} ausgeschlossen")
    print("Referenz: " + ("nicht geprueft" if referenz is None else f"uebereinstimmend ({referenz})"))
    print(f"Import geschrieben: {a.output_dir}")
    return 0


def cmd_thesis_baseline(a: argparse.Namespace) -> int:
    from . import baseline as bl

    root = Path.cwd()
    ev = bl.lade_evaluator(root)
    out = Path(a.output_dir)
    try:
        metriken = ev.evaluate(Path(a.input_dir), Path(a.policy or root / bl.BASELINE_POLICY),
                               Path(a.config or root / bl.BASELINE_CONFIG), out)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as e:
        raise SystemExit(f"Baseline fehlgeschlagen: {e}") from None
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    print(f"Baseline geschrieben: {out}")
    print(f"manifest.json SHA256: {bl.sha256(out / 'manifest.json')}")
    print(f"{metriken['selected_samples']} Proben ({metriken['threshold_excluded']} unter der Zaehlschwelle), "
          f"{len(metriken['features'])} Merkmale, Puffer {manifest['config']['buffer_km']} km; "
          f"Hauptmodell {metriken['primary_model']}, Vergleich Trainingsmittel; RMSE probengewichtet")
    for z in bl.kompakte_metriken(metriken):
        rolle = ("Hauptmodell" if z["modell"] == metriken["primary_model"] else
                 "Referenz" if z["modell"] == bl.REFERENZMODELL else "Sensitivitaet")
        print(f"  {z['block_grad']:>2} Grad {z['modell']:<13} {rolle:<13} Tann {z['tann_c_rmse']:.3f} degC "
              f"(Skill {z['tann_c_mse_skill']:.3f})  Pann {z['pann_mm_per_year_rmse']:.1f} mm/Jahr "
              f"(Skill {z['pann_mm_per_year_mse_skill']:.3f})")
    if a.ohne_referenz:
        print("Referenz: nicht geprueft")
        return 0
    ref_pfad = Path(a.reference or root / bl.BASELINE_REFERENZ)
    referenz = json.loads(ref_pfad.read_text(encoding="utf-8"))
    abw = bl.referenz_abweichungen(manifest, referenz)
    if abw:
        umgebung = ", ".join(f"{k} {manifest.get(k)} (Referenz {referenz.get(k)})" for k in ("python", "numpy", "scipy"))
        raise SystemExit(f"Referenz abweichend ({ref_pfad}): {', '.join(abw)}; Umgebung: {umgebung}. "
                         f"Ausgabe bleibt zur Pruefung in {out}")
    print(f"Referenz: uebereinstimmend ({ref_pfad})")
    return 0


def cmd_taxa_karten(a: argparse.Namespace) -> int:
    from .taxa_karten import einlesen, lade

    ziel = einlesen(a.diss, a.output)
    k = lade(ziel)
    print(f"{ziel}: {len(k.lat)} Landzellen, {len(k.namen)} Karten, davon {int(k.teilkarte.sum())} Levante-Teilkarten")
    return 0


def cmd_taxa_gbif(a: argparse.Namespace) -> int:
    from .gbif import laden

    print(laden(a.output))
    return 0


def cmd_taxa_lernen(a: argparse.Namespace) -> int:
    import tomllib

    import numpy as np

    from . import taxa_gelernt as tg
    from .taxa_modell import TaxaTf, tf_hash

    with open(a.zuordnung, "rb") as f:
        typen = {t["name"]: t for t in tomllib.load(f)["pollentyp"]}
    with np.load(a.tf) as d:
        temperatur = {"T_ANN": "ann", "T_DJF": "djf"}[str(d["klima"]).split()[0]]
        i = [j for j, (n, b) in enumerate(zip(d["pollentyp"], d["brauchbar"])) if b and not typen[str(n)].get("anbau") and str(n) not in a.ohne]
        namen = tuple(str(d["pollentyp"][j]) for j in i)
        tf = TaxaTf(namen, d["log_l"][i].astype(float), d["temp"].astype(float), d["pann"].astype(float), str(d["klima"]).split()[0])
    fehlt = [n for n in namen if not typen[n].get("epd")]
    if fehlt:
        raise SystemExit(f"{a.zuordnung}: ohne Namen der Pollenproben (epd): {', '.join(fehlt)}")
    ort, klima, anteile = tg.moderne_proben([typen[n]["epd"] for n in namen], a.empd2, a.karten, temperatur)
    da = anteile.sum(axis=1) > 0
    g = tg.lerne(tf, anteile[da], klima[da], tg.zellgewichte(ort[da]), tg.Lernconfig(n_warm=a.warm, n_keep=a.samples, seed=a.seed))
    g.meta["taxa_tf_sha256"] = tf_hash(a.tf)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    g.speichere(a.output)
    z = g.diagnose()
    schlecht = [r["parameter"] for r in z if not (r["rhat"] <= 1.01 and r["ess_bulk"] >= 400)]
    print(f"{len(namen)} Pollentypen, {g.meta['proben']} Proben in {g.meta['zellen']:.0f} Zellen; divergent {sum(g.meta['divergent'])}; "
          f"{len(schlecht)} von {len(z)} Groessen mit R-hat > 1,01 oder ESS < 400 {schlecht[:10]}")
    print(f"Ortsabweichung: {g.s[..., 0].mean():.2f} Grad C, {g.s[..., 1].mean():.0f} mm")
    print(f"-> {a.output}")
    return 0


def cmd_taxa_tf(a: argparse.Namespace) -> int:
    import numpy as np

    from . import taxa_tf as tf
    from .pollenproben import EMPD2_URL

    a.output = a.output or f"data/taxa/transferfunktionen{'' if a.temperatur == 'ann' else '_djf'}.npz"
    typen = tf.lade_zuordnung(a.zuordnung)
    genutzt = {"karten"} | {x.quelle for t in typen for x in (t.auswahl, *t.alternativen)}
    hilfe = dict(karten="kinneret-recon taxa-karten <Ordner diss>", gbif="kinneret-recon taxa-gbif",
                 empd2=f"{EMPD2_URL} dorthin laden")
    for q in tf.QUELLEN:
        if q in genutzt and not Path(getattr(a, q)).is_file():
            raise SystemExit(f"{getattr(a, q)} fehlt: {hilfe[q]}")
    verfahren = tf.VERFAHREN if a.vergleich else (a.verfahren,)
    norm, zeilen, zustand = tf.rechne(tf.Dateien(a.karten, a.gbif, a.empd2, a.temperatur), typen, verfahren, jobs=a.jobs)
    haupt = [d for d in zeilen if d["variante"] == 0]
    for v in verfahren:
        m = {k: np.mean([d[k] for d in haupt if d["verfahren"] == v]) for k in ("auc", "bss", "lss")}
        print(f"{v:5s} Mittel: AUC {m['auc']:.3f}, Brier-Gewinn {m['bss']:.3f}, log-loss-Gewinn {m['lss']:.3f}")
    bestaetigt = {t.name: t.bestaetigt for t in typen}
    spalten = [k for k in zeilen[0] if not k.startswith("_")]
    tabelle = Path(a.output).with_suffix(".csv")
    tabelle.parent.mkdir(parents=True, exist_ok=True)
    with open(tabelle, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(spalten + ["status", "bestaetigt"]) + "\n")
        for d in zeilen:
            f.write(",".join(f"{d[k]:.4g}" if isinstance(d[k], float) else str(d[k]) for k in spalten)
                    + f",{'ok' if tf.brauchbar(d) else 'schwach'},{'ja' if bestaetigt[d['pollentyp']] and d['variante'] == 0 else 'nein'}\n")
        for t in typen:
            if zustand[t.name] != "ok":
                f.write(f"{t.name},{t.auswahl.quelle},{t.auswahl}," + "," * (len(spalten) - 3) + f"{zustand[t.name]},"
                        f"{'ja' if t.bestaetigt else 'nein'}\n")
    tf.speichere(a.output, norm, zeilen, a.verfahren, a.temperatur)
    for d in haupt:
        if d["verfahren"] == a.verfahren:
            print(f"  {d['pollentyp']:27s} {d['quelle']:6s} {d['vorkommen']:5d} Vorkommen  AUC {d['auc']:.2f}  Brier-Gewinn {d['bss']:5.2f}  "
                  f"T {d['T_05']:.0f}-{d['T_95']:.0f} Grad C  P {d['P_05']:.0f}-{d['P_95']:.0f} mm"
                  + ("" if tf.brauchbar(d) else "  SCHWACH"))
    for n, s in zustand.items():
        if s != "ok":
            print(f"  {n:27s} keine Funktion: {s}")
    print(f"geschrieben: {a.output} ({a.verfahren}), {tabelle}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kinneret-recon", description="Bayessche Klimarekonstruktion See Genezareth")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="kompletten Lauf ausfuehren")
    r.add_argument("-c", "--config", help="TOML-Konfiguration")
    r.add_argument("--legacy", action="store_true", help="exakt wie das Originalskript (Tag v0.1.0)")
    r.add_argument("-o", "--output", help="Ausgabeverzeichnis")
    r.add_argument("--data", help="Verzeichnis der Eingangsdaten")
    r.add_argument("--chains", type=int)
    r.add_argument("--samples", type=int, help="Iterationen je Kette")
    r.add_argument("--burn-in", dest="burn_in", type=int)
    r.add_argument("--thin", type=int)
    r.add_argument("--seed", type=int)
    r.add_argument("--no-hastings-fix", action="store_true", help="Hastings-Korrektur wie im Original (ohne kappa)")
    r.add_argument("--quantiles", choices=["samples", "kde"])
    r.add_argument("--no-plots", action="store_true", help="keine Abbildungen und kein Bericht")
    r.add_argument("--no-report", action="store_true")
    r.add_argument("--from-run", dest="from_run", help="Ketten eines frueheren Laufs neu auswerten (kein Sampling)")
    r.add_argument("--reconstruction", choices=["mean", "mixture"],
                   help="Rekonstruktion als Mittelwert der Biom-Klimawerte oder als Mischverteilung (Gl. 3)")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="Rekonstruktionen mehrerer Laeufe vergleichen")
    c.add_argument("runs", nargs="+", help="Laufverzeichnisse, optional als Name=Pfad")
    c.add_argument("-o", "--output", default="results/vergleich")
    c.add_argument("--data", default="data/in")
    c.set_defaults(func=cmd_compare)

    g = sub.add_parser("config", help="Vorlage einer Konfigurationsdatei schreiben")
    g.add_argument("path", nargs="?", default="config.toml")
    g.add_argument("--legacy", action="store_true")
    g.set_defaults(func=cmd_config)

    from . import cru

    x = sub.add_parser("cru-extract", help="CRU-Ausschnitt eines Standorts aus den Rohdateien erzeugen")
    x.add_argument("raw", help="Verzeichnis der Rohdateien (CRU TS 4.07 *.dat.nc.gz, CRU CL 2.0 grid_10min_*.dat.gz)")
    x.add_argument("--standort", help="Schluessel im Standort-Register (Standard: kinneret)")
    x.add_argument("-o", "--output", help="Zieldatei (Standard: [cru] datei des Standorts, z. B. data/in/cru_levante.npz)")
    x.add_argument("--download", action="store_true", help="fehlende Rohdateien von crudata.uea.ac.uk laden (~320 MB)")
    x.set_defaults(func=cmd_cru_extract)

    q = sub.add_parser("cru-prior", help="Prior des rezenten Klimas fuer ein Einzugsgebiet aus CRU-Daten berechnen")
    q.add_argument("--standort", help="Schluessel im Standort-Register (Standard: kinneret); liefert "
                   "Lage, Hoehe, Ausschnitt und Einzugsgebiet, die folgenden Optionen ueberschreiben sie")
    q.add_argument("--cru", help="Ausschnitt (kinneret-recon cru-extract; Standard: der des Standorts)")
    q.add_argument("-r", "--radius", type=float, nargs="+", help="Radius(e) des Einzugsgebiets [km]")
    q.add_argument("--kernel", choices=cru.KERNELS,
                   help="Entfernungsgewichtung: gauss (sigma = R/2), uniform, linear (1 - d/R)")
    q.add_argument("--period", type=int, nargs=2, default=[1961, 1990], metavar=("VON", "BIS"))
    q.add_argument("--target-period", type=int, nargs=2, default=[1991, 2020], metavar=("VON", "BIS"),
                   help="Zeitraum der juengsten Altersstufe; Abstand geht als Unsicherheit ein")
    q.add_argument("--no-target-period", action="store_true", help="ohne Zeitraum-Komponente")
    q.add_argument("--lapse-rate", type=float, help="Hoehenkorrektur von T [degC/km] auf --ref-elevation")
    q.add_argument("--ref-elevation", type=float, help="Bezugshoehe [m] (Standard: Hoehe des Standorts)")
    q.add_argument("--lat", type=float, help="Mittelpunkt des Einzugsgebiets (Standard: Lage des Standorts)")
    q.add_argument("--lon", type=float)
    q.add_argument("--alt-radii", type=float, nargs="+", help="alternative Radien fuer die Repraesentativitaet [km]")
    q.add_argument("--extra-temp-sd", type=float, default=0.0, help="zusaetzlicher Fehler fuer T [degC]")
    q.add_argument("--extra-pann-rel-sd", type=float, default=0.0, help="zusaetzlicher relativer Fehler fuer P")
    q.add_argument("--temperatur", choices=("djf", "ann"), default="djf",
                   help="djf: Winter (Biom-Modell), ann: Jahresmittel (Taxon-Modell)")
    q.add_argument("--toml", help="Prior als [sampler]-Abschnitt in diese Datei schreiben")
    q.add_argument("--json", help="alle Kennzahlen als JSON")
    q.add_argument("--cells", help="beteiligte Gitterzellen mit Gewichten als CSV")
    q.set_defaults(func=cmd_cru_prior)

    k = sub.add_parser("katalog", help="Lauf-Katalog anzeigen und pruefen (reference/laeufe/*/lauf.toml)")
    k.add_argument("laeufe", nargs="*", help="nur diese Laeufe")
    k.add_argument("--results", default="results", help="Verzeichnis der Ergebnisse")
    k.add_argument("--faktoren", action="store_true", help="Faktor-Register anzeigen")
    k.set_defaults(func=cmd_katalog)

    b = sub.add_parser("batch", help="fehlende oder veraltete Laeufe des Katalogs rechnen, danach app-daten")
    b.add_argument("laeufe", nargs="*", help="nur diese Laeufe (Standard: alle)")
    b.add_argument("--results", default="results", help="Verzeichnis der Ergebnisse (je Lauf ein Unterordner)")
    b.add_argument("-n", "--dry-run", action="store_true", help="nur anzeigen, was gerechnet wuerde")
    b.add_argument("--neu", action="store_true", help="auch vorhandene Ergebnisse neu rechnen")
    b.add_argument("--plots", action="store_true", help="Abbildungen und Bericht je Lauf erzeugen")
    b.add_argument("--ketten", metavar="ABLAGE",
                   help="Ablage der Ketten (Daten-Repo); passende Ketten werden neu ausgewertet statt gesampelt")
    b.add_argument("--ueberschreiben", action="store_true",
                   help="Tabellen und Metadaten im Katalog-Ordner durch die neuen ersetzen (sonst nur fehlende)")
    b.set_defaults(func=cmd_batch)

    d = sub.add_parser("app-daten", help="kompakte Zusammenfassungen (app.json) aus vorhandenen Ergebnissen schreiben")
    d.add_argument("laeufe", nargs="*", help="nur diese Laeufe (Standard: alle)")
    d.add_argument("--results", default="results", help="Verzeichnis der Ergebnisse (je Lauf ein Unterordner)")
    d.add_argument("--ueberschreiben", action="store_true",
                   help="Tabellen und Metadaten im Katalog-Ordner durch die neuen ersetzen (sonst nur fehlende)")
    d.set_defaults(func=cmd_app_daten)

    kt = sub.add_parser("ketten", help="Ketten der Laeufe in einer Ablage (Daten-Repo) sichern")
    kt_sub = kt.add_subparsers(dest="aktion", required=True)
    ks = kt_sub.add_parser("sichern", help="Ketten aus results/<lauf>/ nach <ablage>/ketten/<fingerabdruck>/ kopieren")
    ks.add_argument("ablage", help="Ordner der Ablage, z. B. ../kinneret_reconstruction_laeufe")
    ks.add_argument("laeufe", nargs="*", help="nur diese Laeufe (Standard: alle mit Ergebnissen)")
    ks.add_argument("--results", default="results")
    ks.set_defaults(func=cmd_ketten)

    w = sub.add_parser("app", help="App bauen (offline-faehig): Ordner mit index.html oder eine einzige HTML-Datei")
    w.add_argument("-o", "--output", default="results/app", help="Zielordner")
    w.add_argument("--eine-datei", dest="eine_datei", nargs="?", const="results/kinneret-app.html", metavar="DATEI",
                   help="eine einzige HTML-Datei (fuers Handy), Standard results/kinneret-app.html")
    w.add_argument("--serve", action="store_true", help="Ordner bauen und ueber einen lokalen Server bereitstellen")
    w.add_argument("--port", type=int, default=8000)
    w.set_defaults(func=cmd_app)

    t = sub.add_parser("thesis-import", help="EMPD2 und Monticchio aus gesperrten Quellen importieren "
                       "(tools/thesis_import/, ohne Harmonisierung und Modellfreigabe)")
    t.add_argument("--raw-dir", required=True, help="Verzeichnis der Quelldateien")
    t.add_argument("--output-dir", required=True, help="neues Zielverzeichnis (darf noch nicht bestehen)")
    t.add_argument("--catalog", help=f"Quellenregister (Standard: {THESIS_QUELLEN})")
    t.add_argument("--download", action="store_true", help="nur fehlende gesperrte Quelldateien laden (PANGAEA)")
    t.add_argument("--reference", help=f"gespeicherter Referenzlauf (Standard: {THESIS_REFERENZ})")
    t.add_argument("--ohne-referenz", action="store_true", help="keinen Abgleich mit einem Referenzlauf")
    t.set_defaults(func=cmd_thesis_import)

    from .baseline import BASELINE_CONFIG, BASELINE_POLICY, BASELINE_REFERENZ

    v = sub.add_parser("thesis-baseline", help="moderne raeumliche Shared37-Validierung nachrechnen "
                       "(tools/thesis_import/evaluate_shared2025.py, keine fossilen Klimakurven)")
    v.add_argument("--input-dir", required=True, help="Ausgabe von prepare_shared2025.py (Shared37-Tabellen)")
    v.add_argument("--output-dir", required=True, help="neues Zielverzeichnis (darf noch nicht bestehen)")
    v.add_argument("--policy", help=f"Merkmalsrichtlinie (Standard: {BASELINE_POLICY})")
    v.add_argument("--config", help=f"feste Versuchskonfiguration (Standard: {BASELINE_CONFIG})")
    v.add_argument("--reference", help=f"gespeichertes Referenzmanifest (Standard: {BASELINE_REFERENZ})")
    v.add_argument("--ohne-referenz", action="store_true", help="keinen Abgleich mit dem Referenzmanifest")
    v.set_defaults(func=cmd_thesis_baseline)

    tk = sub.add_parser("taxa-karten", help="Verbreitungskarten und Klima der Dissertation aus dem Ordner diss einlesen "
                        "(nur lesend, lokale Datei, wird nicht eingecheckt)")
    tk.add_argument("diss", help="Ordner diss")
    tk.add_argument("-o", "--output", default="_local_data/taxa_karten.npz")
    tk.set_defaults(func=cmd_taxa_karten)

    tg = sub.add_parser("taxa-gbif", help="Fundkarten der Zeigerarten von GBIF laden (lokale Datei, nicht eingecheckt)")
    tg.add_argument("-o", "--output", default="_local_data/gbif_karten.npz")
    tg.set_defaults(func=cmd_taxa_gbif)

    tt = sub.add_parser("taxa-tf", help="Transferfunktionen je Pollentyp trainieren und raeumlich pruefen")
    tt.add_argument("zuordnung", nargs="?", default="data/taxa/zuordnung_kinneret.toml")
    tt.add_argument("--karten", default="_local_data/taxa_karten.npz")
    tt.add_argument("--gbif", default="_local_data/gbif_karten.npz")
    tt.add_argument("--empd2", default="_local_data/empd2/empd2.sqlite3")
    tt.add_argument("--temperatur", choices=("ann", "djf"), default="ann",
                    help="Jahresmittel (ann) oder Mittel Dezember bis Februar (djf)")
    tt.add_argument("-o", "--output", help="Standard: data/taxa/transferfunktionen.npz bzw. transferfunktionen_djf.npz")
    tt.add_argument("--verfahren", choices=("glm", "nnet"), default="glm", help="gespeichertes Verfahren")
    tt.add_argument("--vergleich", action="store_true", help="beide Verfahren bewerten (langsamer)")
    tt.add_argument("-j", "--jobs", type=int, default=4)
    tt.set_defaults(func=cmd_taxa_tf)

    tl = sub.add_parser("taxa-lernen", help="Klimawerte und Gewichte der Pollentypen aus modernen Pollenproben lernen")
    tl.add_argument("zuordnung", help="wie bei taxa-tf, je Typ zusaetzlich epd = [Namen in den Pollenproben]")
    tl.add_argument("--tf", required=True, help="Transferfunktionen (.npz aus taxa-tf)")
    tl.add_argument("--karten", default="_local_data/taxa_karten.npz", help="nur fuer das Klima der Proben")
    tl.add_argument("--empd2", default="_local_data/empd2/empd2.sqlite3")
    tl.add_argument("--ohne", nargs="*", default=(), help="Pollentypen weglassen")
    tl.add_argument("--warm", type=int, default=1000)
    tl.add_argument("--samples", type=int, default=1000, help="Stichproben je Kette")
    tl.add_argument("--seed", type=int, default=2023)
    tl.add_argument("-o", "--output", required=True)
    tl.set_defaults(func=cmd_taxa_lernen)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
