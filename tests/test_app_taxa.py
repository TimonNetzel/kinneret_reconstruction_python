"""App-Daten des Taxon-Modells: Kennzeichen, Zusammenfassung eines kurzen Laufs, Trennung von oeffentlicher und privater App.

Die echten Laeufe sind Ergebnisse und liegen im privaten Daten-Repo; dort prueft tests/test_app_daten.py ihre Zahlen. Hier
genuegen kurze Ketten mit den oeffentlichen Kinneret-Daten; Birkat Ram bekommt kuenstliche Kerndaten daraus."""

import csv
import dataclasses
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kinneret_recon import app_taxa
from kinneret_recon.app_bauen import baue_eine_datei, baue_ordner, lade_daten
from kinneret_recon.config import Config
from kinneret_recon.pipeline import execute, write_toml

ROOT = Path(__file__).resolve().parents[1]
OEFFENTLICH = json.loads((ROOT / "reference/app/katalog.json").read_text(encoding="utf-8"))


def _config(lauf: str, standort: str = "kinneret") -> Config:
    """Kurzer Lauf mit denselben Schaltern wie die Konfigurationen im Daten-Repo."""
    anker, soreq, medstack = app_taxa.LAEUFE[lauf][0]
    cfg = Config.from_toml(ROOT / f"configs/taxa_multiproxy_{standort}.toml")
    mit = {"Soreq": soreq, "Medstack": medstack, "Baumpollen": False}
    s = dataclasses.replace(cfg.sampler, sample_length=12_000, burn_in=4_000, thin=20, n_chains=2,
                            referenzen=tuple(dataclasses.replace(r, nur_vergleich=not mit[r.name]) for r in cfg.sampler.referenzen))
    if not anker:
        s = dataclasses.replace(s, **(dict(recent_temp_sd=1e4, recent_pann_mean=1e7, recent_pann_sd=1e7) if soreq else dict(use_calibration=False)))
    return dataclasses.replace(cfg, sampler=s, plots=False, report=False)


def _kern_wie_birkat_ram(ziel: Path) -> None:
    """Kuenstlicher Kern im Format von Birkat Ram (tools/birkat_ram_daten.py): acht Pollentypen des Modells, drei
    Kulturbaeume und der Rest, Zahlen aus dem oeffentlichen Kinneret-Kern."""
    shutil.copytree(ROOT / "data/in", ziel, ignore=shutil.ignore_patterns("standort.toml", "cru*"))
    with np.load(ROOT / "data/in/core_data.npz") as d:
        namen, sp, ap = [str(n) for n in d["taxa_names"]], d["taxa_spectrum_depth"], d["ap_depth"]
    wahl = [*Config.from_toml(ROOT / "configs/taxa_multiproxy_birkat_ram.toml").sampler.taxa, "Olea europaea", "Juglans regia", "Vitis"]
    teil = sp[:, [namen.index(n) for n in wahl]]
    np.savez(ziel / "core_data.npz", taxa_spectrum_depth=np.column_stack([teil, sp.sum(axis=1) - teil.sum(axis=1)]),
             taxa_names=np.array([*wahl, "Uebrige Pollentypen"]), biomes_assign=np.ones((len(wahl) + 1, 1)), ap_depth=ap)


def _pruefungen() -> dict:
    """Erfundene Pruefungen im Format des Daten-Repos: eine fuer Kinneret, eine allgemeine mit zwei Fassungen, eine Wiederholung ohne Bereich."""
    t = lambda s: {"de": s, "en": s}
    u = lambda gut: {"text": t("taugt" if gut else "taugt nicht"), "gut": gut}
    z = lambda name, x, lo, hi, reihe=0: {"gruppe": t("Temperatur"), "label": t(name), "reihe": reihe, "wert": x, "lo": lo, "hi": hi, "urteil": u((lo or -1) > 0),
                                          "zellen": [{"wert": 0.25, "stellen": 0, "art": "%"}, None]}
    p = lambda key, gruppe, zeilen, gut, **k: {
        "key": key, "gruppe": gruppe, "standort": None, "titel": t("Test " + key), "frage": t("Frage?"), "satz": t("Fehler {fehler}."),
        "werte": {"fehler": {"wert": 2.27, "stellen": 1, "art": "", "einheit": "°C"}}, "urteile": [{"was": t("Orte"), **u(gut)}], "achse": t("Gewinn (0 = nichts)"),
        "bereich": [-1, 1], "spalten": [t("a"), t("b")], "zeilen": zeilen, "regel": t("Regel."), "bericht": "BERICHT.md", "quellen": ["x.csv"], **k}
    return {"format": 1, "gruppen": [{"key": "seen", "titel": t("Am See"), "text": t("")}, {"key": "europa", "titel": t("Anderswo"), "text": t("GEHEIM")}],
            "pruefungen": [p("see", "seen", [z("eins", 0.1, -2.5, 0.4)], False, standort="kinneret"), p("see2", "seen", [z("eins", -0.1, -0.5, 0.4)], False, standort="birkat_ram"),
                           p("allgemein", "europa", [z("eins", 0.6, 0.2, 0.8), z("eins", -0.2, -0.4, 0.1, 1)], True, reihen=[t("neu"), t("alt")]),
                           p("nochmal", "europa", [z("eins", -0.8, None, None)], False, wiederholung=True, bereich=None)]}


@pytest.fixture(scope="module")
def privat(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("taxa")
    (tmp / "configs").mkdir()
    _kern_wie_birkat_ram(tmp / "kern")
    for ort in ("kinneret", "birkat_ram"):
        for lauf in app_taxa.LAEUFE:
            cfg = dataclasses.replace(_config(lauf, ort), output_dir=str(tmp / f"results/beitraege_{ort}_{lauf}"))
            if ort == "birkat_ram":
                cfg = dataclasses.replace(cfg, data_dir=str(tmp / "kern"))
            write_toml(cfg, tmp / f"configs/{ort}_{lauf}.toml")
            execute(cfg, ROOT, log=lambda *a: None)
        app_taxa.schreibe_privat(ort, tmp / "results", ROOT, tmp / "app", tmp / "configs", str(tmp / f"configs/{ort}_alles.toml"), log=lambda *a: None)
    (tmp / "app/pruefungen.json").write_text(json.dumps(_pruefungen()), encoding="utf-8")
    return tmp


def test_kennzeichen():
    k = lambda p, a, h: app_taxa.kennzeichen(dict(pollen=p, anker=a, alles=h, isotope=True, ohne_soreq=True, ohne_medstack=True))
    assert [k(1, 0, 0), k(0, 1, 1), k(0, 0, 1), k(0, 0, 0)] == ["pollen", "anker", "reihen", "nicht"]


def test_aenderung():
    alter = np.arange(0, 9001, 50.0)
    x = np.where(alter < 2000, 1.0, 3.0) + np.linspace(-0.1, 0.1, 201)[:, None] * (alter >= 4000)
    a = app_taxa.aenderungen(x, alter)
    assert a["2-4"] == dict(median=2.0, lo=2.0, hi=2.0, gesichert=True)
    assert a["6.5-9"] == dict(median=2.0, lo=1.905, hi=2.095, gesichert=True)
    assert not app_taxa.aenderungen(np.linspace(-1, 1, 201)[:, None] * (alter >= 2000), alter)["4-6.5"]["gesichert"]


def test_zusammenfassung(privat):
    d = json.loads((privat / "app/laeufe/taxa_kinneret.json").read_text(encoding="utf-8"))
    assert d["modell"] == "taxa" and d["temperatur"] == "T_ANN" and d["gruppen"]["labels"][3] == "Q. calliprinos"
    rows = list(csv.DictReader(open(privat / "results/beitraege_kinneret_alles/rekonstruktion_alter.csv", encoding="utf-8")))
    rk = d["rekonstruktion"]["alter"]
    for g, spalte, tol in (("T", "T_ANN", 6e-4), ("P", "P_ANN", 0.06)):
        for q, name in (("q2_5", "q2.5"), ("q50", "q50"), ("q97_5", "q97.5"), ("mittel", "mean")):
            np.testing.assert_allclose(rk["mean"][g][q], [float(r[f"{spalte}_{name}"]) for r in rows], atol=tol)
        assert np.shape(rk["mean"]["dichte"][g]) == (len(rows), len(d["rekonstruktion"]["raster"][g]))
    assert "mixture" not in rk  # gehoert zum Biom-Modell
    for k, name in enumerate(d["gruppen"]["namen"]):
        np.testing.assert_allclose(d["biome"]["alter"]["q50"][k], [float(r[f"anteil_{name}_median"]) for r in rows], atol=1e-4)
    assert d["ap"]["kalibrierung_alter"] is None and list(d["kalibrierung"]) == ["T0", "P0", "rho[Soreq]", "rho[Medstack]"]
    assert [(r["name"], r["benutzt"], r["aus_kern"]) for r in d["reihen"]] == [("Soreq", True, False), ("Medstack", True, False), ("Baumpollen", False, True)]
    tf = d["transferfunktionen"]
    assert np.shape(tf["dichte_posterior"]) == np.shape(tf["dichte_prior"]) == (9, len(tf["raster"]["P"]), len(tf["raster"]["T"]))
    # Klimawerte liegen im Raster (die Achsen des Biom-Modells reichen nicht)
    assert max(tf["P"]["posterior"]["q97_5"]) <= tf["raster"]["P"][-1] and max(tf["T"]["posterior"]["q97_5"]) <= tf["raster"]["T"][-1]
    # ohne wirksamen Anker kein Prior; der Text sagt, was eingeht
    for lauf in ("pollen", "isotope"):
        o = json.loads((privat / f"app/laeufe/taxa_kinneret_{lauf}.json").read_text(encoding="utf-8"))
        assert o["kalibrierung"]["T0"]["prior"] is None and o["kalibrierung"]["T0"]["kurve"]["prior"] is None
        assert "kein Klimaanker" in o["methoden"]["de"] and "no climate anchor" in o["methoden"]["en"]
    assert d["methoden"]["de"].startswith("Methodenentwurf.") and "keine unabhängige Bestätigung" in d["methoden"]["de"]


def test_falscher_lauf_faellt_auf(privat, tmp_path):
    shutil.copytree(privat / "results", tmp_path / "results")
    shutil.rmtree(tmp_path / "results/beitraege_kinneret_pollen")
    shutil.copytree(privat / "results/beitraege_kinneret_anker", tmp_path / "results/beitraege_kinneret_pollen")
    with pytest.raises(ValueError, match="passen nicht"):
        app_taxa.schreibe_privat("kinneret", tmp_path / "results", ROOT, tmp_path / "app", privat / "configs",
                                 str(privat / "configs/kinneret_alles.toml"), log=lambda *a: None)


def test_katalog_mit_privaten_laeufen(privat):
    k, standorte, laeufe = lade_daten(ROOT, privat / "app")
    assert [l["id"] for l in k["laeufe"][:12]] == [app_taxa.lauf_id(o, n) for o in ("kinneret", "birkat_ram") for n in app_taxa.LAEUFE]
    assert k["laeufe"][12:] == OEFFENTLICH["laeufe"]  # das Biom-Modell bleibt unveraendert
    assert [s["key"] for s in k["standorte"]] == ["kinneret", "birkat_ram"] == list(standorte)
    assert k["standorte"][1]["standard_lauf"] == "taxa_birkat_ram" and not k["standorte"][1]["standard_lauf_biom"]
    assert k["standard_lauf"] == "taxa_kinneret" and k["standorte"][0]["standard_lauf_biom"] == "standard_v3"
    assert set(laeufe) == {l["id"] for l in k["laeufe"] if l["app_json"]}


def test_pruefungen_nur_wenn_vorhanden(privat, tmp_path):
    k, _, _ = lade_daten(ROOT, privat / "app")
    assert k["pruefungen"] == _pruefungen()
    shutil.copytree(privat / "app", tmp_path / "app")
    (tmp_path / "app/pruefungen.json").unlink()
    assert "pruefungen" not in lade_daten(ROOT, tmp_path / "app")[0]
    assert "pruefungen" not in OEFFENTLICH


def test_zweiter_standort(privat):
    """Birkat Ram steht nicht im oeffentlichen Katalog; Beschreibung und Spektren kommen aus dem privaten Ordner."""
    index = json.loads((privat / "app/index.json").read_text(encoding="utf-8"))
    assert [s["key"] for s in index["standorte"]] == ["birkat_ram"]
    st = json.loads((privat / "app/standort_birkat_ram.json").read_text(encoding="utf-8"))
    d = json.loads((privat / "app/laeufe/taxa_birkat_ram.json").read_text(encoding="utf-8"))
    assert st["name"]["de"] == "Birkat Ram" and st["taxa"]["namen"][-1] == "Uebrige Pollentypen" and st["biome"]["labels"] == []
    np.testing.assert_allclose(np.sum(st["spektrum_alter"], axis=1), 1, atol=1e-3)
    i = [st["taxa"]["namen"].index(n) for n in d["gruppen"]["namen"]]
    np.testing.assert_allclose(np.array(st["spektrum_alter"])[:, i].sum(axis=1), d["abdeckung"]["alter"], atol=1e-3)
    beschreibung = {l["id"]: l["beschreibung"]["de"] for l in index["laeufe"]}
    assert "acht Pollentypen" in beschreibung["taxa_birkat_ram"] and "neun Pollentypen" in beschreibung["taxa_kinneret"]
    hinweis = {l["id"]: l["hinweis"]["de"] for l in index["laeufe"]}
    assert "fünf Proben" in hinweis["taxa_birkat_ram_pollen"] and "fünf Proben" not in hinweis["taxa_kinneret"]
    assert "hinweis" in index["herkunft"]["birkat_ram"] and "hinweis" not in index["herkunft"]["kinneret"]


def test_oeffentliche_app_ohne_private_laeufe(tmp_path, monkeypatch):
    """Ohne --privat ist nichts aus dem privaten Ordner in der App, auch wenn er daneben liegt."""
    root = tmp_path / "repo"
    root.mkdir()
    for n in ("reference", "data", "docs"):
        (root / n).symlink_to(ROOT / n)
    geheim = root / app_taxa.PRIVAT_DIR
    geheim.mkdir(parents=True)
    (geheim / "index.json").write_text('{"laeufe": "GEHEIM"}')
    (geheim / "pruefungen.json").write_text(json.dumps(_pruefungen()))
    html = baue_eine_datei(tmp_path / "app.html", root).read_text(encoding="utf-8")
    ordner = baue_ordner(tmp_path / "app", root).parent
    texte = [html, *(p.read_text(encoding="utf-8") for p in ordner.rglob("*.js"))]
    for t in texte:
        assert "GEHEIM" not in t and '"modell":"taxa"' not in t and '"privat":true' not in t and "Birkat" not in t
    assert not re.search(r'id="kr-lauf-taxa', html) and not list(ordner.glob("daten/laeufe/taxa*"))
    assert lade_daten(root)[0] == OEFFENTLICH


def test_im_browser(privat, tmp_path):
    if shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], capture_output=True).returncode:
        pytest.skip("node oder Playwright fehlt")
    datei = baue_eine_datei(tmp_path / "app.html", ROOT, privat / "app")
    r = subprocess.run(["node", str(ROOT / "tools/app_taxa_pruefen.js"), str(datei)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
