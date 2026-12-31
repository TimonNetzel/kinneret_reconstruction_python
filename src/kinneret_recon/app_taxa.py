"""App-Daten fuer das Taxon-Modell (Klimawerte je Pollentyp) und die Frage "Woher kommt die Kurve?".

Die sechs Laeufe je Standort unterscheiden sich nur in Klimaanker, Soreq und Medstack (LAEUFE). Ihre Zusammenfassungen
sind Ergebnisse und liegen deshalb nicht in diesem oeffentlichen Repo, sondern in einem privaten Ordner (Voreinstellung
_local_data/app, von Git ausgenommen):

    index.json          Beschreibung der Laeufe, Aenderungen gegen 0-2 ka und Kennzeichen
    laeufe/<id>.json    Inhalt wie reference/laeufe/<id>/app.json
    pruefungen.json     Ansicht "Pruefungen" (freiwillig): Urteile, Werte und Texte, erzeugt im Daten-Repo
    standort_<key>.json Taxa, Spektren und Baumpollen eines Standorts, der nicht im oeffentlichen Katalog steht

``kinneret-recon app-taxa`` schreibt ihn aus fertigen Laeufen, ``kinneret-recon app --privat`` nimmt ihn in die App auf.
Ohne ``--privat`` wird er nie gelesen."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

from .katalog import Lauf, _t
from .katalog import standort as finde_standort

PRIVAT_DIR = Path("_local_data/app")
FORMAT = 1
JUNG = (0, 2000)  # Bezugszeit [cal BP], oberes Ende ausgeschlossen
FENSTER = {"2-4": (2000, 4000), "4-6.5": (4000, 6500), "6.5-9": (6500, 9001)}
RASTER = {"T": (-5.0, 30.0, 0.5), "P": (0.0, 1500.0, 20.0)}  # Dichten der Rekonstruktion
RASTER_TF = {"T": (-5.0, 30.0, 1.0), "P": (0.0, 2200.0, 40.0)}  # Klimawerte der Pollentypen
FARBE = "#257de0"
SCHALTER = ("anker", "soreq", "medstack")
HAUPT = "alles"
# Lauf: (Klimaanker, Soreq, Medstack), Titel; der Hauptlauf steht in der App vorn
LAEUFE: dict[str, tuple[tuple[bool, bool, bool], dict[str, str], dict[str, str]]] = {
    "alles": ((True, True, True), _t("Hauptlauf: Pollen, Klimaanker, Soreq und Medstack", "Main run: pollen, climate anchor, Soreq and Medstack"),
              _t("Rekonstruktion aus {n} Pollentypen, kalibriert am heutigen Klima (Klimaanker), an Soreq ($P$) und an Medstack ($T$).",
                 "Reconstruction from {n} pollen types, calibrated to the present-day climate (climate anchor), Soreq ($P$) and Medstack ($T$).")),
    "pollen": ((False, False, False), _t("Nur Pollen", "Pollen only"),
               _t("Pollenanteile und Vorwissen aus den Verbreitungskarten, ohne Klimaanker und ohne Isotopenreihen.",
                  "Pollen percentages and prior knowledge from the distribution maps, without climate anchor and isotope records.")),
    "anker": ((True, False, False), _t("Pollen und Klimaanker", "Pollen and climate anchor"),
              _t("Wie der Hauptlauf, aber ohne Soreq und Medstack.", "As the main run, but without Soreq and Medstack.")),
    "isotope": ((False, True, True), _t("Pollen und Isotopenreihen", "Pollen and isotope records"),
                _t("Wie der Hauptlauf, aber der Klimaanker ist so breit gesetzt, dass er nichts festlegt.",
                   "As the main run, but the climate anchor is set so wide that it does not constrain anything.")),
    "ohne_soreq": ((True, False, True), _t("Ohne Soreq", "Without Soreq"),
                   _t("Wie der Hauptlauf, aber Soreq ist zurückgehalten und wird nur daneben gezeigt.",
                      "As the main run, but Soreq is held out and only shown alongside.")),
    "ohne_medstack": ((True, True, False), _t("Ohne Medstack", "Without Medstack"),
                      _t("Wie der Hauptlauf, aber Medstack ist zurückgehalten und wird nur daneben gezeigt.",
                         "As the main run, but Medstack is held out and only shown alongside.")),
}
HINWEIS = _t("Methodenentwurf, keine geprüfte Fossilrekonstruktion. Aus den Pollen allein ist keine Änderung gegen 0–2 ka gesichert; das "
             "Niveau setzt der Klimaanker, „vor 2 ka wärmer“ ist nur mit Medstack gesichert.",
             "Method draft, not a verified fossil reconstruction. No change relative to 0–2 ka is established by the pollen alone; the "
             "level is set by the climate anchor, “warmer before 2 ka” is established only with Medstack.")
# Zusatz je Standort (docs/birkat_ram.md)
HINWEIS_ORT = {"birkat_ram": _t(
    "Vor 6,5 ka liegen nur fünf Proben, und die Zuordnung der Pollentypen ist unbestätigt. Der Rückgang der laubwerfenden Eichen nach 2,5 ka wird "
    "auf Rodung zurückgeführt; das betrifft auch die Bezugszeit 0–2 ka.",
    "There are only five samples before 6.5 ka, and the assignment of the pollen types is unconfirmed. The decline of the deciduous oaks after 2.5 ka is "
    "attributed to clearing; this also affects the reference period 0–2 ka.")}
ZAHLWORT = {8: _t("acht", "eight"), 9: _t("neun", "nine")}
# Kennzeichen in der Reihenfolge der Pruefung: der erste Lauf, in dem die Aenderung gesichert ist
HERKUNFT = (("pollen", "pollen"), ("anker", "anker"), ("alles", "reihen"))
ROLLEN = {"taxa_haupt": _t("Hauptlauf, Taxon-Modell", "Main run, taxon model"),
          "taxa_beitrag": _t("Beitrag von Anker und Reihen, Taxon-Modell", "Contribution of anchor and records, taxon model")}


def lauf_id(standort: str, lauf: str) -> str:
    return f"taxa_{standort}" + ("" if lauf == HAUPT else f"_{lauf}")


def kurzname(taxon: str) -> str:
    return re.sub(r"\s+type$", "", taxon).replace("Quercus ", "Q. ")


# ---------------------------------------------------------------------------------------------------------------------
# Herkunft der Aenderungen

def aenderung(x: np.ndarray, alter: np.ndarray, fenster: tuple[float, float]) -> np.ndarray:
    """Mittel im Fenster minus Mittel in JUNG je Stichprobe; x (Stichproben, Altersstufen)."""
    m = lambda lo, hi: x[:, (alter >= lo) & (alter < hi)].mean(axis=1)
    return m(*fenster) - m(*JUNG)


def aenderungen(x: np.ndarray, alter: np.ndarray) -> dict[str, dict[str, Any]]:
    """Je Fenster Median und 95-%-Bereich der Aenderung; gesichert heisst: der Bereich schliesst 0 aus."""
    out = {}
    for name, f in FENSTER.items():
        m, lo, hi = (float(v) for v in np.quantile(aenderung(x, alter, f), (0.5, 0.025, 0.975)))
        out[name] = {"median": round(m, 4), "lo": round(lo, 4), "hi": round(hi, 4), "gesichert": lo > 0 or hi < 0}
    return out


def kennzeichen(gesichert: dict[str, bool]) -> str:
    """gesichert[Lauf] -> "pollen", "anker", "reihen" oder "nicht" (Regel 2 in BEITRAEGE.md des Daten-Repos)."""
    return next((k for lauf, k in HERKUNFT if gesichert[lauf]), "nicht")


# ---------------------------------------------------------------------------------------------------------------------
# Teile der Zusammenfassung eines Laufs (app_daten.zusammenfassung)

def anker_aktiv(s) -> bool:
    """Der Klimaanker legt etwas fest: Kalibrierung an und Sd nicht absichtlich riesig (Lauf "isotope")."""
    return bool(s.use_calibration and s.recent_temp_sd < 100)


def gruppen(setup) -> dict[str, list[str]]:
    namen = list(setup.taxa_tf.namen)
    return {"labels": [kurzname(n) for n in namen], "namen": namen, "farben": [FARBE] * len(namen)}


def vergleichsreihen(setup, post, t: np.ndarray, p: np.ndarray) -> list[dict[str, Any]]:
    """Je Reihe der standardisierte Verlauf (positiv: feuchter bzw. waermer) neben der Rekonstruktion."""
    from .app_daten import _r, _skalar

    out = []
    for i, r in enumerate(setup.reihen + setup.nur_vergleich):
        x = t if r.ref.groesse == "T" else p
        z = r.mittel(x)
        z = (z - z.mean(axis=1, keepdims=True)) / z.std(axis=1, keepdims=True)
        q = np.quantile(z, (0.25, 0.5, 0.75), axis=0)
        k = np.quantile(r.korrelation(x), (0.5, 0.025, 0.975))
        d = {"name": r.ref.name, "groesse": r.ref.groesse, "benutzt": not r.ref.nur_vergleich, "aus_kern": not r.ref.datei,
             "alter": _r(r.alter, 1), "reihe": _r(r.ref.vorzeichen * r.y, 3),
             "rekonstruktion": {n: _r(v, 3) for n, v in zip(("q25", "q50", "q75"), q)},
             "korrelation": {"median": round(float(k[0]), 4), "lo": round(float(k[1]), 4), "hi": round(float(k[2]), 4)}}
        if not r.ref.nur_vergleich:  # setup.reihen steht vorn, gleiche Reihenfolge wie ref_par
            par = post.pooled("ref_par")[:, i]
            d["rho"], d["phi"] = _skalar(par[:, 0], 4), _skalar(par[:, 1], 4)
        out.append(d)
    folge = ["Soreq", "Medstack"]
    return sorted(out, key=lambda d: folge.index(d["name"]) if d["name"] in folge else len(folge))


def kalibrierung(setup, post, s) -> dict[str, Any]:
    """Juengste Altersstufe T0, P0 (Prior nur mit wirksamem Klimaanker) und erklaerter Anteil je benutzter Reihe."""
    from scipy.stats import gamma, norm

    from .app_daten import _kurve, _skalar

    an = anker_aktiv(s)
    t0, p0 = post.pooled("recent_temp"), post.pooled("recent_pann")
    out = {
        "T0": {**_skalar(t0, 3), "prior": {"verteilung": "normal", "mittel": setup.temp_mean, "sd": setup.temp_sd} if an else None,
               "kurve": _kurve(t0, np.linspace(0, 30, 121), (lambda x: norm.pdf(x, setup.temp_mean, setup.temp_sd)) if an else None)},
        "P0": {**_skalar(p0, 1), "prior": {"verteilung": "gamma", "form": setup.pann_shape, "rate": setup.pann_rate,
                                           "mittel": setup.pann_mean, "sd": setup.pann_sd} if an else None,
               "kurve": _kurve(p0, np.linspace(0, 1500, 121),
                               (lambda x: gamma.pdf(x, setup.pann_shape, scale=1 / setup.pann_rate)) if an else None)},
    }
    for i, r in enumerate(setup.reihen):
        rho = post.pooled("ref_par")[:, i, 0]
        out[f"rho[{r.ref.name}]"] = {
            **_skalar(rho, 4), "prior": {"verteilung": "beta", "a": r.ref.rho_a, "b": r.ref.rho_b},
            "kurve": _kurve(rho, np.linspace(0, 1, 101), lambda x, a=r.ref.rho_a, b=r.ref.rho_b: beta.pdf(x, a, b))}
    return out


def tf_prior_dichte(setup, p_grid: np.ndarray, t_grid: np.ndarray) -> list:
    """Transferfunktion je Pollentyp auf dem groben Raster (P, T), Maximum 100."""
    from scipy.interpolate import RegularGridInterpolator

    tf = setup.taxa_tf
    pts = np.stack(np.meshgrid(p_grid, t_grid, indexing="ij"), axis=-1)
    out = []
    for z in np.exp(tf.log_l):
        d = RegularGridInterpolator((tf.pann, tf.temp), z, bounds_error=False, fill_value=0.0)(pts)
        out.append(np.rint(100 * d / d.max()).astype(int).tolist())
    return out


def methodentext(cfg, setup, post, sprache: str) -> str:
    """Methodenbeschreibung eines Laufs mit dem Taxon-Modell (wie report.methods_text beim Biom-Modell)."""
    w = (lambda de, en: de) if sprache == "de" else (lambda de, en: en)
    zahl = lambda x, nd=1: f"{x:.{nd}f}".replace(".", "{,}" if sprache == "de" else ".")
    ganz = lambda n: f"{n:,}".replace(",", "\u202f")
    s, K = cfg.sampler, setup.num_taxa
    T = "$T_\\mathrm{" + setup.temp_name[2:] + "}$"
    P = "$P_\\mathrm{ANN}$"
    lo, hi = (f"{100 * v:g}" for v in s.tf_bound_probs)
    if anker_aktiv(s):
        anker = w(f"Für die jüngste Altersstufe gilt als Prior das heutige Klima am See (Klimaanker): {T} ${zahl(setup.temp_mean, 2)} \\pm "
                  f"{zahl(setup.temp_sd, 2)}$ °C und {P} ${zahl(setup.pann_mean)} \\pm {zahl(setup.pann_sd)}$ mm. Er setzt das Niveau der Kurve. ",
                  f"The present-day climate at the lake is the prior for the youngest age step (climate anchor): {T} ${zahl(setup.temp_mean, 2)} \\pm "
                  f"{zahl(setup.temp_sd, 2)}$ °C and {P} ${zahl(setup.pann_mean)} \\pm {zahl(setup.pann_sd)}$ mm. It sets the level of the curve. ")
    else:
        anker = w("Das heutige Klima geht nicht ein (kein Klimaanker). ", "The present-day climate does not enter (no climate anchor). ")
    liste = lambda rs: ", ".join(f"{r.ref.name if r.ref.datei else w('Baumpollen', 'arboreal pollen')} (${r.ref.groesse}$, {len(r.alter)} " + w("Stützstellen", "nodes") + ")" for r in rs)
    if setup.reihen:
        reihen = w(f"In die Rechnung gehen als Vergleichsreihen mit autokorrelierten Abweichungen ein: {liste(setup.reihen)}. Eine Ähnlichkeit mit "
                   "ihnen ist deshalb keine unabhängige Bestätigung. ",
                   f"The following records enter the calculation with autocorrelated deviations: {liste(setup.reihen)}. Similarity to them is "
                   "therefore no independent confirmation. ")
    else:
        reihen = w("Keine Vergleichsreihe geht in die Rechnung ein. ", "No record enters the calculation. ")
    if setup.nur_vergleich:
        reihen += w(f"Nur daneben gezeigt: {liste(setup.nur_vergleich)}. ", f"Only shown alongside: {liste(setup.nur_vergleich)}. ")
    n = post.pooled("recent_temp").shape[0]
    ab = 100 * setup.abdeckung
    return w(
        f"Methodenentwurf. Die Rekonstruktion von {T} und {P} beruht auf {K} Pollentypen, die im Mittel {ab.mean():.0f} % der Pollensumme abdecken "
        f"(mindestens {ab.min():.0f} %). Jeder Typ hat eigene Klimawerte; ihr Prior ist die Transferfunktion aus seiner heutigen Verbreitung, begrenzt "
        f"auf die {lo}- bis {hi}-%-Quantile. Die Rekonstruktion je Altersstufe ist das mit Pollenanteil und Gewicht gewichtete Mittel dieser Werte. ",
        f"Method draft. The reconstruction of {T} and {P} is based on {K} pollen types covering on average {ab.mean():.0f} % of the pollen sum "
        f"(at least {ab.min():.0f} %). Each type has its own climate values; their prior is the transfer function from its modern distribution, bounded "
        f"by the {lo} to {hi} % quantiles. The reconstruction per age step is the mean of these values weighted with pollen percentage and weight. ",
    ) + anker + reihen + w(
        f"Die Posterior-Verteilung wurde mit {s.n_chains} Markov-Ketten mit je {ganz(s.sample_length)} Iterationen geschätzt (Burn-in "
        f"{ganz(s.burn_in)}, jede {s.thin}. Iteration, {ganz(n)} Stichproben insgesamt). Konvergenz wurde mit dem rangnormierten Split-$\\hat{{R}}$ "
        "und der effektiven Stichprobengröße nach Vehtari et al. (2021) geprüft.",
        f"The posterior distribution was estimated with {s.n_chains} Markov chains of {ganz(s.sample_length)} iterations each (burn-in "
        f"{ganz(s.burn_in)}, every {s.thin}th iteration, {ganz(n)} samples in total). Convergence was assessed with the rank-normalised "
        "split-$\\hat{R}$ and the effective sample size following Vehtari et al. (2021).")


# ---------------------------------------------------------------------------------------------------------------------
# Privater Ordner

def _einstellungen(cfg) -> dict[str, Any]:
    """Einstellungen ohne Ausgabeort und ohne die Pruefsummen, die erst der Lauf eintraegt."""
    from .katalog import flache_einstellungen

    d = flache_einstellungen(cfg)
    d.pop("sampler.taxa_tf_sha256", None)
    d["sampler.referenzen"] = [{k: v for k, v in r.items() if k != "sha256"} for r in d.get("sampler.referenzen", [])]
    return d


def standort_daten(st, daten, root: Path) -> dict[str, Any]:
    """Wie app_daten.standort_daten fuer einen Standort ohne Biome (nur Taxon-Modell); daten: LaufDaten eines Laufs."""
    from .app_daten import _r
    from .katalog import daten_hash
    from .data import ARBOREAL_TAXA, CULTIVATED_TAXA

    inp, setup = daten.inputs, daten.setup
    names = [str(n) for n in inp.taxa_names]
    # Spektren aller Taxa des Kerns, nicht nur der Typen des Modells; Uebertragung auf das Alter wie in build_setup
    tiefe = inp.taxa_counts_depth / inp.taxa_counts_depth.sum(axis=1, keepdims=True)
    dat = inp.depth_given_age[:, (inp.depth - inp.depth.min()).astype(int)]
    alter = (dat / dat.sum(axis=1, keepdims=True)) @ tiefe
    modell = [names.index(n) for n in setup.taxa_tf.namen]
    if not np.allclose(alter[:, modell], setup.taxa_spectrum_age):
        raise ValueError(f"{st.key}: Spektren je Alter weichen vom Modell ab")
    return {
        "format": FORMAT, "key": st.key, "name": st.name, "lat": st.lat, "lon": st.lon, "hoehe_m": st.elevation_m,
        "daten_hash": daten_hash(root / daten.config.data_dir), "biome": {"labels": [], "namen": [], "farben": []},
        "taxa": {"namen": names, "gehoelz": [n in ARBOREAL_TAXA for n in names], "kultur": [n in CULTIVATED_TAXA for n in names]},
        "alter": _r(inp.age, 1), "tiefe": _r(inp.depth, 1), "alter_mittel_tiefe": _r(inp.age_mean, 1),
        "spektrum_alter": _r(alter, 5), "spektrum_tiefe": _r(tiefe, 5),
        "ap": {"tiefe": _r(inp.ap_depth, 3), "alter": _r(setup.ap_age, 3)},
    }


def schreibe_privat(standort: str, results: Path, root: Path, ziel: Path, configs: Path, haupt_config: str | None = None, log=print) -> None:
    """Zusammenfassungen der sechs Laeufe results/beitraege_<standort>_<lauf> und index.json nach ziel."""
    from .app_daten import APP_DIR, LaufDaten, schreibe_json, zusammenfassung
    from .config import Config

    index: dict[str, Any] = {"format": FORMAT, "laeufe": [], "herkunft": {}}
    alt = ziel / "index.json"
    if alt.is_file():  # andere Standorte behalten
        index = json.loads(alt.read_text(encoding="utf-8"))
        index["laeufe"] = [l for l in index["laeufe"] if l["standort"] != standort]
    index["standorte"] = [s for s in index.get("standorte", []) if s["key"] != standort]
    oeffentlich = {s["key"] for s in json.loads((root / APP_DIR / "katalog.json").read_text(encoding="utf-8"))["standorte"]}
    zusatz = HINWEIS_ORT.get(standort)
    hinweis = {k: HINWEIS[k] + (f" {zusatz[k]}" if zusatz else "") for k in HINWEIS}
    haupt_config = haupt_config or f"configs/taxa_multiproxy_{standort}.toml"
    werte = {}
    for name, (schalter, titel, text) in LAEUFE.items():
        quelle = haupt_config if name == HAUPT else (configs / f"{standort}_{name}.toml").as_posix()
        ordner = results / f"beitraege_{standort}_{name}"
        daten = LaufDaten.load(ordner, root)
        if _einstellungen(daten.config) != _einstellungen(Config.from_toml(root / quelle)):
            raise ValueError(f"{ordner}: Ergebnisse passen nicht zu {quelle}")
        benutzt = {r.ref.name.lower() for r in daten.setup.reihen}
        ist = (anker_aktiv(daten.config.sampler), "soreq" in benutzt, "medstack" in benutzt)
        if ist != schalter:
            raise ValueError(f"{ordner}: Anker und Reihen {ist} statt {schalter}")
        lid, n_typen = lauf_id(standort, name), daten.setup.num_taxa
        text = {k: v.replace("{n}", ZAHLWORT.get(n_typen, {}).get(k, str(n_typen))) for k, v in text.items()}
        lauf = Lauf(id=lid, ordner=ziel, titel=titel, beschreibung=text, config=quelle, standort=standort,
                    rolle="taxa_haupt" if name == HAUPT else "taxa_beitrag", basis=None if name == HAUPT else lauf_id(standort, HAUPT),
                    hinweis=hinweis)
        d = zusammenfassung(lauf, daten, root)
        n = schreibe_json(d, ziel / f"laeufe/{lid}.json")
        log(f"{lid}: {n / 1024:.0f} KB")
        werte[name] = {"id": lid, "schalter": dict(zip(SCHALTER, schalter)), "aenderung": d["aenderung"]}
        index["laeufe"].append({**lauf.as_dict(), "modell": "taxa", "temperatur": d["temperatur"], "stufen": {},
                                "fingerabdruck": d["fingerabdruck"], "fingerabdruck_ketten": d["fingerabdruck_ketten"],
                                "app_json": f"laeufe/{lid}.json", "kennzahlen": d["kennzahlen"], "git": d["meta"].get("git")})
        if name == HAUPT and standort not in oeffentlich:
            st = finde_standort(standort, root)
            datei = f"standort_{standort}.json"
            schreibe_json(standort_daten(st, daten, root), ziel / datei)
            index["standorte"].append({"key": standort, "name": st.name, "daten": datei, "standard_lauf": lid})
    index["herkunft"][standort] = {
        **({"hinweis": zusatz} if zusatz else {}),
        "haupt": lauf_id(standort, HAUPT), "jung": list(JUNG), "fenster": {k: list(v) for k, v in FENSTER.items()}, "laeufe": list(werte.values()),
        "kennzeichen": {g: {f: kennzeichen({n: w["aenderung"][g][f]["gesichert"] for n, w in werte.items()}) for f in FENSTER} for g in "TP"}}
    n = schreibe_json(index, alt)
    log(f"{alt}: {n / 1024:.0f} KB")


def lade_privat(ordner: Path) -> tuple[dict[str, Any], dict[str, dict], dict[str, dict]]:
    """index.json, Laeufe und Daten der Standorte, die nur hier beschrieben sind."""
    pfad = ordner / "index.json"
    if not pfad.is_file():
        raise SystemExit(f"keine privaten App-Daten in {ordner} (kinneret-recon app-taxa oder einrichten.sh des Daten-Repos)")
    index = json.loads(pfad.read_text(encoding="utf-8"))
    lies = lambda name: json.loads((ordner / name).read_text(encoding="utf-8"))
    if (ordner / "pruefungen.json").is_file():
        index["pruefungen"] = lies("pruefungen.json")
    return index, {l["id"]: lies(l["app_json"]) for l in index["laeufe"]}, {s["key"]: lies(s["daten"]) for s in index.get("standorte", [])}


def ergaenze_katalog(katalog: dict[str, Any], index: dict[str, Any]) -> dict[str, Any]:
    """Katalog-Index der App mit den privaten Laeufen: Sie stehen vorn, ihr Hauptlauf ist der Einstieg; das Biom-Modell
    bleibt unveraendert als zweite Gruppe."""
    k = copy.deepcopy(katalog)
    k["standorte"] += [dict(s) for s in index.get("standorte", []) if s["key"] not in {x["key"] for x in k["standorte"]}]
    bekannt = {s["key"] for s in k["standorte"]}
    fremd = sorted({l["standort"] for l in index["laeufe"]} - bekannt)
    if fremd:
        raise ValueError(f"private Laeufe an unbekannten Standorten: {', '.join(fremd)}")
    doppelt = {l["id"] for l in k["laeufe"]} & {l["id"] for l in index["laeufe"]}
    if doppelt:
        raise ValueError(f"Lauf-IDs doppelt: {', '.join(sorted(doppelt))}")
    k["laeufe"] = index["laeufe"] + k["laeufe"]
    k["rollen"] = {**ROLLEN, **k["rollen"]}
    k["herkunft"] = index["herkunft"]
    if "pruefungen" in index:
        k["pruefungen"] = index["pruefungen"]
    k["privat"] = True
    for s in k["standorte"]:
        if s["key"] in index["herkunft"]:
            haupt, bisher = index["herkunft"][s["key"]]["haupt"], s.get("standard_lauf")
            s["standard_lauf"], s["standard_lauf_biom"] = haupt, None if bisher == haupt else bisher
    k["standard_lauf"] = next(s["standard_lauf"] for s in k["standorte"] if s["key"] in index["herkunft"])
    return k
