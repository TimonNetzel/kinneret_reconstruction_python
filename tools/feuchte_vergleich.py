"""Sagt pflanzenverfuegbares Wasser das Vorkommen der Pollentypen besser voraus als der Jahresniederschlag?

  python tools/feuchte_vergleich.py [CSV]

Je Pollentyp und Temperaturgroesse (T_ANN, T_DJF) drei Feuchtegroessen: P, P/PET und AET/PET nach Fu/Budyko. Gleiche
Zellen, gleiche raeumliche Teile (10-Grad-Bloecke, 100 km Abstand), gleiches Verfahren (glm). Guetemass: log-loss-Gewinn
gegenueber der blossen Haeufigkeit, fuer das ganze Fenster und suedlich 42 Grad N. Unsicherheit der Unterschiede: die
10-Grad-Bloecke werden 2000-mal mit Zuruecklegen gezogen."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace

import numpy as np
from scipy.special import expit

from kinneret_recon import taxa_karten, taxa_tf as tf
from kinneret_recon.config import Config
from kinneret_recon.verdunstung import pet_je_zelle, verdunstungsanteil

D = tf.Dateien("_local_data/taxa_karten.npz", "_local_data/gbif_karten.npz", "_local_data/empd2/empd2.sqlite3")
FEUCHTE = {  # als "Niederschlag" eingesetzt; das Training rechnet mit der Wurzel dieser Groesse
    "P": lambda p, pet: p,
    "P/PET": lambda p, pet: 1000 * p / pet,
    "AET/PET": lambda p, pet: 1000 * verdunstungsanteil(p / pet) ** 2,
}
ZEILEN = ("lat", "lon", "temp", "pann", "vorkommen")


def karten(temperatur, feuchte):
    k = taxa_karten.lade(D.karten, temperatur)
    pet = pet_je_zelle(k)
    ok = np.isfinite(pet)  # Kuestenzellen ohne PET fehlen in allen Varianten
    k = replace(k, **{f.name: getattr(k, f.name)[ok] for f in fields(k) if f.name in ZEILEN})
    return replace(k, pann=FEUCHTE[feuchte](k.pann, pet[ok]))


def eine(a):
    """Verlust je Zelle (log-loss, gewichtet) des Modells und der Haeufigkeit, je Pollentyp."""
    temperatur, feuchte, quelle, typen = a
    td = tf.lade_quelle(D, quelle, karten(temperatur, feuchte))
    k, aus = td.karten, {}
    block = np.floor(k.lat / tf.BLOCK_GRAD) * 1000 + np.floor(k.lon / tf.BLOCK_GRAD)
    for t in typen:
        y = td.maske(t.auswahl)
        eta, basis = np.empty(len(y)), np.empty(len(y))
        for f, tr in enumerate(td.training):
            te = td.fold == f
            eta[te] = tf.logit("glm", td.anpassen("glm", y, tr), td.z[te])
            basis[te] = np.clip(np.average(y[tr], weights=td.flaeche[tr]), 1e-6, 1 - 1e-6)
        verlust = lambda q: -td.flaeche * np.log(np.clip(np.where(y, q, 1 - q), 1e-12, 1))
        aus[t.name] = dict(lat=k.lat, block=block, y=y, eta=eta, modell=verlust(expit(eta)), basis=verlust(basis))
    return aus


def ziehungen(d, sued, n=2000):
    """Summen der Verluste je Block und Gewichte der Bloecke fuer n Ziehungen (erste: alle Bloecke einmal)."""
    m = d["lat"] < 42 if sued else np.ones(len(d["lat"]), bool)
    b, i = np.unique(d["block"][m], return_inverse=True)
    g = np.random.default_rng(1).multinomial(len(b), np.full(len(b), 1 / len(b)), n)
    return m, i, np.vstack([np.ones(len(b)), g])


if __name__ == "__main__":
    alle = tf.lade_zuordnung("data/taxa/zuordnung_kinneret.toml")
    haupt = Config.from_toml("configs/taxa_kinneret.toml").sampler.taxa
    tf._start(D)
    typen = [t for t in alle if t.auswahl.namen and tf.status(tf._td(t.auswahl.quelle), t.auswahl) == "ok"]
    auf = [(t, f, q, [x for x in typen if x.auswahl.quelle == q]) for t in ("ann", "djf") for f in FEUCHTE for q in tf.QUELLEN]
    with ProcessPoolExecutor(6) as ex:
        erg = {}
        for a, e in zip(auf, ex.map(eine, auf)):
            erg.setdefault(a[:2], {}).update(e)
    zeilen, ref = [], ("ann", "P")
    for sued in (False, True):
        gewinn = {}  # (Variante, Pollentyp) -> (1 + n,) log-loss-Gewinn
        for v, je in erg.items():
            for n, d in je.items():
                m, i, g = ziehungen(d, sued)
                s = [g @ np.bincount(i, d[x][m]) for x in ("modell", "basis")]
                gewinn[v, n] = 1 - s[0] / s[1]
                zeilen.append(dict(gebiet="suedlich 42 N" if sued else "ganz", temperatur=v[0], feuchte=v[1], pollentyp=n,
                                   hauptlauf="ja" if n in haupt else "nein", vorkommen=int(d["y"][m].sum()),
                                   auc=round(tf.auc(d["y"][m], d["eta"][m]), 4), lss=round(gewinn[v, n][0], 4)))
        for name, wahl in (("9 des Hauptlaufs", haupt), (f"alle {len(typen)}", [t.name for t in typen])):
            print(f"\n{'suedlich 42 N' if sued else 'ganzes Fenster'}, {name}: AUC, log-loss-Gewinn, Unterschied zu {ref}")
            for v in erg:
                auc = np.mean([z["auc"] for z in zeilen if z["pollentyp"] in wahl and (z["temperatur"], z["feuchte"]) == v
                               and (z["gebiet"] != "ganz") == sued])
                x = np.mean([gewinn[v, n] for n in wahl], axis=0)
                for r in (ref, (v[0], "P")):
                    d = x - np.mean([gewinn[r, n] for n in wahl], axis=0)
                    lo, hi = np.quantile(d[1:], (0.025, 0.975))
                    if r == ref:
                        text = f"  {v[0]} {v[1]:8s} {auc:.3f} {x[0]:.3f}  {d[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                    else:
                        text += f"  gegen P bei {v[0]}: {d[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                besser = sum(gewinn[v, n][0] > gewinn[ref, n][0] for n in wahl)
                print(text + f"  besser bei {besser}/{len(wahl)}")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(zeilen[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(zeilen)
