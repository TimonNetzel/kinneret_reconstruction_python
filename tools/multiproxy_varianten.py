"""Weglass- und Empfindlichkeitspruefung des Modells mit mehreren Klima-Referenzen.

  python tools/multiproxy_varianten.py configs/taxa_multiproxy_kinneret.toml [Iterationen] [CSV]

Je Variante: Aenderungen von T und P gegen 0-2 ka, Aehnlichkeit mit dem Hauptlauf sowie die Korrelation jeder Reihe mit
der Rekonstruktion - auch der Reihen, die in dieser Variante NICHT benutzt wurden (unabhaengige Pruefung). `zufall_p`
ist der Anteil gleich autokorrelierter Zufallsreihen, die mit dem Median mindestens so hoch korrelieren."""

import csv
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from kinneret_recon import sampler
from kinneret_recon.config import Config
from kinneret_recon.data import load_inputs
from kinneret_recon.diagnostics import summarize
from kinneret_recon.model import build_setup
from kinneret_recon.postprocess import biome_ratios, reconstruct
from kinneret_recon.referenzen import baue_reihen, zufallsreihe

FENSTER = {"2-4": (2000, 4000), "4-6.5": (4000, 6500), "6.5-9": (6500, 9001)}


def varianten(refs):
    ohne = lambda *n: dict(referenzen=tuple(r for r in refs if r.name not in n))
    aendere = lambda name, **kw: dict(referenzen=tuple(dataclasses.replace(r, **kw) if name in (r.name, None) else r for r in refs))
    return {
        "haupt": {},
        "mit_baumpollen": aendere("Baumpollen", nur_vergleich=False),
        "ohne_soreq": ohne("Soreq"),
        "ohne_medstack": ohne("Medstack"),
        "nur_baumpollen": dict(referenzen=tuple(dataclasses.replace(r, nur_vergleich=r.name != "Baumpollen") for r in refs)),
        "nur_baumpollen_R1": {**ohne("Baumpollen", "Soreq", "Medstack"), "use_ap": True},
        "ohne_reihen": ohne("Baumpollen", "Soreq", "Medstack"),
        "soreq_2003": aendere("Soreq", datei="data/proxy/soreq_barmatthews2003.csv", sha256=""),
        "soreq_schritt_500": aendere("Soreq", schritt=500),
        "soreq_200_aelter": aendere("Soreq", versatz=200),
        "soreq_200_juenger": aendere("Soreq", versatz=-200),
        "rho_gleichverteilt": dict(referenzen=tuple(dataclasses.replace(r, rho_a=1, rho_b=1) for r in refs)),
    }


def eine(a):
    pfad, n_iter, name = a
    basis = Config.from_toml(pfad).sampler
    cfg = dataclasses.replace(basis, sample_length=n_iter, burn_in=n_iter // 4, thin=n_iter // 4000, **varianten(basis.referenzen)[name])
    setup = build_setup(load_inputs("data/in"), cfg)
    post = sampler.run(setup, cfg, 4)
    t, p = reconstruct(biome_ratios(setup.taxa_spectrum_age, post.pooled("taxa_weights"), setup.inputs.biomes_assign),
                       post.pooled("tf_sample"), setup.num_taxa)
    age = setup.inputs.age
    s = summarize(post, setup.taxa_tf.namen, setup.taxa_tf.namen, [r.ref.name for r in setup.reihen])
    zeile = dict(variante=name, rhat_max=round(max(x["rhat"] for x in s), 3), ess_min=round(min(x["ess_bulk"] for x in s)),
                 P_iqr=round(float(np.subtract(*np.quantile(p, [.75, .25], axis=0)).mean())),
                 T_iqr=round(float(np.subtract(*np.quantile(t, [.75, .25], axis=0)).mean()), 1))
    for n, x, d in (("P", p, 0), ("T", t, 1)):
        jung = x[:, (age >= 0) & (age < 2000)].mean(1)
        for f, (lo, hi) in FENSTER.items():
            q = np.quantile(x[:, (age >= lo) & (age < hi)].mean(1) - jung, (0.5, 0.025, 0.975))
            zeile[f"d{n}_{f}"] = f"{q[0]:.{d}f} [{q[1]:.{d}f}, {q[2]:.{d}f}]"
    rng, benutzt = np.random.default_rng(1), {r.ref.name: i for i, r in enumerate(setup.reihen)}
    for r in baue_reihen(basis.referenzen, age, setup.ap_age):  # Reihen in der Fassung des Hauptlaufs
        x = p if r.ref.groesse == "P" else t
        mx = np.median(x, 0)
        k, med = r.korrelation(x), float(r.korrelation(mx))
        y = r.y - r.y.mean()
        phi = float(np.clip((y[1:] @ y[:-1]) / (y @ y) + 1 / len(y), 0, 0.99))  # grob entzerrte Autokorrelation der Reihe
        zz = [float(dataclasses.replace(r, wert=zufallsreihe(r.y, r.core()["gap"], 1, 0.0, phi, rng)).korrelation(mx))
              for _ in range(2000)]
        n = r.ref.name
        zeile[f"r_{n}"] = f"{np.median(k):.2f} [{np.quantile(k, .025):.2f}, {np.quantile(k, .975):.2f}]" + ("" if n in benutzt else " *")
        zeile[f"zufall_p_{n}"] = round(float(np.mean(np.array(zz) >= med)), 3)
        if n in benutzt:
            q = np.quantile(post.pooled("ref_par")[:, benutzt[n]], (0.5, 0.025, 0.975), axis=0)
            zeile[f"rho_{n}"], zeile[f"phi_{n}"] = (f"{q[0, j]:.2f} [{q[1, j]:.2f}, {q[2, j]:.2f}]" for j in (0, 1))
        else:
            zeile[f"rho_{n}"] = zeile[f"phi_{n}"] = ""
    return zeile, np.median(p, 0), np.median(t, 0)


if __name__ == "__main__":
    pfad, n_iter = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 600_000
    namen = list(varianten(Config.from_toml(pfad).sampler.referenzen))
    with ProcessPoolExecutor(2) as ex:
        erg = list(ex.map(eine, [(pfad, n_iter, n) for n in namen]))
    with open("reference/laeufe/standard_v3/rekonstruktion_alter.csv", encoding="utf-8") as f:
        v3 = np.array([float(z["P_ANN_q50"]) for z in csv.DictReader(f)])
    zeilen, r = [], lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 2)
    for z, p, t in erg:
        zeilen.append({**z, "r_P_haupt": r(p, erg[0][1]), "r_T_haupt": r(t, erg[0][2]), "r_P_v3": r(p, v3)})
    for k in zeilen[0]:
        print(f"\n{k}: " + " | ".join(f"{z['variante']}: {z[k]}" for z in zeilen) if k != "variante" else "")
    print("\n* Reihe in dieser Variante nicht benutzt")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(zeilen[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(zeilen)
