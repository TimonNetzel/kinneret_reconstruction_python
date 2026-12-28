"""Jahres- oder Wintertemperatur, Taxon- oder Biom-Modell: was bestimmt den Verlauf des Niederschlags?

  python tools/temperatur_vergleich.py [Iterationen] [CSV]

Rechnet jedes Modell (Taxa mit T_ANN, Taxa mit T_DJF, Biome mit T_DJF) mit denselben Kalibrierungen und vergleicht die
Mediane des Niederschlags. Alles andere bleibt gleich (configs/taxa_multiproxy_kinneret.toml)."""

import csv
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from kinneret_recon import sampler
from kinneret_recon.config import CRU_PRIOR_50KM, Config
from kinneret_recon.data import load_inputs
from kinneret_recon.diagnostics import summarize
from kinneret_recon.model import build_setup
from kinneret_recon.postprocess import biome_ratios, reconstruct

BASIS = "configs/taxa_multiproxy_kinneret.toml"
FENSTER = {"2-4": (2000, 4000), "4-6.5": (4000, 6500), "6.5-9": (6500, 9001)}
MODELLE = {
    "taxa_ann": {},
    "taxa_djf": dict(taxa_temperatur="djf", taxa_tf="data/taxa/transferfunktionen_djf.npz", **CRU_PRIOR_50KM),
    "biom_djf": dict(modell="biom", taxa=(), **CRU_PRIOR_50KM),
}
KALIBRIERUNG = {  # Reihen, die in die Rekonstruktion eingehen
    "soreq_medstack": ("Soreq", "Medstack"),
    "soreq": ("Soreq",),
    "baumpollen": ("Baumpollen",),
    "ohne": (),
}


def eine(a):
    modell, kal, n_iter = a
    b = Config.from_toml(BASIS).sampler
    refs = tuple(dataclasses.replace(r, nur_vergleich=False) for r in b.referenzen if r.name in KALIBRIERUNG[kal])
    cfg = dataclasses.replace(b, sample_length=n_iter, burn_in=n_iter // 4, thin=n_iter // 4000, referenzen=refs, **MODELLE[modell])
    setup = build_setup(load_inputs("data/in"), cfg)
    post = sampler.run(setup, cfg, 4)
    t, p = reconstruct(biome_ratios(setup.taxa_spectrum_age, post.pooled("taxa_weights"), setup.inputs.biomes_assign),
                       post.pooled("tf_sample"), setup.num_biomes)
    age = setup.inputs.age
    gruppen = setup.taxa_tf.namen if setup.taxa_tf else [str(i) for i in range(setup.num_biomes)]
    s = summarize(post, [str(x) for x in setup.inputs.taxa_names], gruppen, [r.ref.name for r in setup.reihen])
    z = dict(modell=modell, kalibrierung=kal, rhat_max=round(max(x["rhat"] for x in s), 3),
             ess_min=round(min(x["ess_bulk"] for x in s)))
    for n, x, d in (("P", p, 0), ("T", t, 1)):
        jung = x[:, (age >= 0) & (age < 2000)].mean(1)
        for f, (lo, hi) in FENSTER.items():
            q = np.quantile(x[:, (age >= lo) & (age < hi)].mean(1) - jung, (0.5, 0.025, 0.975))
            z[f"d{n}_{f}"] = f"{q[0]:.{d}f} [{q[1]:.{d}f}, {q[2]:.{d}f}]"
    i = np.random.default_rng(1).choice(len(p), 1000, replace=False)
    z["r_T_P"] = round(float(np.median([np.corrcoef(t[j], p[j])[0, 1] for j in i])), 2)  # T gegen P im Verlauf
    return z, np.median(p, 0), np.median(t, 0)


if __name__ == "__main__":
    n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 600_000
    laeufe = [(m, k, n_iter) for k in KALIBRIERUNG for m in MODELLE]
    with ProcessPoolExecutor(2) as ex:
        erg = {a[:2]: e for a, e in zip(laeufe, ex.map(eine, laeufe))}
    with open("reference/laeufe/standard_v3/rekonstruktion_alter.csv", encoding="utf-8") as f:
        v3 = np.array([float(z["P_ANN_q50"]) for z in csv.DictReader(f)])
    r, zeilen = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 2), []
    for (m, k), (z, p, _) in erg.items():
        zeilen.append({**z, "r_P_taxa_ann": r(p, erg["taxa_ann", k][1]), "r_P_taxa_djf": r(p, erg["taxa_djf", k][1]),
                       "r_P_v3": r(p, v3)})
        print(" | ".join(f"{a}: {b}" for a, b in zeilen[-1].items()), flush=True)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(zeilen[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(zeilen)
