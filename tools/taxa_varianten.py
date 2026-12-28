"""Varianten des Taxon-Modells rechnen und mit dem Standard v3 (Biom-Modell) vergleichen.

  python tools/taxa_varianten.py configs/taxa_kinneret.toml [Iterationen] [CSV]"""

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

HAUPT = ("Phillyrea", "Pinus", "Pistacia", "Quercus calliprinos type", "Amaranthaceae", "Artemisia", "Plantago",
         "Sarcopoterium spinosum type")
VARIANTEN = {
    "haupt": {},
    "ohne_kalibrierung": dict(use_calibration=False),
    "ohne_ap": dict(use_ap=False),
    "ap_alle_alter": dict(calibration_age_range=None),
    "mit_q_ithaburensis": dict(taxa=HAUPT + ("Quercus ithaburensis type",)),
    "mit_olea": dict(taxa_ohne=()),
    "mit_beiden": dict(taxa=HAUPT + ("Quercus ithaburensis type", "Olea europaea")),
    "ohne_trockenzeiger": dict(taxa_ohne=("Amaranthaceae", "Artemisia", "Olea europaea")),
    "grenzen_1_99": dict(tf_bound_probs=(0.01, 0.99)),
    "gewichte_dir1": dict(taxa_prior="fixed", taxa_prior_alpha=1.0),
}
FENSTER = 6500


def v3():
    with open("reference/laeufe/standard_v3/rekonstruktion_alter.csv", encoding="utf-8") as f:
        z = list(csv.DictReader(f))
    return tuple(np.array([float(r[k]) for r in z]) for k in ("age_cal_BP", "T_DJF_q50", "P_ANN_q50"))


def eine(a):
    pfad, n_iter, name = a
    cfg = dataclasses.replace(Config.from_toml(pfad).sampler, sample_length=n_iter, burn_in=n_iter // 4, thin=60,
                              **VARIANTEN[name])
    setup = build_setup(load_inputs("data/in"), cfg)
    post = sampler.run(setup, cfg, 4)
    t, p = reconstruct(biome_ratios(setup.taxa_spectrum_age, post.pooled("taxa_weights"), setup.inputs.biomes_assign),
                       post.pooled("tf_sample"), setup.num_taxa)
    age, vt, vp = v3()
    alt = age > FENSTER
    tm, pm = np.median(t, 0), np.median(p, 0)
    r = lambda x, y, m=slice(None): round(float(np.corrcoef(x[m], y[m])[0, 1]), 2)
    d = p - p.mean(1, keepdims=True)
    rs = (d @ (vp - vp.mean())) / np.sqrt((d ** 2).sum(1) * ((vp - vp.mean()) ** 2).sum())
    s = summarize(post, setup.taxa_tf.namen, setup.taxa_tf.namen)
    zeile = dict(variante=name, taxa=setup.num_taxa, abdeckung=round(float(setup.abdeckung.mean()), 2),
                 abdeckung_min=round(float(setup.abdeckung.min()), 2),
                 rhat_max=round(max(x["rhat"] for x in s), 3), ess_min=round(min(x["ess_bulk"] for x in s)),
                 R2=round(float(np.median(post.pooled("expl_variance"))), 2),
                 P_mittel=round(float(pm.mean())), P_min=round(float(pm.min())), P_max=round(float(pm.max())),
                 P_iqr=round(float(np.subtract(*np.quantile(p, [.75, .25], axis=0)).mean())),
                 T_mittel=round(float(tm.mean()), 1), T_min=round(float(tm.min()), 1), T_max=round(float(tm.max()), 1),
                 T_iqr=round(float(np.subtract(*np.quantile(t, [.75, .25], axis=0)).mean()), 1),
                 r_P_v3=r(pm, vp), r_P_v3_alt=r(pm, vp, alt), r_P_v3_jung=r(pm, vp, ~alt),
                 r_P_v3_q05=round(float(np.quantile(rs, .05)), 2), r_P_v3_q95=round(float(np.quantile(rs, .95)), 2),
                 r_P_AP=r(pm, setup.ap_age), r_T_v3=r(tm, vt))
    return zeile, pm, tm


if __name__ == "__main__":
    pfad, n_iter = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 400_000
    with ProcessPoolExecutor(2) as ex:
        erg = list(ex.map(eine, [(pfad, n_iter, n) for n in VARIANTEN]))
    zeilen = [e[0] for e in erg]
    for k in zeilen[0]:
        print(f"{k:14s}" + "".join(f"{str(z[k])[:19]:>20s}" for z in zeilen))
    h = erg[0]
    print("r mit haupt: P", {z["variante"]: round(float(np.corrcoef(e[1], h[1])[0, 1]), 2) for z, e in zip(zeilen, erg)})
    print("r mit haupt: T", {z["variante"]: round(float(np.corrcoef(e[2], h[2])[0, 1]), 2) for z, e in zip(zeilen, erg)})
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(zeilen[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(zeilen)
