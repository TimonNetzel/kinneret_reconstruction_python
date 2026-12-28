"""Wiederfinden bekannter Kurven im Taxon-Modell: Wahrheit aus dem Prior ziehen, daraus eine kuenstliche Baumpollenkurve
und rezente Klimawerte erzeugen, rekonstruieren und mit der Wahrheit vergleichen.

  python tools/taxa_simulation.py configs/taxa_kinneret.toml [Anzahl] [Iterationen]

Ausgabe: Abdeckung der 50-/95-%-Intervalle von T und P ueber alle Alter sowie die Korrelation Median - Wahrheit."""

import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from kinneret_recon import sampler
from kinneret_recon.config import Config
from kinneret_recon.data import load_inputs
from kinneret_recon.model import build_setup
from kinneret_recon.postprocess import biome_ratios, reconstruct


def kurven(setup, w, c):
    return reconstruct(biome_ratios(setup.taxa_spectrum_age, w, setup.inputs.biomes_assign), c, setup.num_taxa)


def eine(a):
    pfad, n_iter, seed = a
    cfg = dataclasses.replace(Config.from_toml(pfad).sampler, sample_length=n_iter, burn_in=n_iter // 4, thin=50, n_chains=1,
                              seed=seed)
    setup = build_setup(load_inputs("data/in"), cfg)
    rng = np.random.default_rng(seed)
    # Wahrheit: ein Zug aus dem Prior mit rezentem Klima (ohne Baumpollen), damit sie zum Anker am See passt
    vor = sampler.run(setup, dataclasses.replace(cfg, use_ap=False), 1)
    i = [rng.integers(len(vor.pooled("alpha")))]
    t, p = kurven(setup, vor.pooled("taxa_weights")[i], vor.pooled("tf_sample")[i])
    m = np.ones(len(p[0]), bool) if setup.ap_mask is None else setup.ap_mask > 0
    # Baumpollenkurve mit R2 ~ Beta(3, 3) zur wahren P-Kurve im Kalibrierungsfenster; geglaettetes Rauschen
    z = (p[0] - p[0][m].mean()) / p[0][m].std()
    e = np.convolve(rng.normal(size=len(z) + 20), np.hanning(21), "same")[10:-10]
    b = np.polyfit(z[m], e[m], 1)
    e = (e - np.polyval(b, z)) / (e - np.polyval(b, z))[m].std()
    r2 = rng.beta(cfg.beta_shape1, cfg.beta_shape2)
    neu = dataclasses.replace(setup, ap_age=50 + 10 * (np.sqrt(r2) * z + np.sqrt(1 - r2) * e))
    post = sampler.run(neu, cfg, 1)
    aus = [r2]
    for wahr, x, x0 in zip((t[0], p[0]), kurven(setup, post.pooled("taxa_weights"), post.pooled("tf_sample")),
                           kurven(setup, vor.pooled("taxa_weights"), vor.pooled("tf_sample"))):
        q = np.quantile(x, [0.025, 0.25, 0.5, 0.75, 0.975], axis=0)
        aus += [np.mean((wahr >= q[1]) & (wahr <= q[3])), np.mean((wahr >= q[0]) & (wahr <= q[4])),
                np.corrcoef(q[2], wahr)[0, 1], np.corrcoef(np.median(x0, 0), wahr)[0, 1],
                np.sqrt(np.mean((q[2] - wahr) ** 2)), np.sqrt(np.mean((np.median(x0, 0) - wahr) ** 2)),
                np.mean(x < wahr, axis=0).mean()]
    return aus


if __name__ == "__main__":
    pfad = sys.argv[1]
    n, it = (int(x) for x in (sys.argv[2:] + ["30", "150000"][len(sys.argv) - 2:])[:2])
    with ProcessPoolExecutor(6) as ex:
        x = np.array(list(ex.map(eine, [(pfad, it, 100 + i) for i in range(n)])))
    for name, j in (("T", 1), ("P", 8)):
        y = x[:, j:j + 7]
        print(f"{name}: {n} Laeufe | Abdeckung 50 %: {y[:, 0].mean():.2f}, 95 %: {y[:, 1].mean():.2f} | "
              f"r(Median, Wahrheit) Median {np.median(y[:, 2]):.2f} (ohne Baumpollen {np.median(y[:, 3]):.2f}), "
              f"r < 0 in {np.mean(y[:, 2] < 0):.0%} | RMSE {np.median(y[:, 4]):.2f} (ohne {np.median(y[:, 5]):.2f}) | "
              f"mittlerer Rang {y[:, 6].mean():.2f}")
