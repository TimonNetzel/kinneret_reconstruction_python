"""Simulationspruefung (simulation-based calibration) des Modells mit mehreren Klima-Referenzen.

  python tools/multiproxy_sbc.py configs/taxa_multiproxy_kinneret.toml [Anzahl] [Iterationen] [CSV]

Je Fall: Gewichte und Klimawerte aus dem Prior mit rezentem Klima ziehen, rho und phi aus ihren Priors, daraus
kuenstliche Vergleichsreihen erzeugen und mit dem Modell auswerten. Stimmt der Sampler, sind die Raenge der wahren Werte
unter den Stichproben gleichverteilt (p-Werte des Kolmogorow-Smirnow-Tests nicht auffaellig klein)."""

import csv
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import kstest

from kinneret_recon import sampler
from kinneret_recon.config import Config
from kinneret_recon.data import load_inputs
from kinneret_recon.model import build_setup
from kinneret_recon.postprocess import biome_ratios, reconstruct
from kinneret_recon.referenzen import zufallsreihe

FENSTER = {"0-2": (0, 2000), "2-4": (2000, 4000), "4-6,5": (4000, 6500), "6,5-9": (6500, 9001)}


def aufbau(pfad, **kw):
    cfg = dataclasses.replace(Config.from_toml(pfad).sampler, **kw)
    return cfg, build_setup(load_inputs("data/in"), cfg)


def kurven(setup, w, c):
    return reconstruct(biome_ratios(setup.taxa_spectrum_age, w, setup.inputs.biomes_assign), c, setup.num_taxa)


def groessen(setup, t, p):
    """Geprueft werden das juengste Klima und die Unterschiede der Zeitfenster zu 0-2 ka."""
    age, out = setup.inputs.age, {"T0": t[:, 0], "P0": p[:, 0]}
    for n, x in (("T", t), ("P", p)):
        m = {k: x[:, (age >= a) & (age < b)].mean(1) for k, (a, b) in FENSTER.items()}
        out.update({f"{n} {k} minus 0-2": m[k] - m["0-2"] for k in list(FENSTER)[1:]})
    return out


def eine(a):
    pfad, n_iter, seed, w, c = a
    cfg, setup = aufbau(pfad, sample_length=n_iter, burn_in=n_iter // 4, thin=n_iter // 1000, n_chains=1, seed=seed)
    rng = np.random.default_rng(seed)
    t, p = kurven(setup, w[None], c[None])
    wahr, reihen = {k: v[0] for k, v in groessen(setup, t, p).items()}, []
    for r in setup.reihen:
        rho, phi = rng.beta(r.ref.rho_a, r.ref.rho_b), rng.uniform()
        z = r.mittel((p if r.ref.groesse == "P" else t)[0])
        reihen.append(dataclasses.replace(r, wert=zufallsreihe(z, r.core()["gap"], r.ref.vorzeichen, rho, phi, rng)))
        wahr.update({f"rho[{r.ref.name}]": rho, f"phi[{r.ref.name}]": phi})
    setup = dataclasses.replace(setup, reihen=tuple(reihen))
    post = sampler.run(setup, cfg, 1)
    tt, pp = kurven(setup, post.pooled("taxa_weights"), post.pooled("tf_sample"))
    x, rp = groessen(setup, tt, pp), post.pooled("ref_par")
    for i, r in enumerate(setup.reihen):
        x[f"rho[{r.ref.name}]"], x[f"phi[{r.ref.name}]"] = rp[:, i, 0], rp[:, i, 1]
    rang = {k: float(np.mean(x[k] < wahr[k])) for k in wahr}
    guete = [np.corrcoef(np.median(y, 0), s[0])[0, 1] for y, s in ((tt, t), (pp, p))]
    return rang, guete


if __name__ == "__main__":
    pfad = sys.argv[1]
    n, it = (int(x) for x in (sys.argv[2:4] + ["150", "400000"][len(sys.argv[2:4]):]))
    # Wahrheiten: unabhaengige Zuege aus dem Prior mit rezentem Klima, ohne Vergleichsreihen
    cfg, setup = aufbau(pfad, sample_length=1_000_000, burn_in=200_000, thin=400, n_chains=6, seed=7, use_ap=False, referenzen=())
    vor = sampler.run(setup, cfg, 6)
    i = np.random.default_rng(7).choice(len(vor.pooled("alpha")), n, replace=False)
    w, c = vor.pooled("taxa_weights")[i], vor.pooled("tf_sample")[i]
    with ProcessPoolExecutor(6) as ex:
        erg = list(ex.map(eine, [(pfad, it, 1000 + j, w[j], c[j]) for j in range(n)]))
    raenge, guete = [e[0] for e in erg], np.array([e[1] for e in erg])
    print(f"{n} Faelle mit {it} Iterationen\n{'Groesse':22s} KS-p   50 %   95 %  mittlerer Rang")
    zeilen = []
    for k in raenge[0]:
        u = np.array([r[k] for r in raenge])
        zeilen.append(dict(groesse=k, ks_p=round(kstest(u, "uniform").pvalue, 3), abdeckung_50=round(np.mean(abs(u - .5) <= .25), 3),
                           abdeckung_95=round(np.mean(abs(u - .5) <= .475), 3), mittlerer_rang=round(u.mean(), 3)))
        z = zeilen[-1]
        print(f"{k:22s} {z['ks_p']:.3f}  {z['abdeckung_50']:.2f}   {z['abdeckung_95']:.2f}  {z['mittlerer_rang']:.2f}")
    print("r(Median, Wahrheit) T, P:", np.round(np.median(guete, 0), 2), "| Anteil r < 0:", np.round((guete < 0).mean(0), 2))
    if len(sys.argv) > 4:
        with open(sys.argv[4], "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(zeilen[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(zeilen)
