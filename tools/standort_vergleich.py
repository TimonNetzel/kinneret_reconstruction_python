"""Kinneret und Birkat Ram mit demselben Taxon-Modell: Hauptlaeufe, Pruefvarianten und Pollensignale beider Kerne.

  python tools/standort_vergleich.py [Iterationen] [Ordner fuer CSV]

Vorher: python tools/birkat_ram_daten.py <Ordner diss>. Die Variante "laubeichen" braucht zusaetzlich
_local_data/transferfunktionen_laubeichen.npz (docs/birkat_ram.md); fehlt die Datei, entfaellt sie.
Schreibt laeufe.csv (P und T gegenueber 0-2 ka je Lauf), pollen.csv (Pollenanteile je Zeitfenster) und reihen.csv
(Baumpollen jedes Kerns gegen Soreq) sowie results/standort_vergleich/kurven.npz fuer die Abbildung."""

import csv
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kinneret_recon import sampler
from kinneret_recon.config import Config, Referenz
from kinneret_recon.data import load_inputs
from kinneret_recon.diagnostics import summarize
from kinneret_recon.model import ap_without, build_setup
from kinneret_recon.postprocess import biome_ratios, reconstruct
from kinneret_recon.referenzen import baue_reihe

FENSTER = {"2-4": (2000, 4000), "4-6.5": (4000, 6500), "6.5-9": (6500, 9001)}
FRUEH = "6.5-9_gegen_2.5-6.5"
KIN, BIR = (Config.from_toml(f"configs/taxa_multiproxy_{x}.toml") for x in ("kinneret", "birkat_ram"))
LAUB = "_local_data/transferfunktionen_laubeichen.npz"
ohne_typ = lambda c, *weg: tuple(t for t in c.sampler.taxa if t not in weg)
# Name: (Konfiguration, Datenordner, Aenderungen am Sampler)
FAELLE = {
    "kinneret": (KIN, None, {}),
    "kinneret_8_typen": (KIN, None, dict(taxa=BIR.sampler.taxa)),
    "birkat": (BIR, None, {}),
    "birkat_nur_kern_1999": (BIR, "_local_data/birkat_ram_1999", dict(taxa=KIN.sampler.taxa)),
    "birkat_nur_kern_2010": (BIR, "_local_data/birkat_ram_2010", {}),
    "birkat_bacon_99": (BIR, "_local_data/birkat_ram_alter99", {}),
    # Niederschlag am See statt CRU im Umkreis von 50 km (Schiebel 2013, 3.5.1 und 3.5.2); Sd 10 % angenommen
    "kinneret_anker_400mm": (KIN, None, dict(recent_pann_mean=400.0, recent_pann_sd=40.0)),
    "birkat_anker_1042mm": (BIR, None, dict(recent_pann_mean=1042.0, recent_pann_sd=104.0)),
    "birkat_ohne_q_ithaburensis": (BIR, None, dict(taxa=ohne_typ(BIR, "Quercus ithaburensis type"))),
    # Baumpollenkurve ohne Olea (auch in der Pollensumme) bzw. im 500-Jahre-Schritt von Birkat Ram
    "kinneret_baumpollen_ohne_olea": (KIN, None, {}),
    "kinneret_baumpollen_500": (KIN, None, {}),
    "birkat_laubeichen": (BIR, None, dict(taxa_tf=LAUB)),
    "kinneret_laubeichen": (KIN, None, dict(taxa_tf=LAUB)),
}
KALIBRIERUNG = {"ohne": (), "soreq_medstack": ("Soreq", "Medstack"), "baumpollen": ("Baumpollen",)}


def baumpollen_ohne_olea(inp, neue_summe=True):
    """Baumpollen ohne Olea in %. Neue Summe: Olea zaehlt auch in der Pollensumme nicht mit, sonst druecken viele
    Olea-Pollen rechnerisch die Anteile aller anderen Baeume."""
    if "Uebrige Pollentypen" in inp.taxa_names:  # Birkat Ram: Anteile an der Pollensumme
        olea = 100 * inp.taxa_counts_depth[:, list(inp.taxa_names).index("Olea europaea")] / inp.taxa_counts_depth.sum(1)
        ohne = inp.ap_depth - olea
    else:  # Kinneret: Anteile beziehen sich auf die 33 Typen, nicht auf die Pollensumme der Baumpollenkurve
        ohne = ap_without(inp, ["Olea europaea"])
        olea = inp.ap_depth - ohne
    return 100 * ohne / (100 - olea) if neue_summe else ohne


def laeufe():
    for fall in FAELLE:
        if "laubeichen" in fall and not Path(LAUB).is_file():
            continue
        for kal in KALIBRIERUNG:
            if kal == "baumpollen" and fall == "birkat_nur_kern_1999":  # reicht nicht vor 6,5 ka
                continue
            if kal != "baumpollen" and fall.startswith("kinneret_baumpollen"):  # aendert nur diese Reihe
                continue
            yield fall, kal


def eine(a):
    fall, kal, n_iter = a
    basis, ordner, neu = FAELLE[fall]
    refs = tuple(dataclasses.replace(r, nur_vergleich=False) for r in basis.sampler.referenzen if r.name in KALIBRIERUNG[kal])
    if fall == "kinneret_baumpollen_500":
        refs = tuple(dataclasses.replace(r, schritt=500) for r in refs)
    cfg = dataclasses.replace(basis.sampler, sample_length=n_iter, burn_in=n_iter // 4, thin=n_iter // 4000, referenzen=refs,
                              calibration_age_range=None, **neu)
    inp = load_inputs(ordner or basis.data_dir)
    if fall == "kinneret_baumpollen_ohne_olea":
        inp = dataclasses.replace(inp, ap_depth=baumpollen_ohne_olea(inp))
    setup = build_setup(inp, cfg)
    post = sampler.run(setup, cfg, 4)
    t, p = reconstruct(biome_ratios(setup.taxa_spectrum_age, post.pooled("taxa_weights"), setup.inputs.biomes_assign),
                       post.pooled("tf_sample"), setup.num_taxa)
    age = setup.inputs.age
    s = summarize(post, setup.taxa_tf.namen, setup.taxa_tf.namen, [r.ref.name for r in setup.reihen])
    z = dict(fall=fall, kalibrierung=kal, typen=setup.num_taxa, abdeckung=round(float(setup.abdeckung.mean()), 2),
             rhat_max=round(max(x["rhat"] for x in s), 3), ess_min=round(min(x["ess_bulk"] for x in s)))
    diff = {}
    for n, x, d in (("P", p, 0), ("T", t, 1)):
        jung = x[:, (age >= 0) & (age < 2000)].mean(1)
        for f, (lo, hi) in FENSTER.items():
            m = (age >= lo) & (age < hi)
            if m.sum() < 10:  # Kern reicht nicht so weit zurueck
                z[f"d{n}_{f}"] = z[f"anteil_groesser_0_{n}_{f}"] = ""
                continue
            diff[n, f] = x[:, m].mean(1) - jung
        if (n, "6.5-9") in diff:  # Bezug ohne die Rodungen ab der hellenistischen Zeit
            diff[n, FRUEH] = x[:, (age >= 6500) & (age < 9001)].mean(1) - x[:, (age >= 2500) & (age < 6500)].mean(1)
        for f in (*FENSTER, FRUEH):
            if (n, f) in diff:
                v = diff[n, f]
                q = np.quantile(v, (0.5, 0.025, 0.975))
                z[f"d{n}_{f}"] = f"{q[0]:.{d}f} [{q[1]:.{d}f}, {q[2]:.{d}f}]"
                z[f"anteil_groesser_0_{n}_{f}"] = round(float((v > 0).mean()), 2)
    for i, r in enumerate(setup.reihen):
        z[f"rho_{r.ref.name}"] = round(float(np.median(post.pooled("ref_par")[:, i, 0])), 2)
    return z, age, np.quantile(p, (0.25, 0.5, 0.75), axis=0), np.quantile(t, (0.25, 0.5, 0.75), axis=0), diff


def pollensignale():
    """Pollenanteile je Zeitfenster und Baumpollen gegen Soreq, ohne jedes Klimamodell."""
    soreq = Referenz("Soreq", "P", -1, "data/proxy/soreq_grant2012.csv")
    fenster = {"0-2": (0, 2000), **FENSTER}
    anteile, reihen = [], []
    for kern, ordner in (("kinneret", KIN.data_dir), ("birkat", BIR.data_dir), ("birkat_nur_kern_2010", "_local_data/birkat_ram_2010"),
                         ("birkat_bacon_99", "_local_data/birkat_ram_alter99")):
        inp = load_inputs(ordner)
        w = inp.depth_given_age[:, (inp.depth - inp.depth.min()).astype(int)]
        w = w / w.sum(1, keepdims=True)
        sp = inp.taxa_counts_depth / inp.taxa_counts_depth.sum(1, keepdims=True)
        namen, age = [str(n) for n in inp.taxa_names], inp.age
        ap = w @ inp.ap_depth
        ap_o, ap_alt = w @ baumpollen_ohne_olea(inp), w @ baumpollen_ohne_olea(inp, neue_summe=False)
        kurven = {"Baumpollen": ap, "Baumpollen ohne Olea": ap_o,
                  **{n: 100 * (w @ sp[:, namen.index(n)]) for n in namen if n in KIN.sampler.taxa + ("Olea europaea",)}}
        for n, k in kurven.items():
            anteile.append(dict(kern=kern, kurve=n, **{f: round(float(k[(age >= a) & (age < b)].mean()), 2) for f, (a, b) in fenster.items()}))
        for zeit, (von, bis) in {"0-9": (0, 9000), "2-9": (2000, 9000), "6.5-9": (6500, 9000)}.items():
            for schritt in (250, 500):
                for dat, datei in (("Grant 2012", soreq.datei), ("Bar-Matthews 2003", "data/proxy/soreq_barmatthews2003.csv")):
                    r = baue_reihe(dataclasses.replace(soreq, datei=datei, von=von, bis=bis, schritt=schritt), age, ap)
                    reihen.append(dict(kern=kern, zeit_ka=zeit, schritt=schritt, soreq=dat, punkte=len(r.alter),
                                       r_baumpollen=round(float(r.korrelation(ap)), 2),
                                       r_baumpollen_ohne_olea=round(float(r.korrelation(ap_o)), 2),
                                       r_ohne_olea_alte_summe=round(float(r.korrelation(ap_alt)), 2)))
    return anteile, reihen


def schreibe(zeilen, pfad):
    felder = list(dict.fromkeys(k for z in zeilen for k in z))
    with open(pfad, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=felder, lineterminator="\n")
        w.writeheader()
        w.writerows(zeilen)


if __name__ == "__main__":
    n_iter = int(sys.argv[1]) if len(sys.argv) > 1 else 600_000
    ziel = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    alle, kurven, diffs, zeilen = list(laeufe()), {}, {}, []
    with ProcessPoolExecutor(2) as ex:
        for (fall, kal), (z, age, p, t, d) in zip(alle, ex.map(eine, [(*a, n_iter) for a in alle])):
            print(" | ".join(f"{k}: {v}" for k, v in z.items() if v != ""), flush=True)
            zeilen.append(z)
            diffs[fall, kal] = d
            kurven |= {f"{fall}|{kal}|age": age, f"{fall}|{kal}|P": p, f"{fall}|{kal}|T": t}
    # Unterschied der Aenderungen zwischen den Kernen (unabhaengige Laeufe, Ziehungen zufaellig gepaart)
    rng = np.random.default_rng(1)
    for kal in KALIBRIERUNG:
        z, a, b = dict(fall="birkat minus kinneret_8_typen", kalibrierung=kal), diffs["birkat", kal], diffs["kinneret_8_typen", kal]
        for (n, f), v in a.items():
            q = np.quantile(rng.permutation(v) - rng.permutation(b[n, f])[:len(v)], (0.5, 0.025, 0.975))
            z[f"d{n}_{f}"] = f"{q[0]:.{int(n == 'T')}f} [{q[1]:.{int(n == 'T')}f}, {q[2]:.{int(n == 'T')}f}]"
        zeilen.append(z)
        print(z)
    anteile, reihen = pollensignale()
    for z in anteile + reihen:
        print(" | ".join(str(v) for v in z.values()))
    Path("results/standort_vergleich").mkdir(parents=True, exist_ok=True)
    np.savez_compressed("results/standort_vergleich/kurven.npz", **kurven)
    if ziel:
        ziel.mkdir(parents=True, exist_ok=True)
        for n, z in (("laeufe", zeilen), ("pollen", anteile), ("reihen", reihen)):
            schreibe(z, ziel / f"{n}.csv")
