"""Abbildung: Lauf mit zwei Klima-Referenzen (Soreq, Medstack) neben dem nur an Baumpollen kalibrierten.

  python tools/multiproxy_abbildung.py results/taxa_multiproxy_kinneret results/taxa_kinneret docs/abbildungen/multiproxy_kinneret.png"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kinneret_recon.config import Config
from kinneret_recon.data import load_inputs
from kinneret_recon.model import build_setup


def lies(p):
    with open(p + "/rekonstruktion_alter.csv", encoding="utf-8") as f:
        z = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in z]) for k in z[0]}


neu, alt = lies(sys.argv[1]), lies(sys.argv[2])
setup = build_setup(load_inputs("data/in"), Config.from_toml(sys.argv[1] + "/config.toml").sampler)
reihen = {r.ref.name: r for r in setup.reihen + setup.nur_vergleich}
BLAU, ORANGE, GRAU = "#2a78d6", "#eb6834", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                     "text.color": "#0b0b0b", "axes.labelcolor": GRAU, "xtick.color": GRAU, "ytick.color": GRAU})
fig, axs = plt.subplots(5, 1, figsize=(8.5, 10.5), sharex=True, height_ratios=(3, 1.6, 1.4, 3, 1.6))
x = neu["age_cal_BP"] / 1000
for ax, v, titel in ((axs[0], "P_ANN", "Jahresniederschlag [mm]"), (axs[3], "T_ANN", "Jahresmitteltemperatur [°C]")):
    ax.fill_between(x, neu[v + "_q25"], neu[v + "_q75"], color=BLAU, alpha=0.18, lw=0)
    ax.plot(x, neu[v + "_q50"], color=BLAU, lw=2, label="kalibriert an Soreq und Medstack")
    ax.plot(x, alt[v + "_q50"], color=ORANGE, lw=1.6, label="kalibriert nur an Baumpollen")
    ax.set_title(titel, loc="left", fontsize=9)
axs[0].legend(frameon=False, ncols=2, loc="lower right", fontsize=8)
for ax, n, titel in ((axs[1], "Soreq", "Soreq δ18O [‰], Achse umgekehrt: oben feuchter"),
                     (axs[4], "Medstack", "Medstack δ18O [‰], Achse umgekehrt: oben wärmer")):
    ax.plot(reihen[n].alter / 1000, reihen[n].wert, "o-", color=GRAU, ms=3.5, lw=1.2)
    ax.invert_yaxis()
    ax.set_title(titel, loc="left", fontsize=9)
b = reihen["Baumpollen"]
axs[2].plot(b.alter / 1000, b.wert, "o-", color=GRAU, ms=3.5, lw=1.2)
axs[2].set_title("Baumpollen [%], nur zum Vergleich, vor 6,5 ka: oben feuchter", loc="left", fontsize=9)
for ax in axs:
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
axs[-1].set_xlabel("Alter [1000 Jahre cal BP]")
axs[-1].set_xlim(x.min(), x.max())
fig.text(0.01, 0.005, "Linie: Median, Band: 25–75 % (Lauf mit Soreq und Medstack). Methodenentwurf.", fontsize=7.5, color=GRAU)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(sys.argv[3], dpi=140)
