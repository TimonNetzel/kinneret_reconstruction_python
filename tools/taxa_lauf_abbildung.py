"""Abbildung: Lauf des Taxon-Modells (results/taxa_kinneret) neben dem Standard v3 (Biom-Modell).

  python tools/taxa_lauf_abbildung.py results/taxa_kinneret docs/abbildungen/taxa_kinneret_lauf.png"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def lies(p):
    with open(p, encoding="utf-8") as f:
        z = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in z]) for k in z[0]}


a, b = lies(sys.argv[1] + "/rekonstruktion_alter.csv"), lies("reference/laeufe/standard_v3/rekonstruktion_alter.csv")
BLAU, ORANGE, GRAU = "#2a78d6", "#eb6834", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                     "text.color": "#0b0b0b", "axes.labelcolor": GRAU, "xtick.color": GRAU, "ytick.color": GRAU})
fig, axs = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True, height_ratios=(3, 2, 2))
x = a["age_cal_BP"] / 1000
for ax, d, v, farbe, name in ((axs[0], a, "P_ANN", BLAU, "Taxon-Modell"), (axs[0], b, "P_ANN", ORANGE, "Standard v3 (Biome)"),
                              (axs[1], a, "T_ANN", BLAU, "Taxon-Modell"), (axs[2], b, "T_DJF", ORANGE, "Standard v3")):
    ax.fill_between(x, d[v + "_q25"], d[v + "_q75"], color=farbe, alpha=0.18, lw=0)
    ax.plot(x, d[v + "_q50"], color=farbe, lw=2, label=name)
axs[0].axvspan(6.5, x.max(), color="#f0efec", zorder=0)
axs[0].text(6.55, axs[0].get_ylim()[1], "Kalibrierung mit Baumpollen", color=GRAU, fontsize=8, va="top")
axs[0].legend(frameon=False, loc="lower right", ncols=2)
for ax, t in zip(axs, ("Jahresniederschlag [mm]", "Taxon-Modell: Jahresmitteltemperatur [°C]",
                       "Standard v3: Wintertemperatur (Dezember bis Februar) [°C]")):
    ax.set_title(t, loc="left", fontsize=9)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
axs[-1].set_xlabel("Alter [1000 Jahre cal BP]")
axs[-1].set_xlim(x.min(), x.max())
fig.text(0.01, 0.005, "Linie: Median, Band: 25–75 %. Methodenentwurf, noch nicht mit unabhängigen Klimadaten geprüft.", fontsize=7.5,
         color=GRAU)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(sys.argv[2], dpi=140)
