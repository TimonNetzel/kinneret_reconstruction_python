"""Abbildung der Transferfunktionen: python tools/taxa_tf_abbildung.py [npz] [png]"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

npz = sys.argv[1] if len(sys.argv) > 1 else "data/taxa/transferfunktionen.npz"
png = sys.argv[2] if len(sys.argv) > 2 else "docs/abbildungen/taxa_transferfunktionen.png"
SEE = (17.8, 529.0)  # CRU 1961-1990, Zelle am See Genezareth
TINTE, GRAU = "#0b0b0b", "#52514e"

d = np.load(npz)
cmap = LinearSegmentedColormap.from_list("blau", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
n, sp = len(d["pollentyp"]), 5
ze = -(-n // sp)
fig, axs = plt.subplots(ze, sp, figsize=(13, 2.75 * ze + 0.6), sharex=True, sharey=True, layout="constrained")
for ax in axs.flat[n:]:
    ax.set_visible(False)
for i, (ax, name) in enumerate(zip(axs.flat, d["pollentyp"])):
    m = ax.pcolormesh(d["temp"], d["pann"], np.exp(d["log_l"][i]), cmap=cmap, vmin=0, vmax=1, rasterized=True)
    ax.plot(*SEE, "o", ms=8, mfc=TINTE, mec="white", mew=1.5)
    zusatz = {"karten": "", "gbif": "GBIF-Funde", "empd2": "Pollenproben ab 2 %"}[str(d["quelle"][i])]
    zusatz = ", ".join(x for x in (zusatz, "" if d["brauchbar"][i] else "schwach") if x)
    ax.set_title(name + (f"\n({zusatz})" if zusatz else ""), fontsize=10, color=TINTE)
    ax.tick_params(colors=GRAU, labelsize=8, length=0)
    ax.spines[:].set_visible(False)
    if i + sp >= n:
        ax.tick_params(labelbottom=True)
fig.supxlabel("Jahresmitteltemperatur [°C]", fontsize=10, color=GRAU)
fig.supylabel("Jahresniederschlag [mm]", fontsize=10, color=GRAU)
b = fig.colorbar(m, ax=axs, shrink=0.6, aspect=30)
b.set_label("Wahrscheinlichkeit des Vorkommens", color=GRAU)
b.outline.set_visible(False)
fig.suptitle("Vorkommen je Pollentyp nach Klima; Punkt: heutiges Klima am See Genezareth", fontsize=12, color=TINTE)
fig.savefig(png, dpi=110)
print(png)
