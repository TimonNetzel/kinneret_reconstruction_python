"""Abbildung: Baumpollen beider Kerne gegen Soreq und Aenderung des Niederschlags je Lauf.

  python tools/standort_abbildung.py reference/vergleiche/birkat_ram/laeufe.csv docs/abbildungen/birkat_ram.png"""

import csv
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kinneret_recon.config import Referenz
from kinneret_recon.data import load_inputs
from kinneret_recon.referenzen import baue_reihe
from standort_vergleich import baumpollen_ohne_olea

BLAU, ORANGE, GRAU, HELL = "#2a78d6", "#eb6834", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                     "text.color": "#0b0b0b", "axes.labelcolor": GRAU, "xtick.color": GRAU, "ytick.color": GRAU})


def baumpollen(ordner):
    inp = load_inputs(ordner)
    w = inp.depth_given_age[:, (inp.depth - inp.depth.min()).astype(int)]
    w = w / w.sum(1, keepdims=True)
    return inp.age, w @ inp.ap_depth, w @ baumpollen_ohne_olea(inp)


with open(sys.argv[1], encoding="utf-8") as f:
    laeufe = {(z["fall"], z["kalibrierung"]): z for z in csv.DictReader(f)}
fig = plt.figure(figsize=(9, 9.6))
gs = fig.add_gridspec(4, 3, height_ratios=(1, 1.1, 1.1, 1.9), hspace=0.42, wspace=0.12)
oben = [fig.add_subplot(gs[i, :]) for i in range(3)]
age, kap, kohne = baumpollen("data/in")
bage, bap, bohne = baumpollen("_local_data/birkat_ram")
s = baue_reihe(Referenz("Soreq", "P", -1, "data/proxy/soreq_grant2012.csv"), age, kap)
oben[0].plot(s.alter / 1000, s.wert, "o-", color=GRAU, ms=3.5, lw=1.2)
oben[0].invert_yaxis()
oben[0].set_title("Soreq δ18O [‰], Achse umgekehrt: oben feuchter", loc="left", fontsize=9)
for ax, x, a, b, farbe, ort in ((oben[1], age, kap, kohne, BLAU, "See Genezareth"), (oben[2], bage, bap, bohne, ORANGE, "Birkat Ram")):
    ax.plot(x / 1000, a, color=farbe, lw=1.4, ls=(0, (4, 2)), label="alle Baumpollen")
    ax.plot(x / 1000, b, color=farbe, lw=2, label="ohne Olea")
    ax.set_title(f"{ort}: Baumpollen [%]", loc="left", fontsize=9)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper right", bbox_to_anchor=(1, 1.2))
for ax in oben:
    ax.axvspan(6.5, 8.95, color="#f0efec", zorder=0, lw=0)
    ax.set_xlim(0, 8.95)
    ax.grid(axis="y", color=HELL, lw=0.8)
    ax.set_axisbelow(True)
oben[0].text(6.55, oben[0].get_ylim()[0], "vor 6,5 ka", fontsize=8, color=GRAU, va="bottom")
oben[2].set_xlabel("Alter [1000 Jahre cal BP]", fontsize=8)

zeilen = [("ohne Reihe", "ohne", ""), ("Soreq + Medstack", "soreq_medstack", ""), ("nur Baumpollen", "baumpollen", ""),
          ("nur Baumpollen,\nohne Olea", "baumpollen", "_baumpollen_ohne_olea"), ("ohne Reihe, Anker:\nNiederschlag am See", "ohne", "anker")]
unten = [fig.add_subplot(gs[3, i]) for i in range(3)]
for ax, (f, titel) in zip(unten, (("2-4", "2–4 ka"), ("4-6.5", "4–6,5 ka"), ("6.5-9", "6,5–9 ka"))):
    for i, (_, kal, zusatz) in enumerate(zeilen):
        for fall, farbe, dy in (("kinneret", BLAU, -0.14), ("birkat", ORANGE, 0.14)):
            name = {"anker": {"kinneret": "kinneret_anker_400mm", "birkat": "birkat_anker_1042mm"}[fall]}.get(zusatz, fall + zusatz)
            z = laeufe.get((name, kal))
            if z:
                m, lo, hi = (float(v) for v in re.findall(r"-?\d+", z[f"dP_{f}"]))
                ax.plot([lo, hi], [i + dy] * 2, color=farbe, lw=2, solid_capstyle="round")
                ax.plot(m, i + dy, "o", color=farbe, ms=8, mec="white", mew=1.5)
    ax.axvline(0, color=GRAU, lw=1)
    ax.set(ylim=(len(zeilen) - 0.5, -0.5), xlim=(-420, 520), yticks=range(len(zeilen)))
    ax.set_yticklabels([z[0] for z in zeilen] if ax is unten[0] else [], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_title(titel, loc="left", fontsize=9)
    ax.grid(axis="x", color=HELL, lw=0.8)
    ax.set_axisbelow(True)
unten[1].set_xlabel("Niederschlag gegenüber 0–2 ka [mm]: links trockener, rechts feuchter", fontsize=8)
fig.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2, ms=7, label=n) for c, n in ((BLAU, "See Genezareth"), (ORANGE, "Birkat Ram"))],
           frameon=False, fontsize=8, ncols=2, loc="lower right", bbox_to_anchor=(0.99, 0.0))
fig.text(0.01, 0.012, "Punkte: Median, Linien: 95-%-Intervall. Methodenentwurf.", fontsize=7.5, color=GRAU)
fig.subplots_adjust(left=0.15, right=0.985, top=0.965, bottom=0.085)
fig.savefig(sys.argv[2], dpi=140)
