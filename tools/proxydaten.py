"""Vergleichsreihen (Soreq, Medstack) unveraendert aus den Quelldateien nach data/proxy/ uebernehmen.

  python tools/proxydaten.py <Ordner mit soreq_2003-noaa.txt und grant2012soreq.txt> <Mediterranean_stack.tab>

Es werden nur Spalten ausgewaehlt und Alter von ka in Jahre umgerechnet; keine Glaettung, keine Korrektur."""

import csv
import hashlib
import sys
from pathlib import Path

SOREQ, MEDSTACK = Path(sys.argv[1]), Path(sys.argv[2])
ZIEL = Path("data/proxy")


def zeilen(pfad):
    """Datenzeilen einer Tabulator-Datei ohne Kopf (# bei NOAA, /* */ bei PANGAEA)."""
    text = pfad.read_text(encoding="utf-8")
    if text.startswith("/*"):
        text = text.split("*/", 1)[1].lstrip("\n")
    return list(csv.reader((z for z in text.splitlines() if z.strip() and not z.startswith("#")), delimiter="\t"))


def schreibe(name, quelle, spalten, kopf):
    kopfzeile, *daten = zeilen(quelle)
    alter, wert = spalten
    reihe = [(round(1000 * float(z[alter])), float(z[wert])) for z in daten
             if len(z) > max(spalten) and z[alter].strip() and z[wert].strip()]
    reihe.sort(key=lambda x: x[0])
    text = [*kopf, f"Quelldatei: {quelle.name}, SHA-256 {hashlib.sha256(quelle.read_bytes()).hexdigest()}",
            f"Spalten {alter + 1} ({kopfzeile[alter]}) und {wert + 1} ({kopfzeile[wert]}); Alter in Jahre umgerechnet, sonst unveraendert"]
    with open(ZIEL / name, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"# {z}\n" for z in text)
        f.write("alter_cal_BP,d18O\n")
        f.writelines(f"{a},{w:g}\n" for a, w in reihe)
    print(name, len(reihe), reihe[0], reihe[-1], "bis 9 ka:", sum(a <= 9000 for a, _ in reihe))


ZIEL.mkdir(parents=True, exist_ok=True)
schreibe("soreq_grant2012.csv", SOREQ / "grant2012soreq.txt", (8, 9),
         ["Soreq-Hoehle (Israel), d18O Calcit [Promille VPDB], Alter nach Bayes-Modellierung der MC-ICP-MS-U/Th-Daten",
          "Grant u. a. (2012), Nature 491, 744-747, doi:10.1038/nature11593; Daten: NOAA/WDS Paleoclimatology, doi:10.25921/mf4a-k406"])
schreibe("soreq_barmatthews2003.csv", SOREQ / "soreq_2003-noaa.txt", (0, 1),
         ["Soreq-Hoehle (Israel), d18O Calcit [Promille VPDB], Komposit mit der frueheren Chronologie",
          "Bar-Matthews u. a. (2003), Geochim. Cosmochim. Acta 67, 3181-3199, doi:10.1016/S0016-7037(02)01031-1; "
          "Daten: NOAA/WDS Paleoclimatology, doi:10.25921/8a4v-ac50"])
schreibe("medstack_wang2010.csv", MEDSTACK, (0, 5),
         ["Oestliches Mittelmeer, d18O planktonischer Foraminiferen (Globigerinoides ruber) [Promille PDB], Stack in 1000-Jahr-Schritten",
          "Wang u. a. (2010), Earth Planet. Sci. Lett. 290, 319-330, doi:10.1016/j.epsl.2009.12.028; "
          "Daten: PANGAEA, doi:10.1594/PANGAEA.790006, Lizenz CC BY 3.0"])
