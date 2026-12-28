"""Eingangsdaten fuer Birkat Ram aus dem Dissertationsordner erzeugen (docs/birkat_ram.md).

  python tools/birkat_ram_daten.py <Ordner diss>

Liest nur (in diss/src/my_reconst/my_birkat_ram/data):
  in/core/pollen_counts_composite.csv     Zaehlungen des Kompositprofils: Kern 1999 (2,5-525,5 cm), Kern 2010 (ab 539 cm)
  in/core/pollen_counts_epd_taxanomy.csv  alle Pollentypen des Kerns 1999 (Neumann u. a. 2007)
  in/core/pollen_counts2.csv              Kern 2010 vollstaendig (Schiebel 2013)
  out/age_depth/age_depth_<Lauf>.out/.bacon/_ages.txt   Stichproben der Bacon-Laeufe

Schreibt Ordner im Format von data/in, nur lokal (das Repo ist oeffentlich):
  _local_data/birkat_ram             Kompositprofil, Bacon-Lauf 218 (Hauptlauf)
  _local_data/birkat_ram_1999        nur Kern 1999 (bis 542 cm), mit Sarcopoterium
  _local_data/birkat_ram_2010        nur Kern 2010 (bis 703 cm)
  _local_data/birkat_ram_alter99     Kompositprofil mit dem aelteren Bacon-Lauf 99 (alle 14C-Alter, ohne Hiatus)
Zuordnung der Spalten zu den Pollentypen: data/taxa/zuordnung_birkat_ram.toml."""

import csv
import re
import shutil
import sys
import tomllib
from pathlib import Path

import numpy as np

ZIEL = Path("_local_data")
QUELLE = Path("src/my_reconst/my_birkat_ram/data")
AGE = np.arange(-50.0, 8951.0, 50.0)  # Altersstufen wie bei Kinneret
UNTEN = 703.0  # tiefste Probe oberhalb der Schichtluecke bei 724,5 cm; darunter aelter als 9 ka
REST = "Uebrige Pollentypen"


def zahl(s: str) -> float:
    return float(s.strip().replace(",", ".") or 0)


def lies_zaehlungen(pfad: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Probentiefen und Zaehlungen je Spalte; gleichnamige Spalten werden addiert, leere uebergangen."""
    with open(pfad, encoding="latin-1", newline="") as f:
        z = [r for r in csv.reader(f) if any(x.strip() for x in r)]
    kopf, werte = [x.strip() for x in z[0]], z[1:]
    sp: dict[str, np.ndarray] = {}
    for i, name in enumerate(kopf[1:], 1):
        if name:
            sp[name] = sp.get(name, 0) + np.array([zahl(r[i]) for r in werte])
    return np.array([zahl(r[0]) for r in werte]), sp


def lies_bacon(ordner: Path, lauf: int) -> tuple[np.ndarray, np.ndarray]:
    """Tiefen der Stuetzstellen und Alter je Stichprobe (Stichproben x Stuetzstellen) eines Bacon-Laufs."""
    zeile = [z for z in (ordner / f"age_depth_{lauf}.bacon").read_text().splitlines() if z.startswith("Bacon 0:")][0]
    w = [x.strip() for x in re.sub(r"^Bacon 0:|;$", "", zeile).split(",")]
    K, oben, unten = int(w[1]), float(w[-3]), float(w[-2])
    o = np.loadtxt(ordner / f"age_depth_{lauf}.out")
    if o.shape[1] != K + 3:
        raise ValueError(f"Bacon-Lauf {lauf}: {o.shape[1]} Spalten statt {K + 3}")
    dicke = (unten - oben) / K
    return oben + dicke * np.arange(K + 1), np.cumsum(np.column_stack([o[:, 0], dicke * o[:, 1:K + 1]]), axis=1)


def alter_der_tiefe(tiefen, stuetz, alter) -> np.ndarray:
    """Alter je Stichprobe und Tiefe (Stichproben x Tiefen), linear zwischen den Stuetzstellen."""
    x = (np.atleast_1d(tiefen) - stuetz[0]) / (stuetz[1] - stuetz[0])
    i = np.clip(np.floor(x).astype(int), 0, len(stuetz) - 2)
    return alter[:, i] + (x - i) * (alter[:, i + 1] - alter[:, i])


def tiefe_des_alters(a: float, stuetz, alter) -> np.ndarray:
    """Tiefe je Stichprobe, in der das Alter a erreicht wird (wie Bacon.d.Age.R der Dissertation)."""
    i = (alter <= a).sum(axis=1) - 1
    ok = (i >= 0) & (i < len(stuetz) - 1)
    z, i = np.nonzero(ok)[0], i[ok]
    return stuetz[i] + (a - alter[z, i]) / (alter[z, i + 1] - alter[z, i]) * (stuetz[1] - stuetz[0])


def dichte(x: np.ndarray, raster: np.ndarray) -> np.ndarray:
    """Gauss-Kerndichte mit der Bandbreite von R density() (bw.nrd0), auf dem Raster auf 1 normiert."""
    lo = min(x.std(ddof=1), np.subtract(*np.quantile(x, [0.75, 0.25])) / 1.34) or x.std(ddof=1)
    bw = 0.9 * lo * len(x) ** -0.2
    fein = np.arange(raster[0] - 60, raster[-1] + 60, 0.1)
    h = np.histogram(x, bins=fein)[0]
    mitte = (fein[1:] + fein[:-1]) / 2
    m = h > 0
    d = np.exp(-0.5 * ((raster[:, None] - mitte[m]) / bw) ** 2) @ h[m]
    if not d.sum() > 0:  # Alter ganz ausserhalb der Proben: naechster Rasterpunkt
        d = (np.arange(len(raster)) == np.argmin(abs(raster - np.median(x)))).astype(float)
    return d / d.sum()


def altersmodell(tiefen, stuetz, alter) -> dict:
    raster = tiefen.min() + np.arange(int(tiefen.max() - tiefen.min()) + 2)
    mittel = np.round(alter_der_tiefe(tiefen, stuetz, alter).mean(axis=0))
    age = AGE[AGE <= mittel.max()]  # nicht ueber die unterste Probe hinaus
    return dict(depth_given_age=np.stack([dichte(tiefe_des_alters(a, stuetz, alter), raster) for a in age]),
                age_regular=age, depth=tiefen, age_mean=mittel)


def kerndaten(tiefen, sp, zuordnung, feld) -> dict:
    """Anteile an der Pollensumme AP + NAP der Quelle; was nicht zugeordnet ist, steht in REST."""
    summe = sp["AP"] + sp["NAP"]
    namen, anteile = [], []
    for t in zuordnung:
        if t.get(feld):
            namen.append(t["name"])
            anteile.append(sum(sp[s] for s in t[feld]) / summe)
    a = np.column_stack(anteile)
    if a.sum(axis=1).max() > 1:
        raise ValueError("die zugeordneten Pollentypen uebersteigen die Pollensumme")
    a = np.column_stack([a, 1 - a.sum(axis=1)])
    return dict(taxa_spectrum_depth=a, taxa_names=np.array([*namen, REST]), biomes_assign=np.ones((len(namen) + 1, 1)),
                ap_depth=100 * sp["AP"] / summe)


def main(diss: Path) -> None:
    q = diss / QUELLE
    with open("data/taxa/zuordnung_birkat_ram.toml", "rb") as f:
        zuordnung = tomllib.load(f)["pollentyp"]
    komposit = lies_zaehlungen(q / "in/core/pollen_counts_composite.csv")
    k1999 = lies_zaehlungen(q / "in/core/pollen_counts_epd_taxanomy.csv")
    k2010 = lies_zaehlungen(q / "in/core/pollen_counts2.csv")
    bacon = {n: lies_bacon(q / "out/age_depth", n) for n in (218, 99)}
    for n, (stuetz, alter) in bacon.items():  # gegen die von Bacon selbst abgelegte Tabelle
        t = np.loadtxt(q / f"out/age_depth/age_depth_{n}_ages.txt", skiprows=1)
        t = t[(t[:, 0] <= 715)]
        d = alter_der_tiefe(t[:, 0], stuetz, alter).mean(axis=0) - t[:, 4]
        print(f"Bacon-Lauf {n}: {len(alter)} Stichproben; mittleres Alter weicht bis 715 cm hoechstens {abs(d).max():.1f} Jahre "
              "von der abgelegten Tabelle ab")
    for ordner, (tiefen, sp), feld, lauf in (("birkat_ram", komposit, "spalten_komposit", 218),
                                             ("birkat_ram_1999", k1999, "spalten_epd", 218),
                                             ("birkat_ram_2010", k2010, "spalten_2010", 218),
                                             ("birkat_ram_alter99", komposit, "spalten_komposit", 99)):
        m = tiefen <= UNTEN
        tiefen, sp = tiefen[m], {k: v[m] for k, v in sp.items()}
        ziel = ZIEL / ordner
        ziel.mkdir(parents=True, exist_ok=True)
        am = altersmodell(tiefen, *bacon[lauf])
        np.savez_compressed(ziel / "age_depth_relationship.npz", **am)
        np.savez_compressed(ziel / "core_data.npz", **kerndaten(tiefen, sp, zuordnung, feld))
        for f in ("nnet_fit_params.npz", "terrain_colors.npz"):  # verlangt load_inputs; im Taxon-Modell ohne Wirkung
            shutil.copyfile(Path("data/in") / f, ziel / f)
        shutil.copyfile("data/birkat_ram/standort.toml", ziel / "standort.toml")
        n = [int(((am["age_mean"] >= a) & (am["age_mean"] < b)).sum()) for a, b in ((-99, 2000), (2000, 4000), (4000, 6500), (6500, 9000))]
        print(f"{ziel}: {len(tiefen)} Proben, {tiefen.min():g}-{tiefen.max():g} cm, mittleres Alter {am['age_mean'][0]:.0f} bis "
              f"{am['age_mean'][-1]:.0f} cal BP; Proben in 0-2/2-4/4-6,5/6,5-9 ka: {n}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
