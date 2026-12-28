"""Moderne Pollenproben (EMPD2, Chevalier et al. 2019, doi:10.1594/PANGAEA.909130, CC BY 4.0) als Trainingsdaten.

Je Probe der Anteil jedes Pollentyps an der Summe der Landpflanzen. Vorhanden heisst: Anteil >= Mindestanteil der
Zuordnung; das blosse Vorkommen sagt wegen des Ferntransports wenig. Das Klima ist das der CRU-Zelle, wie bei den Karten.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np

from .taxa_karten import Karten, _sha256

EMPD2_DATEI = Path("_local_data/empd2/empd2.sqlite3")
EMPD2_URL = "https://store.pangaea.de/Publications/ChevalierM-etal_2019/EMPD2.sqlite3"
EMPD2_SHA256 = "5634e85d922ee0741c41a77d081010c9cc1c113966b283bc52e2051a9d3722e2"
LANDPFLANZEN = ("TRSH", "HERB", "DWAR", "LIAN", "PALM", "SUCC", "UPHE")
MIN_SUMME = 100  # Pollenkoerner


def lies(pfad: str | Path, k: Karten, pruefe: bool = True) -> tuple[Karten, np.ndarray]:
    """(Trainingsdaten mit Anteilen in ``vorkommen``, Gewicht je Probe). Proben derselben 0,5-Grad-Zelle teilen sich
    das Gewicht einer Zelle. Ohne unsichere Lage (Klasse X), Meeres- und Aestuarproben."""
    if pruefe and _sha256(Path(pfad)) != EMPD2_SHA256:
        raise ValueError(f"{pfad}: Pruefsumme weicht vom geprueften Stand ab ({EMPD2_URL})")
    with closing(sqlite3.connect(Path(pfad).resolve().as_uri() + "?mode=ro", uri=True)) as c:
        proben = c.execute("""SELECT samplename, latitude, longitude FROM metadata
            WHERE typeof(latitude) <> 'text' AND typeof(longitude) <> 'text' AND latitude IS NOT NULL
              AND longitude IS NOT NULL AND locationreliability <> 'X'
              AND samplecontext NOT IN ('marine', 'estuarine') ORDER BY samplename""").fetchall()
        werte = c.execute(f"""SELECT samplename, acc_varname, sum(count) FROM p_counts JOIN p_vars USING (var_)
            WHERE groupid IN ({','.join('?' * len(LANDPFLANZEN))}) AND count > 0 GROUP BY 1, 2""",
                          LANDPFLANZEN).fetchall()
    lat, lon = np.array([p[1:] for p in proben], float).T
    zelle = {(a, b): i for i, (a, b) in enumerate(zip(np.floor(k.lat * 2), np.floor(k.lon * 2)))}
    z = np.array([zelle.get(s, -1) for s in zip(np.floor(lat * 2), np.floor(lon * 2))])
    zeile = {p[0]: i for i, p in enumerate(proben)}
    namen = sorted({w[1] for w in werte})
    spalte = {n: i for i, n in enumerate(namen)}
    a = np.zeros((len(proben), len(namen)))
    for s, n, x in werte:
        if s in zeile:
            a[zeile[s], spalte[n]] = x
    summe = a.sum(axis=1)
    ok = (z >= 0) & (summe >= MIN_SUMME)
    z = z[ok]
    a = a[ok] / summe[ok, None]
    _, idx, anzahl = np.unique(z, return_inverse=True, return_counts=True)
    daten = replace(k, lat=lat[ok], lon=lon[ok], temp=k.temp[z], pann=k.pann[z], namen=np.array(namen), vorkommen=a,
                    zellen_global=(a > 0).sum(axis=0), teilkarte=np.zeros(len(namen), bool))
    return daten, 1.0 / anzahl[idx]
