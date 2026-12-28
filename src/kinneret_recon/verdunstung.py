"""Potenzielle Verdunstung (PET) aus CRU TS 4.00 und daraus abgeleitete Feuchtegroessen je Rasterzelle.

Version 4.00 wie Temperatur und Niederschlag der Transferfunktionen (taxa_karten.py). Die Dateien liegen nur lokal in
``_local_data/cru_pet`` (Climatic Research Unit, University of East Anglia; Open Database License):
https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.00/cruts.1701270849.v4.00/pet/
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np

from .taxa_karten import Karten, _sha256

PET_ORDNER = Path("_local_data/cru_pet")
PET_DATEIEN = {
    "cru_ts4.00.1961.1970.pet.dat.nc.gz": "0d4eae6e5d226c792d25364aa1af22a1bc660a53093e951da47f4719b45ee6a6",
    "cru_ts4.00.1971.1980.pet.dat.nc.gz": "0699f266f9d97794e05b9acab2c434a71bdd07df6580e6e5a53c33646973c037",
    "cru_ts4.00.1981.1990.pet.dat.nc.gz": "107e6921d04c4a803c93d800f6bc7e4d898d3386454eb7b468fe603f1750f57a",
}
FU_W = 2.6  # Formparameter der Budyko-Kurve nach Fu, ueblicher Wert


def jahressumme(je_tag: np.ndarray, jahr0: int) -> np.ndarray:
    """Mittlere Jahressumme [mm] aus Monatswerten in mm/Tag, Form (Monate, ...), beginnend im Januar von jahr0."""
    m = np.datetime64(f"{jahr0}-01") + np.arange(len(je_tag) + 1).astype("timedelta64[M]")
    tage = np.diff(m.astype("datetime64[D]")).astype(float)
    if len(je_tag) % 12:
        raise ValueError("nur ganze Jahre")
    return np.tensordot(tage, je_tag, 1) / (len(je_tag) / 12)


def pet_je_zelle(k: Karten, ordner: str | Path = PET_ORDNER) -> np.ndarray:
    """Mittlere Jahressumme der PET 1961-1990 [mm] fuer die Zellen in k."""
    from scipy.io import netcdf_file

    summe = np.zeros(len(k.lat))
    for name, soll in PET_DATEIEN.items():
        pfad = Path(ordner) / name
        if _sha256(pfad) != soll:
            raise ValueError(f"{pfad}: Pruefsumme weicht vom geprueften Stand ab")
        with gzip.open(pfad) as g, netcdf_file(io.BytesIO(g.read()), mmap=False) as nc:
            v = nc.variables["pet"]
            if v.units != b"mm/day":  # in diss/.../cru_ts4.00_annual_cwd_levante.nc wurde das uebersehen
                raise ValueError(f"{pfad}: Einheit {v.units!r} statt mm/day")
            lat, lon = nc.variables["lat"][:].astype(float), nc.variables["lon"][:].astype(float)
            i, j = np.searchsorted(lat, k.lat), np.searchsorted(lon, k.lon)
            if not (np.allclose(lat[i], k.lat) and np.allclose(lon[j], k.lon)):
                raise ValueError(f"{pfad}: anderes Raster als die Karten")
            x = v[:][:, i, j].astype(float)
        x[x > 1e20] = np.nan
        summe += jahressumme(x, int(name.split(".")[2]))
    return summe / len(PET_DATEIEN)


def verdunstungsanteil(p_pet: np.ndarray, w: float = FU_W) -> np.ndarray:
    """Tatsaechliche durch potenzielle Verdunstung (0 bis 1) aus P/PET nach Fu/Budyko; saettigt in feuchtem Klima."""
    x = np.asarray(p_pet, float)
    return 1 + x - (1 + x**w) ** (1 / w)
