"""Verbreitungskarten der Dissertation (Netzel, 2022) und CRU-Klima 1961-1990 als Trainingsdaten je Rasterzelle.

Quelle ist der nur lesend benutzte Ordner ``diss`` (globale 0,5-Grad-Karten mit 283 Ebenen, Klima im Fenster
10,75 W-59,75 O, 25,25-80,25 N). ``einlesen`` prueft die Pruefsummen und schreibt ``_local_data/taxa_karten.npz``.
Diese Datei wird nicht eingecheckt: Das Repo ist oeffentlich, die Karten beruhen auf veroeffentlichten Atlanten.
"""

from __future__ import annotations

import gzip
import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KARTEN_DATEI = Path("_local_data/taxa_karten.npz")
QUELLORDNER = "src/my_reconst/my_ohrid/data/in/climate_data"
QUELLEN = {
    "taxa_distribution_ww.rdata": "89a5e35906e2bd50ae5c85881269aecc59992f91744c6f879cc481e7ff875073",
    "cru_tann_europe.nc": "3f794e1f81a90ac19962959acf7114917df5a2a635664b72c617277850762a9b",
    "cru_pann_europe.nc": "38eb08cb9683e8053b4561b5190351e2761d94c6cee99d6af8983202b3719ea4",
    "cru_winter_temp_europe.nc": "dbc20423e470f3c088056a2b81fab39519d69cb49d4c8180e71d1b8bb89aaf97",
}
# Temperaturgroesse der Transferfunktionen -> (Name im Modell, Quelldatei); beide CRU TS 4.00, Mittel 1961-1990
TEMPERATUREN = {"ann": ("T_ANN", "cru_tann_europe.nc"), "djf": ("T_DJF", "cru_winter_temp_europe.nc")}
N_LON, N_LAT, N_EBENEN = 720, 360, 283
# Karten, deren Vorkommen ganz in diesem Kasten liegen (Zellmitten lat_min, lat_max, lon_min, lon_max), decken nur
# die Levante ab: ausserhalb bedeutet 0 "nicht kartiert", nicht "fehlt"
LEVANTE = (28.5, 35.0, 33.5, 37.5)


@dataclass(frozen=True)
class Karten:
    """Eine Zeile je Landzelle mit Klima."""
    lat: np.ndarray
    lon: np.ndarray
    temp: np.ndarray  # T_ANN oder T_DJF 1961-1990 [Grad C], siehe lade
    pann: np.ndarray  # P_ANN 1961-1990 [mm]
    namen: np.ndarray  # (283,), Reihenfolge der Quelle; Namen sind nicht eindeutig
    vorkommen: np.ndarray  # (Zellen, 283) bool
    zellen_global: np.ndarray  # (283,) Vorkommen in der ganzen Karte, auch ausserhalb des Klimafensters
    teilkarte: np.ndarray  # (283,) bool, siehe LEVANTE

    def ebenen(self, name: str) -> np.ndarray:
        """Positionen aller Ebenen mit genau diesem Namen (Gross-/Kleinschreibung unterscheidet Karten)."""
        i = np.flatnonzero(self.namen == name)
        if not len(i):
            raise KeyError(f"keine Verbreitungskarte {name!r}")
        return i


def _sha256(pfad: Path) -> str:
    h = hashlib.sha256()
    with open(pfad, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def lies_rdata_karten(pfad: Path, form=(N_EBENEN, N_LAT, N_LON)) -> tuple[np.ndarray, list[str]]:
    """Liest ``dist`` und ``names`` aus taxa_distribution_ww.rdata ebenenweise (R-Serialisierung, XDR).

    Rueckgabe: (Ebene, lat, lon) als int8 mit -1 fuer NA, und die Namen."""
    n_e, n_lat, n_lon = form
    n = n_e * n_lat * n_lon
    kopf = struct.pack(">i", n)
    with gzip.open(pfad, "rb") as g:
        puffer = g.read(1 << 20)
        p = puffer.find(kopf)
        if p < 4 or puffer[p - 1] != 14:  # 14 = REALSXP
            raise ValueError(f"{pfad.name}: numerischer Block mit {n} Werten nicht gefunden")
        rest = puffer[p + 4:]
        groesse = n_lat * n_lon * 8
        karten = np.empty(form, np.int8)
        for k in range(n_e):
            while len(rest) < groesse:
                b = g.read(max(groesse - len(rest), 1 << 20))
                if not b:
                    raise ValueError(f"{pfad.name}: Datei endet in Ebene {k + 1}")
                rest += b
            a = np.frombuffer(rest[:groesse], ">f8").reshape(n_lat, n_lon)
            rest = rest[groesse:]
            fehlt = np.isnan(a)
            if not np.isin(a[~fehlt], (0, 1)).all():
                raise ValueError(f"{pfad.name}: Ebene {k + 1} ist nicht binaer")
            karten[k] = np.where(fehlt, -1, np.where(fehlt, 0, a))
        ende = rest + g.read()
    # Namen: STRSXP (16) der Laenge n_e, danach CHARSXP (9) mit Laenge und Bytes
    q = ende.find(struct.pack(">ii", 16, n_e))
    if q < 0:
        raise ValueError(f"{pfad.name}: Namensliste mit {n_e} Eintraegen nicht gefunden")
    q += 8
    namen = []
    for _ in range(n_e):
        flags, laenge = struct.unpack(">ii", ende[q:q + 8])
        if flags & 0xFF != 9 or laenge < 0:
            raise ValueError(f"{pfad.name}: Namensliste beschaedigt")
        namen.append(ende[q + 8:q + 8 + laenge].decode("latin1"))
        q += 8 + laenge
    return karten, namen


def _nc(pfad: Path, var: str):
    from scipy.io import netcdf_file

    with netcdf_file(str(pfad), mmap=False) as nc:
        x = nc.variables[var][:][0].astype(float)
        lat, lon = nc.variables["lat"][:].astype(float), nc.variables["lon"][:].astype(float)
        grenzen = nc.variables["time_bnds"][:][0].astype(float)
    x[np.abs(x) > 1e20] = np.nan
    return lat, lon, x, grenzen


def ist_teilkarte(vorkommen: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> bool:
    i, j = np.nonzero(vorkommen)
    return bool(len(i)) and lat[i].min() >= LEVANTE[0] and lat[i].max() <= LEVANTE[1] \
        and lon[j].min() >= LEVANTE[2] and lon[j].max() <= LEVANTE[3]


def einlesen(diss: str | Path, ziel: str | Path = KARTEN_DATEI) -> Path:
    ordner = Path(diss) / QUELLORDNER
    for name, soll in QUELLEN.items():
        if _sha256(ordner / name) != soll:
            raise ValueError(f"{name}: Pruefsumme weicht vom geprueften Stand ab")
    lat, lon, t, bt = _nc(ordner / "cru_tann_europe.nc", "tmp")
    lat_p, lon_p, p, bp = _nc(ordner / "cru_pann_europe.nc", "pre")
    lat_w, lon_w, w, bw = _nc(ordner / "cru_winter_temp_europe.nc", "tmp")
    # Tage seit 1.1.1900: 22295 = 15.1.1961, 33221 = 16.12.1990 (Monatsmitten)
    if not (all(np.array_equal(lat, x) for x in (lat_p, lat_w)) and all(np.array_equal(lon, x) for x in (lon_p, lon_w))
            and list(bt) == list(bp) == list(bw) == [22295.0, 33221.0]):
        raise ValueError("T- und P-Dateien passen nicht zusammen oder decken nicht 1961-1990 ab")
    karten, namen = lies_rdata_karten(ordner / "taxa_distribution_ww.rdata")
    glat, glon = -89.75 + 0.5 * np.arange(N_LAT), -179.75 + 0.5 * np.arange(N_LON)
    i, j = np.searchsorted(glat, lat), np.searchsorted(glon, lon)
    if not (np.allclose(glat[i], lat) and np.allclose(glon[j], lon)):
        raise ValueError("Klima- und Kartenraster passen nicht zusammen")
    fenster = karten[:, i][:, :, j]
    ok = np.isfinite(t) & np.isfinite(p) & np.isfinite(w) & (fenster[0] >= 0)
    if (fenster[:, ok] < 0).any():
        raise ValueError("Karten mit unterschiedlicher Landmaske")
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    ziel = Path(ziel)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ziel, lat=la[ok], lon=lo[ok], temp=t[ok], temp_djf=w[ok], pann=p[ok], namen=np.array(namen),
        vorkommen=np.packbits(fenster[:, ok].T == 1, axis=1),
        zellen_global=(karten == 1).sum(axis=(1, 2)),
        teilkarte=np.array([ist_teilkarte(k == 1, glat, glon) for k in karten]))
    return ziel


def lade(pfad: str | Path = KARTEN_DATEI, temperatur: str = "ann") -> Karten:
    """temperatur: "ann" (Jahresmittel) oder "djf" (Mittel Dezember-Februar) als ``temp``."""
    d = dict(np.load(pfad))
    djf = d.pop("temp_djf", None)
    if temperatur == "djf":
        if djf is None:
            raise ValueError(f"{pfad} enthaelt keine Wintertemperatur: kinneret-recon taxa-karten <Ordner diss> erneut ausfuehren")
        d["temp"] = djf
    elif temperatur != "ann":
        raise ValueError(f"unbekannte Temperaturgroesse {temperatur!r}, erlaubt: {', '.join(TEMPERATUREN)}")
    d["vorkommen"] = np.unpackbits(d["vorkommen"], axis=1, count=len(d["namen"])).astype(bool)
    return Karten(**d)
