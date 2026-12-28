"""Vorkommen aus GBIF je 0,5-Grad-Zelle, aus den oeffentlichen Kartenkacheln (kein Konto noetig).

``laden`` schreibt ``_local_data/gbif_karten.npz`` mit der Zahl der Funde je Zelle. Die Datei wird nicht eingecheckt:
Viele Funde stehen unter CC BY-NC. Fuer eine Veroeffentlichung ist ein GBIF-Download mit DOI noetig; die Zahlen
aendern sich ausserdem mit jedem GBIF-Stand (Abrufdatum in der Datei).

``als_karten`` macht daraus Trainingsdaten: vorhanden = mindestens ein Fund; fehlend = kein Fund, obwohl die Zelle
mindestens MIN_AUFWAND Gefaesspflanzenfunde hat. Schlechter erfasste Zellen werden nicht benutzt.
"""

from __future__ import annotations

import gzip
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np

from .taxa_karten import N_LAT, N_LON, Karten

GBIF_DATEI = Path("_local_data/gbif_karten.npz")
AUFWAND = "Tracheophyta"
MIN_AUFWAND = 20
ARTEN = {  # Name -> GBIF-Schluessel (Backbone)
    AUFWAND: 7707728,
    "Sarcopoterium spinosum": 3001879,
    "Quercus ithaburensis": 2878323,
    "Artemisia herba-alba": 3120848,
    "Artemisia sieberi": 3121020,
    "Haloxylon": 6035751,
    "Anabasis": 3231853,
    "Noaea mucronata": 6035828,
    "Atriplex halimus": 3083718,
}
URL = "https://api.gbif.org/v2/map/occurrence/density/{z}/{x}/{y}.mvt?srs=EPSG:4326&taxonKey={key}"
ZOOM, GRAD = 2, 45.0  # Kachelbreite in Grad; 512 Pixel je Kachel, also 0,09 Grad
KACHELN = [(x, y) for x in (3, 4, 5) for y in (0, 1)]  # 45 W-90 O, 0-90 N


def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 127) << s
        s += 7
        if c < 128:
            return r, i


def _felder(b: bytes):
    """Felder einer Protobuf-Nachricht: (Nummer, Wert)."""
    i = 0
    while i < len(b):
        t, i = _varint(b, i)
        art = t & 7
        if art == 0:
            v, i = _varint(b, i)
        else:
            if art == 2:
                n, i = _varint(b, i)
            elif art in (1, 5):
                n = 8 if art == 1 else 4
            else:
                raise ValueError(f"unerwarteter Protobuf-Typ {art}")
            v = b[i:i + n]
            i += n
        yield t >> 3, v


def _zahlen(b: bytes) -> list[int]:
    out, i = [], 0
    while i < len(b):
        v, i = _varint(b, i)
        out.append(v)
    return out


def lies_kachel(b: bytes) -> list[tuple[float, float, int]]:
    """Punkte (x, y als Anteil der Kachel, Anzahl) der Ebene ``occurrence``; der Rand (Puffer) wird weggelassen."""
    punkte = []
    for nr, ebene in _felder(b):
        if nr != 3:
            continue
        f = list(_felder(ebene))
        if next(v for k, v in f if k == 1) != b"occurrence":
            continue
        breite = next((v for k, v in f if k == 5), 4096)
        schluessel = [v for k, v in f if k == 3]
        werte = [next(_felder(v))[1] for k, v in f if k == 4]
        for k, v in f:
            if k != 2:
                continue
            m = dict(_felder(v))
            tags = _zahlen(m[2])
            n = {schluessel[a]: werte[w] for a, w in zip(tags[::2], tags[1::2])}.get(b"total")
            g = _zahlen(m[4])
            x, y = ((z >> 1) ^ -(z & 1) for z in g[1:3])
            if n and 0 <= x < breite and 0 <= y < breite:
                punkte.append(((x + 0.5) / breite, (y + 0.5) / breite, int(n)))
    return punkte


def _holen(url: str) -> bytes:
    for versuch in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                b = r.read()
            return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(3 * (versuch + 1))
    raise RuntimeError("GBIF lehnt zu viele Anfragen ab, bitte spaeter wiederholen")


def karte(key: int) -> np.ndarray:
    """Funde je 0,5-Grad-Zelle (lat, lon), nur im Bereich der KACHELN."""
    g = np.zeros((N_LAT, N_LON), np.int64)
    for x, y in KACHELN:
        for px, py, n in lies_kachel(_holen(URL.format(z=ZOOM, x=x, y=y, key=key))):
            lon, lat = -180 + GRAD * (x + px), 90 - GRAD * (y + py)
            g[int((lat + 90) * 2), int((lon + 180) * 2)] += n
        time.sleep(0.2)
    return g


def laden(ziel: str | Path = GBIF_DATEI, log=print) -> Path:
    funde = []
    for name, key in ARTEN.items():
        funde.append(karte(key))
        log(f"  {name}: {funde[-1].sum()} Funde in {(funde[-1] > 0).sum()} Zellen")
    ziel = Path(ziel)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ziel, namen=np.array(list(ARTEN)), funde=np.stack(funde),
                        abruf=np.array(time.strftime("%Y-%m-%d")))
    return ziel


def als_karten(k: Karten, namen, funde, min_aufwand: int = MIN_AUFWAND) -> Karten:
    """Trainingsdaten auf den ausreichend erfassten Klimazellen von k."""
    namen = list(namen)
    i, j = np.floor((k.lat + 90) * 2).astype(int), np.floor((k.lon + 180) * 2).astype(int)
    n = funde[:, i, j].T
    ok = n[:, namen.index(AUFWAND)] >= min_aufwand
    s = [a for a, x in enumerate(namen) if x != AUFWAND]
    return replace(k, lat=k.lat[ok], lon=k.lon[ok], temp=k.temp[ok], pann=k.pann[ok],
                   namen=np.array([namen[a] for a in s]), vorkommen=n[ok][:, s] > 0,
                   zellen_global=(funde[s] > 0).sum(axis=(1, 2)), teilkarte=np.zeros(len(s), bool))
