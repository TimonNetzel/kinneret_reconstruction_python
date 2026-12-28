"""Vergleichsreihen als Klima-Referenzen (docs/plan_multiproxy.md, Abschnitt 2.3, Modell R2).

Jede Reihe (z. B. Soreq, Medstack, Baumpollenkurve) wird an gleichmaessigen Stuetzstellen verglichen, deren Abstand
(`schritt`) zu ihrer Aufloesung passt: Ihre Werte und die Altersstufen der Rekonstruktion werden je Stuetzstelle ueber
dasselbe Zeitfenster (Mitte +- schritt / 2) gemittelt. Eine grobe Reihe zaehlt so nur mit ihren wenigen echten Punkten.
Das Modell der Abweichungen (erklaerter Anteil rho, Autokorrelation phi) steht in cpp/kernel.hpp (Reference)."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Referenz

SPALTEN = ("alter_cal_BP", "d18O")


@dataclass(frozen=True)
class Reihe:
    """Vergleichsreihe an den Stuetzstellen; Altersstufen [von[i], bis[i]) der Rekonstruktion je Stuetzstelle."""

    ref: Referenz
    alter: np.ndarray
    wert: np.ndarray  # Mittel der Reihe je Stuetzstelle, Originaleinheit
    anzahl: np.ndarray  # Messwerte je Stuetzstelle
    von: np.ndarray
    bis: np.ndarray

    @property
    def y(self) -> np.ndarray:
        return (self.wert - self.wert.mean()) / self.wert.std()

    def core(self) -> dict:
        gap = np.concatenate([[1.0], np.round(np.diff(self.alter) / self.ref.schritt)])
        return dict(pann=self.ref.groesse == "P", sign=float(self.ref.vorzeichen), y=self.y, gap=gap, rho_a=self.ref.rho_a,
                    rho_b=self.ref.rho_b, **{"from": self.von, "to": self.bis})

    def mittel(self, x: np.ndarray) -> np.ndarray:
        """Rekonstruktion x (..., Altersstufen) an den Stuetzstellen."""
        return np.stack([x[..., a:b].mean(axis=-1) for a, b in zip(self.von, self.bis)], axis=-1)

    def korrelation(self, x: np.ndarray) -> np.ndarray:
        """Korrelation mit der Rekonstruktion x (..., Altersstufen); positiv = erwartete Richtung."""
        z = self.mittel(x)
        z = z - z.mean(axis=-1, keepdims=True)
        return self.ref.vorzeichen * (z @ self.y) / np.sqrt((z**2).sum(axis=-1) * (self.y**2).sum())


def datei_hash(pfad: str | Path) -> str:
    """Pruefsumme des Textinhalts, unabhaengig von den Zeilenenden des Checkouts."""
    return hashlib.sha256(Path(pfad).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def lies_reihe(pfad: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with open(pfad, encoding="utf-8", newline="") as f:
        zeilen = list(csv.DictReader(z for z in f if not z.startswith("#")))
    if not zeilen or tuple(zeilen[0]) != SPALTEN:
        raise ValueError(f"{pfad}: erwartet werden die Spalten {', '.join(SPALTEN)}")
    return tuple(np.array([float(z[k]) for z in zeilen]) for k in SPALTEN)


def baue_reihe(ref: Referenz, alter: np.ndarray, ap: np.ndarray, root: Path | None = None) -> Reihe:
    """alter: Altersstufen der Rekonstruktion (aufsteigend), ap: Baumpollenkurve je Altersstufe."""
    if ref.datei:
        pfad = Path(root or ".") / ref.datei
        if ref.sha256 and datei_hash(pfad) != ref.sha256:
            raise ValueError(f"Referenz {ref.name}: {ref.datei} hat nicht die erwartete Pruefsumme")
        t, v = lies_reihe(pfad)
        t = t + ref.versatz
    else:
        t, v = alter, ap
    if np.any(np.diff(alter) <= 0):
        raise ValueError("die Altersstufen muessen aufsteigen")
    zeilen = []
    for mitte in np.arange(ref.von, ref.bis + 1e-9, ref.schritt):
        lo, hi = mitte - ref.schritt / 2, mitte + ref.schritt / 2
        a, b = np.searchsorted(alter, [max(lo, ref.von), min(hi, np.nextafter(ref.bis, np.inf))])
        m = (t >= lo) & (t < hi)
        if not ref.datei:
            m &= (t >= ref.von) & (t <= ref.bis)
        if b > a and m.any():
            zeilen.append((mitte, v[m].mean(), m.sum(), a, b))
    if len(zeilen) < 5:
        raise ValueError(f"Referenz {ref.name}: weniger als 5 gemeinsame Stuetzstellen mit der Rekonstruktion")
    mitte, wert, n, a, b = (np.array(x) for x in zip(*zeilen))
    if not wert.std() > 0:
        raise ValueError(f"Referenz {ref.name}: die Reihe ist konstant")
    return Reihe(ref, mitte, wert, n, a.astype(np.int64), b.astype(np.int64))


def baue_reihen(refs, alter, ap, root: Path | None = None) -> tuple[Reihe, ...]:
    return tuple(baue_reihe(r, np.asarray(alter, float), ap, root) for r in refs)


def zufallsreihe(z: np.ndarray, gap: np.ndarray, vorzeichen: float, rho: float, phi: float, rng) -> np.ndarray:
    """Kuenstliche Reihe aus dem Modell R2 (Lage 0, Skala 1) zur Rekonstruktion z an den Stuetzstellen."""
    z = (z - z.mean()) / z.std()
    e = np.empty(len(z))
    e[0] = rng.normal()
    for i in range(1, len(z)):
        f = phi ** gap[i]
        e[i] = f * e[i - 1] + np.sqrt(1 - f * f) * rng.normal()
    return vorzeichen * np.sqrt(rho) * z + np.sqrt(1 - rho) * e
