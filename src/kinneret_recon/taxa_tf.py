"""Transferfunktionen je Pollentyp: Pr(Pollentyp kommt vor | T_ANN, P_ANN), docs/taxa_transferfunktionen.md.

Trainiert wird auf den Verbreitungskarten der Dissertation (taxa_karten.py). Ein Pollentyp ist die Vereinigung der
Karten, die ihm die Zuordnung (``data/taxa/zuordnung_<standort>.toml``) gibt. Zwei Verfahren stehen zur Wahl:

* ``glm``: logistische Regression mit quadratischen Termen (als Nische mit einem Maximum erzwungen),
* ``nnet``: Netz mit einer verborgenen Schicht (6 Knoten, Gewichtsabnahme 0,015 wie in all_trafo.R).

Beide bekommen kuenstliche Absenzen in Klimaten, die im Fenster nicht vorkommen (wie all_trafo.R), aber kein SMOTE:
SMOTE verschlechtert die Wahrscheinlichkeiten (docs/thesis_research/smote_nnet_2026_10_30). Bewertet wird nur auf
echten Zellen, raeumlich getrennt nach 10-Grad-Bloecken mit 100 km Abstand zum Training.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .taxa_karten import Karten

MODELL_DATEI = Path("data/taxa/transferfunktionen.npz")
VERFAHREN = ("glm", "nnet")
N_FOLDS, BLOCK_GRAD, PUFFER_KM = 5, 10.0, 100.0
MIN_POS_JE_FOLD, MIN_FOLDS = 5, 3  # darunter ist die raeumliche Pruefung nicht aussagekraeftig
N_HIDDEN, DECAY, N_STARTS = 6, 0.015, 2
RASTER_T = np.linspace(-15.0, 35.0, 101)  # Klimaraster der Transferfunktionen
RASTER_P = np.linspace(5.0, 2505.0, 101)
_EPS = 1e-12


# --------------------------------------------------------------------------- Zuordnung

@dataclass(frozen=True)
class Pollentyp:
    name: str
    karten: tuple[str, ...]
    alternativen: tuple[tuple[str, ...], ...] = ()  # nur zum Vergleich bewertet
    begruendung: str = ""
    bestaetigt: bool = False  # vom Autor fachlich bestaetigt


def lade_zuordnung(pfad: str | Path) -> list[Pollentyp]:
    with open(pfad, "rb") as f:
        d = tomllib.load(f)
    out = [Pollentyp(t["name"], tuple(t.get("karten", ())), tuple(map(tuple, t.get("alternativen", ()))),
                     t.get("begruendung", ""), t.get("bestaetigt", False))
           for t in d["pollentyp"]]
    if len({t.name for t in out}) != len(out):
        raise ValueError(f"{pfad}: Pollentyp doppelt")
    return out


# --------------------------------------------------------------------------- Merkmale und kuenstliche Absenzen

@dataclass(frozen=True)
class Normierung:
    t_mitte: float
    t_sd: float
    p_mitte: float  # fuer sqrt(P)
    p_sd: float

    @classmethod
    def aus(cls, temp, pann) -> "Normierung":
        w = np.sqrt(pann)
        return cls(float(temp.mean()), float(temp.std()), float(w.mean()), float(w.std()))

    def __call__(self, temp, pann) -> np.ndarray:
        return np.stack([(temp - self.t_mitte) / self.t_sd, (np.sqrt(pann) - self.p_mitte) / self.p_sd], axis=-1)


def kuenstliche_absenzen(temp, pann, n: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Mitten aller leeren Klassen eines n x n-Rasters aus T und sqrt(P), etwas ueber die Daten hinaus."""
    w = np.sqrt(pann)
    rt, rw = np.ptp(temp) * 0.1, np.ptp(w) * 0.1
    et = np.linspace(temp.min() - rt, temp.max() + rt, n + 1)
    ew = np.linspace(max(w.min() - rw, 0.0), w.max() + rw, n + 1)
    i, j = np.nonzero(np.histogram2d(temp, w, [et, ew])[0] == 0)
    return (et[i] + et[i + 1]) / 2, ((ew[j] + ew[j + 1]) / 2) ** 2


# --------------------------------------------------------------------------- Verfahren

def _nll(eta, y, w):
    return float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta))), w * (expit(eta) - y)


def _quadratisch(z):
    a, b = z[..., 0], z[..., 1]
    return np.stack([np.ones_like(a), a, b, a * a, b * b, a * b], axis=-1)


def _glm_koeffizienten(q):
    """Freie Parameter -> Koeffizienten; die quadratische Form ist damit immer negativ definit (Nische mit Maximum)."""
    b3, b4, r = -np.exp(q[3]), -np.exp(q[4]), 0.99 * np.tanh(q[5])
    return np.array([q[0], q[1], q[2], b3, b4, 2 * r * np.sqrt(b3 * b4)])


def _fit_glm(z, y, w):
    x = _quadratisch(z)
    ridge = 1e-3 * np.r_[0.0, np.ones(5)]

    def ziel(q):
        b = _glm_koeffizienten(q)
        f, r = _nll(x @ b, y, w)
        g = x.T @ r + 2 * ridge * b
        dr = 2 * 0.99 * (1 - np.tanh(q[5]) ** 2) * np.sqrt(b[3] * b[4])
        return f + ridge @ b**2, np.array([g[0], g[1], g[2], g[3] * b[3] + g[5] * b[5] / 2,
                                           g[4] * b[4] + g[5] * b[5] / 2, g[5] * dr])

    grenzen = [(None, None)] * 3 + [(-7.0, 7.0)] * 2 + [(-5.0, 5.0)]
    m = minimize(ziel, np.zeros(6), jac=True, method="L-BFGS-B", bounds=grenzen, options=dict(maxiter=2000))
    return _glm_koeffizienten(m.x)


def _netz(theta, z):
    k = N_HIDDEN
    v, c, u, d = theta[:2 * k].reshape(2, k), theta[2 * k:3 * k], theta[3 * k:4 * k], theta[4 * k]
    h = expit(z @ v + c)
    return h @ u + d, h, u


def _fit_nnet(z, y, w):
    k = N_HIDDEN

    def ziel(theta):
        eta, h, u = _netz(theta, z)
        f, r = _nll(eta, y, w)
        g = (r[:, None] * u) * h * (1 - h)
        grad = np.concatenate([(z.T @ g).ravel(), g.sum(0), h.T @ r, [r.sum()]])
        return f + DECAY * theta @ theta, grad + 2 * DECAY * theta

    beste = None
    for start in range(N_STARTS):
        rng = np.random.default_rng([2023, start])
        m = minimize(ziel, rng.uniform(-0.7, 0.7, 4 * k + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=400))
        if beste is None or m.fun < beste.fun:
            beste = m
    return beste.x


def fit(verfahren: str, z, y, w) -> np.ndarray:
    return {"glm": _fit_glm, "nnet": _fit_nnet}[verfahren](z, y.astype(float), w)


def logit(verfahren: str, parameter: np.ndarray, z: np.ndarray) -> np.ndarray:
    if verfahren == "glm":
        return _quadratisch(z) @ parameter
    form = z.shape[:-1]
    return _netz(parameter, z.reshape(-1, 2))[0].reshape(form)


# --------------------------------------------------------------------------- Raeumliche Pruefung

def _xyz(lat, lon):
    a, o = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)], -1)


def raeumliche_folds(lat, lon, seed: int = 2023) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fold je Zelle (ganze 10-Grad-Bloecke) und je Fold die Trainingszellen mit > PUFFER_KM Abstand zum Test."""
    from scipy.spatial import cKDTree

    b = np.floor(lat / BLOCK_GRAD).astype(int) * 1000 + np.floor(lon / BLOCK_GRAD).astype(int)
    bloecke, idx = np.unique(b, return_inverse=True)
    fold = np.random.default_rng(seed).permutation(len(bloecke))[idx] % N_FOLDS
    sehne = 2 * np.sin(PUFFER_KM / 6371.0 / 2)
    xyz = _xyz(lat, lon)
    training = []
    for k in range(N_FOLDS):
        d, _ = cKDTree(xyz[fold == k]).query(xyz, distance_upper_bound=sehne)
        training.append(np.flatnonzero((fold != k) & ~np.isfinite(d)))
    return fold, training


def auc(y, eta) -> float:
    from scipy.stats import rankdata

    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((rankdata(eta)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


@dataclass
class Trainingsdaten:
    karten: Karten
    z: np.ndarray
    flaeche: np.ndarray  # Flaechengewicht je Zelle, Mittel 1
    fold: np.ndarray
    training: list[np.ndarray]
    norm: Normierung = field(repr=False)

    @classmethod
    def aus(cls, k: Karten) -> "Trainingsdaten":
        norm = Normierung.aus(k.temp, k.pann)
        w = np.cos(np.radians(k.lat))
        fold, training = raeumliche_folds(k.lat, k.lon)
        return cls(k, norm(k.temp, k.pann), w / w.mean(), fold, training, norm)

    def maske(self, namen) -> np.ndarray:
        spalten = np.concatenate([self.karten.ebenen(n) for n in namen])
        return self.karten.vorkommen[:, spalten].any(axis=1)

    def anpassen(self, verfahren, y, zellen=None) -> np.ndarray:
        """Anpassung auf den Zellen (None: alle); die kuenstlichen Absenzen stammen nur aus deren Klima."""
        i = np.arange(len(y)) if zellen is None else zellen
        at, ap = kuenstliche_absenzen(self.karten.temp[i], self.karten.pann[i])
        z = np.concatenate([self.z[i], self.norm(at, ap)])
        return fit(verfahren, z, np.r_[y[i], np.zeros(len(at), bool)], np.r_[self.flaeche[i], np.ones(len(at))])


def pruefbar(y, fold) -> bool:
    return sum(int(y[fold == k].sum()) >= MIN_POS_JE_FOLD for k in range(N_FOLDS)) >= MIN_FOLDS


def bewerten(td: Trainingsdaten, verfahren: str, y: np.ndarray) -> dict[str, float]:
    """Guetemasse der raeumlich getrennten Vorhersage. ``bss``/``lss``: Verbesserung von Brier-Score bzw. log-loss
    gegenueber der Haeufigkeit im Training (0: kein Gewinn, 1: perfekt)."""
    eta, basis = np.empty(len(y)), np.empty(len(y))
    for k in range(N_FOLDS):
        tr, te = td.training[k], td.fold == k
        if y[tr].any():
            eta[te] = logit(verfahren, td.anpassen(verfahren, y, tr), td.z[te])
        else:
            eta[te] = -30.0
        basis[te] = np.clip(np.average(y[tr], weights=td.flaeche[tr]), 1e-6, 1 - 1e-6)
    p, w = expit(eta), td.flaeche / td.flaeche.sum()
    ll = lambda q: float(-np.sum(w * np.log(np.clip(np.where(y, q, 1 - q), _EPS, 1))))
    br = lambda q: float(np.sum(w * (q - y) ** 2))
    return dict(auc=auc(y, eta), brier=br(p), bss=1 - br(p) / br(basis), logloss=ll(p), lss=1 - ll(p) / ll(basis))


# --------------------------------------------------------------------------- Kennzahlen auf dem Klimaraster

def raster(verfahren: str, parameter, norm: Normierung, temp=RASTER_T, pann=RASTER_P) -> np.ndarray:
    """log Pr(kommt vor | T, P) auf dem Klimaraster, Form (P, T)."""
    tt, pp = np.meshgrid(temp, pann)
    return -np.logaddexp(0.0, -logit(verfahren, parameter, norm(tt, pp)))


def quantile(log_l: np.ndarray, probs=(0.05, 0.5, 0.95), temp=RASTER_T, pann=RASTER_P) -> np.ndarray:
    """Quantile der Randverteilungen von Pr(T, P | kommt vor) bei gleichverteiltem Prior: (2, len(probs))."""
    l = np.exp(log_l)
    out = []
    for x, rand in ((temp, l.sum(0)), (pann, l.sum(1))):
        c = np.cumsum(rand) / rand.sum()
        out.append([x[min(np.searchsorted(c, q), len(x) - 1)] for q in probs])
    return np.array(out)


# --------------------------------------------------------------------------- Gesamtlauf

_TD: Trainingsdaten | None = None


def _start(pfad) -> None:
    global _TD
    from .taxa_karten import lade

    _TD = Trainingsdaten.aus(lade(pfad))


def _aufgabe(a) -> dict:
    name, karten, variante, verfahren = a
    td = _TD
    y = td.maske(karten)
    par = td.anpassen(verfahren, y)
    q = quantile(raster(verfahren, par, td.norm))
    d = dict(pollentyp=name, karten=" + ".join(karten), variante=variante, verfahren=verfahren, zellen=int(y.sum()))
    d.update(bewerten(td, verfahren, y))
    for v, (lo, mi, hi) in zip(("T", "P"), q):
        d.update({f"{v}_05": lo, f"{v}_50": mi, f"{v}_95": hi})
    d["_parameter"] = par
    return d


def status(td: Trainingsdaten, karten) -> str:
    """ok, oder warum es keine Funktion gibt."""
    if not karten:
        return "keine Karte"
    spalten = np.concatenate([td.karten.ebenen(n) for n in karten])
    if td.karten.teilkarte[spalten].all():
        return "nur Levante-Teilkarte"
    return "ok" if pruefbar(td.maske(karten), td.fold) else "zu wenige Zellen"


def brauchbar(d: dict) -> bool:
    """Raeumlich getrennt besser als die blosse Haeufigkeit, in beiden Guetemassen."""
    return d["bss"] > 0 and d["lss"] > 0


def rechne(karten_datei, typen: list[Pollentyp], verfahren=VERFAHREN, jobs: int = 4, log=print):
    """Bewertet alle Pollentypen (und ihre Alternativen) mit allen Verfahren. Rueckgabe: (Trainingsdaten, Zeilen,
    Status je Pollentyp)."""
    from concurrent.futures import ProcessPoolExecutor

    _start(karten_datei)
    zustand = {t.name: status(_TD, t.karten) for t in typen}
    aufgaben = [(t.name, k, i, v) for t in typen for i, k in enumerate((t.karten, *t.alternativen))
                if status(_TD, k) == "ok" for v in verfahren]
    log(f"{len(aufgaben)} Anpassungen mit raeumlicher Pruefung ({jobs} Prozesse)")
    if jobs == 1:
        return _TD, [_aufgabe(a) for a in aufgaben], zustand
    with ProcessPoolExecutor(jobs, initializer=_start, initargs=(karten_datei,)) as ex:
        return _TD, list(ex.map(_aufgabe, aufgaben)), zustand


def speichere(pfad: str | Path, td: Trainingsdaten, zeilen: list[dict], verfahren: str) -> None:
    """Transferfunktionen der Hauptzuordnung (variante 0) eines Verfahrens: log L auf dem Klimaraster + Parameter."""
    from .taxa_karten import QUELLEN

    z = [d for d in zeilen if d["variante"] == 0 and d["verfahren"] == verfahren]
    n = td.norm
    np.savez_compressed(
        pfad, pollentyp=np.array([d["pollentyp"] for d in z]), karten=np.array([d["karten"] for d in z]),
        brauchbar=np.array([brauchbar(d) for d in z]), verfahren=np.array(verfahren), parameter=np.stack([d["_parameter"] for d in z]),
        normierung=np.array([n.t_mitte, n.t_sd, n.p_mitte, n.p_sd]), temp=RASTER_T, pann=RASTER_P,
        log_l=np.stack([raster(verfahren, d["_parameter"], n) for d in z]).astype(np.float32),
        klima=np.array("T_ANN [Grad C], P_ANN [mm/a], CRU 1961-1990"),
        quellen=np.array([f"{k} sha256={v}" for k, v in QUELLEN.items()]))
