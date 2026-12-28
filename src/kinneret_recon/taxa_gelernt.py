"""Taxon-Modell mit gelerntem Vorwissen (docs/taxa_gelernt.md, Gl. 3 bis 5).

``lerne``: Klimawerte c, Gewichte w und Ortsabweichung Sigma aus modernen Pollenproben, den Verbreitungskarten und dem
Dirichlet-Prior (Gl. 4; Sampler NUTS in cpp/gelernt.hpp).

``laufe``: Rekonstruktion eines Kerns mit diesem Vorwissen (Gl. 5), exakt in zwei Stufen (Lunn et al. 2013,
doi:10.1111/rssc.12007): Die Stichproben aus Gl. 4 sind die Vorschlaege eines unabhaengigen Metropolis-Hastings-Laufs, in dessen
Annahmewahrscheinlichkeit nur noch die Terme des Kerns stehen. Die Ortsabweichung b und die Parameter der Vergleichsreihen
sind darin numerisch integriert und werden danach aus ihrer bedingten Verteilung gezogen. b verschiebt nur das Niveau; die
Vergleichsreihen und die Baumpollenkurve sehen nur den Verlauf und haengen deshalb nicht von b ab."""

from __future__ import annotations

import dataclasses
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta, gamma

from . import _core
from .taxa_modell import TaxaTf

ZELLE_GRAD = 0.5


@dataclass(frozen=True)
class Lernconfig:
    """Voreinstellung = Hauptmodell der Festlegung vom 28.12.2026 (docs/taxa_gelernt.md)."""

    staerke_karten: float = 1.0  # lambda: L_k^lambda
    tf_bound_probs: tuple[float, float] = (0.05, 0.95)  # Kasten der Klimawerte; (0, 1) = ganzes Raster
    alpha: float | None = None  # feste Konzentration des Dirichlet-Priors; None: log(alpha) ~ N(log median, log_sd^2)
    alpha_prior_median: float = 1.0
    alpha_prior_log_sd: float = 1.0
    sd_t: float = 5.0  # Halbnormal-Prior der Ortsabweichung [Grad C], [mm]
    sd_p: float = 500.0
    n_chains: int = 4
    n_warm: int = 1000
    n_keep: int = 1000
    seed: int = 2023
    ziel: float = 0.8  # Akzeptanz, auf die die Schrittweite eingestellt wird
    tiefe: int = 10


@dataclass
class Gelernt:
    """Stichproben aus Gl. 4, Form (Kette, Stichprobe, ...)."""

    namen: tuple[str, ...]
    w: np.ndarray  # (C, n, K)
    c: np.ndarray  # (C, n, K, 2): T, P
    s: np.ndarray  # (C, n, 4): s_T, s_P, Korrelation, alpha
    log_dichte: np.ndarray  # (C, n)
    lo: np.ndarray  # (K, 2) Kasten
    hi: np.ndarray
    meta: dict = field(default_factory=dict)

    def auswahl(self, namen) -> tuple[np.ndarray, np.ndarray]:
        """(w, c) fuer diese Pollentypen; Gewichte auf Summe 1 (Teilauswahl einer Dirichlet-Verteilung)."""
        fehlt = [n for n in namen if n not in self.namen]
        if fehlt:
            raise ValueError(f"kein gelerntes Vorwissen fuer {fehlt}")
        i = [self.namen.index(n) for n in namen]
        w = self.w[:, :, i]
        return w / w.sum(axis=2, keepdims=True), self.c[:, :, i]

    def ortsabweichung(self, rng) -> np.ndarray:
        """b ~ N(0, Sigma) je Stichprobe, (C, n, 2)."""
        e = rng.standard_normal(self.s.shape[:2] + (2,))
        st, sp, r = self.s[..., 0], self.s[..., 1], self.s[..., 2]
        return np.stack([st * e[..., 0], sp * (r * e[..., 0] + np.sqrt(1 - r**2) * e[..., 1])], axis=-1)

    def schaetze(self, namen, anteile) -> np.ndarray:
        """x = Summe(p c) einer Probe je Stichprobe, (C, n, 2), ohne Ortsabweichung."""
        w, c = self.auswahl(namen)
        g = w * np.asarray(anteile, float)
        return np.einsum("snk,snkd->snd", g, c) / g.sum(axis=2, keepdims=True)

    def diagnose(self) -> list[dict]:
        from .diagnostics import ess_bulk, ess_tail, rhat

        gr = {"log_dichte": self.log_dichte, "s_T": self.s[..., 0], "s_P": self.s[..., 1], "r": self.s[..., 2]}
        if np.ptp(self.s[..., 3]) > 0:
            gr["alpha"] = self.s[..., 3]
        for k, n in enumerate(self.namen):
            gr |= {f"w[{n}]": self.w[..., k], f"T[{n}]": self.c[..., k, 0], f"P[{n}]": self.c[..., k, 1]}
        return [dict(parameter=n, mean=float(x.mean()), sd=float(x.std()), rhat=rhat(x), ess_bulk=ess_bulk(x), ess_tail=ess_tail(x))
                for n, x in gr.items()]

    def speichere(self, pfad: str | Path) -> None:
        np.savez_compressed(pfad, namen=np.array(self.namen), w=self.w, c=self.c, s=self.s, log_dichte=self.log_dichte, lo=self.lo,
                            hi=self.hi, meta=json.dumps(self.meta))

    @classmethod
    def lade(cls, pfad: str | Path) -> "Gelernt":
        with np.load(pfad) as d:
            kw = {k: d[k] for k in d.files}
        return cls(**{**kw, "namen": tuple(str(n) for n in kw["namen"]), "meta": json.loads(str(kw["meta"]))})


# ---------------------------------------------------------------------------------------------------------------------
# Gl. 4: Lernen aus modernen Proben

def lade_gelernt(cfg, tf: TaxaTf, root: Path | None = None) -> Gelernt:
    """Gelerntes Vorwissen eines Laufs; muss mit denselben Transferfunktionen und fuer alle Taxa des Laufs gelernt sein."""
    from .taxa_modell import tf_hash

    root = Path(root or Path.cwd())
    pfad = root / cfg.taxa_gelernt
    if cfg.taxa_gelernt_sha256 and tf_hash(pfad) != cfg.taxa_gelernt_sha256:
        raise ValueError(f"{pfad}: Pruefsumme weicht von sampler.taxa_gelernt_sha256 ab")
    g = Gelernt.lade(pfad)
    if g.meta.get("taxa_tf_sha256") != tf_hash(root / cfg.taxa_tf):
        raise ValueError(f"{pfad} wurde mit anderen Transferfunktionen gelernt als {cfg.taxa_tf}")
    g.auswahl(tf.namen)  # Fehler, wenn ein Taxon fehlt
    return g


def zellgewichte(ort: np.ndarray) -> np.ndarray:
    """g_i = 1 / Zahl der Proben in derselben 0,5-Grad-Zelle; ort (n, 2): Breite, Laenge."""
    _, i, n = np.unique(np.floor(np.asarray(ort) / ZELLE_GRAD), axis=0, return_inverse=True, return_counts=True)
    return 1.0 / n[i.ravel()]


def kasten(tf: TaxaTf, probs) -> tuple[np.ndarray, np.ndarray]:
    """Grenzen der Klimawerte (K, 2) aus den Quantilen der Transferfunktionen, wie im bisherigen Taxon-Modell (model.py)."""
    from .model import weighted_quantiles

    q = np.array([[weighted_quantiles(x, np.exp(l).sum(axis=a), np.array(probs)) for x, a in ((tf.temp, 0), (tf.pann, 1))] for l in tf.log_l])
    return q[:, :, 0], q[:, :, 1]


def lernmodell(tf: TaxaTf, anteile: np.ndarray, klima: np.ndarray, g: np.ndarray, cfg: Lernconfig) -> dict:
    """Modellbeschreibung fuer den C++-Kern; anteile (n, K) in der Reihenfolge von tf.namen, klima (n, 2)."""
    anteile, klima, g = (np.asarray(x, float) for x in (anteile, klima, g))
    if anteile.shape != (len(g), len(tf.namen)) or klima.shape != (len(g), 2):
        raise ValueError("Anteile, Klima und Gewichte der Lernproben passen nicht zusammen")
    if not (np.isfinite(anteile).all() and np.isfinite(klima).all() and (anteile >= 0).all()):
        raise ValueError("Lernproben mit fehlenden oder negativen Werten")
    lo, hi = kasten(tf, cfg.tf_bound_probs)
    da = anteile > 0  # Proben mit aehnlicher Typenliste nebeneinander: weniger Rechenaufwand, gleiche Zielverteilung
    i = np.lexsort(da[:, np.argsort(-da.mean(axis=0), kind="stable")].T)
    anteile, klima, g = anteile[i], klima[i], g[i]
    zeile, spalte = np.nonzero(anteile)
    return dict(start=np.searchsorted(zeile, np.arange(len(g) + 1)).astype(np.int64), spalte=spalte.astype(np.int64),
                anteil=anteile[zeile, spalte], klima=klima, g=g, lo=lo, hi=hi, alpha=float(cfg.alpha or 0.0),
                alpha_mu=float(np.log(cfg.alpha_prior_median)), alpha_sd=cfg.alpha_prior_log_sd, sd_t=cfg.sd_t, sd_p=cfg.sd_p,
                **{"lambda": float(cfg.staerke_karten)}, **tf.core_model())


def lerne(tf: TaxaTf, anteile: np.ndarray, klima: np.ndarray, g: np.ndarray, cfg: Lernconfig = Lernconfig(), n_threads: int = 0) -> Gelernt:
    """Stichproben aus Gl. 4. Proben ohne einen der Pollentypen fallen weg."""
    from .sampler import _cpu_count

    da = np.asarray(anteile).sum(axis=1) > 0
    m = lernmodell(tf, anteile[da], klima[da], g[da], cfg)
    ss = np.random.SeedSequence(cfg.seed).spawn(cfg.n_chains + 1)
    rng, K = np.random.default_rng(ss[0]), len(tf.namen)
    start = [np.concatenate([rng.uniform(-1.5, 1.5, 2 * K), rng.normal(0, 0.5, K), np.log(rng.uniform((1, 150), (8, 800))), rng.uniform(-0.3, 0.3, 1),
                             rng.normal(0, 0.5, 0 if cfg.alpha else 1)]) for _ in range(cfg.n_chains)]
    kette = lambda i: _core.lern_kette(m, start[i], cfg.n_warm, cfg.n_keep, int(ss[i + 1].generate_state(1, np.uint64)[0]), cfg.ziel, cfg.tiefe)
    with ThreadPoolExecutor(n_threads or min(cfg.n_chains, _cpu_count())) as ex:
        r = list(ex.map(kette, range(cfg.n_chains)))
    st = lambda k: np.stack([x[k] for x in r])
    meta = dict(config=dataclasses.asdict(cfg), proben=int(da.sum()), zellen=float(g[da].sum()),
                **{k: [x[k] for x in r] for k in ("divergent", "max_tiefe", "gradienten", "schritt", "akzeptanz")})
    return Gelernt(tuple(tf.namen), st("w"), st("c"), st("s"), st("log_dichte"), m["lo"], m["hi"], meta)


def moderne_proben(epd_namen: list, empd2: str | Path, karten: str | Path, temperatur: str = "ann") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EMPD2: Lage (n, 2), Klima (n, 2) und Anteile je Pollentyp an der Landpollensumme. epd_namen: je Typ die Namen in EMPD2."""
    from . import pollenproben, taxa_karten

    d, _ = pollenproben.lies(empd2, taxa_karten.lade(karten, temperatur))
    namen = [str(n) for n in d.namen]
    a = np.column_stack([d.vorkommen[:, [i for i, n in enumerate(namen) if n in e]].sum(axis=1) for e in epd_namen])
    return np.column_stack([d.lat, d.lon]), np.column_stack([d.temp, d.pann]), a


# ---------------------------------------------------------------------------------------------------------------------
# Gl. 5: Rekonstruktion eines Kerns

def anker_term(x0: np.ndarray, s: np.ndarray, setup, rng, n_p: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Klimaanker mit integrierter Ortsabweichung: log Int N(T; mu, sd) Gamma(P) N((T, P) | x0, Sigma) dT dP je Stichprobe und eine
    Ziehung des heutigen Klimas C_0 = (T, P) aus dieser Verteilung. x0 (S, 2), s (S, >= 3): s_T, s_P, Korrelation."""
    ga = gamma(setup.pann_shape, scale=1 / setup.pann_rate)
    rand = np.linspace(ga.ppf(1e-9), ga.ppf(1 - 1e-9), n_p + 1)
    p, dp = (rand[1:] + rand[:-1]) / 2, rand[1] - rand[0]
    st, sp, r = s[:, 0:1], s[:, 1:2], s[:, 2:3]
    if sp.min() < 1.5 * dp:
        raise ValueError(f"Ortsabweichung im Niederschlag ({sp.min():.2g} mm) zu klein fuer das Gitter ({dp:.2g} mm)")
    norm = lambda x, v: -0.5 * (x**2 / v + np.log(2 * np.pi * v))
    mt, vt = x0[:, 0:1] + r * st / sp * (p - x0[:, 1:2]), st**2 * (1 - r**2)  # T | P
    lp = ga.logpdf(p) + norm(p - x0[:, 1:2], sp**2) + norm(setup.temp_mean - mt, vt + setup.temp_sd**2) + np.log(dp)
    ll = logsumexp(lp, axis=1)
    j = _ziehe(lp, rng)
    z, m, v = np.arange(len(x0)), mt[np.arange(len(x0)), j], vt[:, 0]
    pz = p[j] + dp * (rng.random(len(x0)) - 0.5)
    m = m + (r * st / sp)[:, 0] * (pz - p[j])
    vv = 1 / (1 / v + 1 / setup.temp_sd**2)
    t = vv * (m / v + setup.temp_mean / setup.temp_sd**2) + np.sqrt(vv) * rng.standard_normal(len(z))
    return ll, np.column_stack([t, pz])


def _ziehe(log_p: np.ndarray, rng) -> np.ndarray:
    """Je Zeile ein Index mit Wahrscheinlichkeit proportional exp(log_p)."""
    p = np.cumsum(np.exp(log_p - log_p.max(axis=1, keepdims=True)), axis=1)
    return np.minimum((p < rng.random(len(p))[:, None] * p[:, -1:]).sum(axis=1), p.shape[1] - 1)


class Reihenterm:
    """Vergleichsreihe (Modell R2, kernel.hpp) mit numerisch integrierten Parametern rho, phi und tau."""

    def __init__(self, reihe, n_rho: int = 40, n_phi: int = 40):
        self.k = reihe.core()
        self.reihe = reihe
        self.rho, self.phi = (np.arange(n_rho) + 0.5) / n_rho, (np.arange(n_phi) + 0.5) / n_phi
        self.log_tau = np.arange(-2.5, 4.01, 0.1)
        self.log_prior = beta.logpdf(self.rho, self.k["rho_a"], self.k["rho_b"])

    def _z(self, x: np.ndarray) -> np.ndarray:
        z = self.reihe.mittel(x)
        z = z - z.mean(axis=1, keepdims=True)
        return z / z.std(axis=1, keepdims=True)

    def _gitter(self, z: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """log-Likelihood mal Prior (S, rho, tau) fuer z (S, m) und phi je Stichprobe."""
        y, gap = self.k["y"], self.k["gap"]
        f = phi[:, None] ** gap[1:]
        o = np.sqrt(1 - f**2)
        inno = lambda v: np.concatenate([v[:, :1], (v[:, 1:] - f * v[:, :-1]) / o], axis=1)
        e, a, b = inno(np.ones_like(z)), inno(np.broadcast_to(y, z.shape)), inno(z)
        q11 = (e**2).sum(axis=1)
        m = lambda u, v: ((u * v).sum(axis=1) - (e * u).sum(axis=1) * (e * v).sum(axis=1) / q11)[:, None, None]
        s2, u, c = (1 - self.rho)[:, None], np.exp(-self.log_tau), self.k["sign"] * np.sqrt(self.rho)[:, None]
        quad = m(a, a) * u**2 - 2 * m(a, b) * c * u + m(b, b) * c**2
        return (-0.5 * quad / s2 - (len(y) - 1) * (0.5 * np.log(s2) + self.log_tau) + self.log_prior[:, None]
                - (np.log(o).sum(axis=1) + 0.5 * np.log(q11))[:, None, None])

    def __call__(self, x: np.ndarray, block: int = 1000) -> np.ndarray:
        """log-Likelihood je Stichprobe und phi, (S, n_phi); Summe ueber phi = integrierte Likelihood."""
        z, aus = self._z(x), np.empty((len(x), len(self.phi)))
        for j, p in enumerate(self.phi):
            for i in range(0, len(z), block):
                aus[i:i + block, j] = logsumexp(self._gitter(z[i:i + block], np.full(len(z[i:i + block]), p)), axis=(1, 2))
        return aus - np.log(len(self.rho) * len(self.phi)) + np.log(0.1)

    def ziehe(self, x: np.ndarray, log_phi: np.ndarray, rng, block: int = 1000) -> np.ndarray:
        """(rho, phi, tau) je Stichprobe aus der bedingten Verteilung, (S, 3)."""
        z, j, aus = self._z(x), _ziehe(log_phi, rng), np.empty((len(x), 3))
        for i in range(0, len(z), block):
            g = self._gitter(z[i:i + block], self.phi[j[i:i + block]])
            a, b = np.divmod(_ziehe(g.reshape(len(g), -1), rng), g.shape[2])
            u = rng.random((len(g), 3)) - 0.5  # gleichverteilt in der Gitterzelle
            aus[i:i + block] = np.column_stack([self.rho[a] + u[:, 0] / len(self.rho), self.phi[j[i:i + block]] + u[:, 1] / len(self.phi),
                                                np.exp(self.log_tau[b] + 0.1 * u[:, 2])])
        return aus


def unabhaengiger_mh(log_l: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """log_l (C, n): Terme des Kerns je Stichprobe aus Gl. 4. Je Kette werden deren Stichproben in zufaelliger Folge vorgeschlagen.
    Rueckgabe: Index der angenommenen Stichprobe je Schritt (C, n) und Annahmerate je Kette."""
    idx, rate = np.empty(log_l.shape, dtype=int), np.empty(len(log_l))
    for c, l in enumerate(log_l):
        folge = rng.permutation(len(l))
        if not np.isfinite(l).any():
            raise ValueError("die Terme des Kerns sind fuer alle gelernten Stichproben unmoeglich")
        folge = np.roll(folge, -int(np.argmax(np.isfinite(l[folge]))))  # Start bei einer moeglichen Stichprobe
        lu, cur, n_acc = np.log(rng.random(len(l))), folge[0], 0
        for i, neu in enumerate(folge):
            if i and lu[i] < l[neu] - l[cur]:
                cur, n_acc = neu, n_acc + 1
            idx[c, i] = cur
        rate[c] = n_acc / max(len(l) - 1, 1)
    return idx, rate


def laufe(setup, cfg) -> "Posterior":  # noqa: F821
    """Rekonstruktion eines Kerns nach Gl. 5; mit use_calibration = False nur das gelernte Vorwissen."""
    from .sampler import Posterior

    g, rng = setup.gelernt, np.random.default_rng(cfg.seed)
    w, c = g.auswahl(setup.taxa_tf.namen)
    C, n, K = w.shape
    w, c, s = w.reshape(-1, K), c.reshape(-1, K, 2), g.s.reshape(-1, 4)
    p = setup.taxa_spectrum_age[None] * w[:, None]
    p /= p.sum(axis=2, keepdims=True)
    x = np.einsum("sak,skd->sad", p, c)
    log_l, r2, reihen = np.zeros(len(w)), np.zeros(len(w)), []
    if cfg.use_ap:
        m = np.ones(x.shape[1], bool) if setup.ap_mask is None else setup.ap_mask > 0
        u, v = x[:, m, 1] - x[:, m, 1].mean(axis=1, keepdims=True), setup.ap_age[m] - setup.ap_age[m].mean()
        r2 = np.clip(u @ v / np.sqrt((u**2).sum(axis=1) * (v**2).sum()), 0, None) ** 2
    if cfg.use_calibration:
        log_l += anker_term(x[:, 0], s, setup, rng)[0]
        if cfg.use_ap:
            with np.errstate(divide="ignore"):
                log_l += beta.logpdf(r2, setup.beta_shape1, setup.beta_shape2)
        for r in setup.reihen:
            t = Reihenterm(r)
            reihen.append((t, x[:, :, 1 if r.ref.groesse == "P" else 0], None))
            reihen[-1] = reihen[-1][:2] + (t(reihen[-1][1]),)
            log_l += logsumexp(reihen[-1][2], axis=1)
    idx, rate = unabhaengiger_mh(log_l.reshape(C, n), rng)
    i = (idx + n * np.arange(C)[:, None]).ravel()
    if cfg.use_calibration:
        b = anker_term(x[i, 0], s[i], setup, rng)[1] - x[i, 0]
        gew = np.exp(log_l - log_l.max())
        eff = float(gew.sum() ** 2 / (gew**2).sum())
    else:
        b, eff = g.ortsabweichung(rng).reshape(-1, 2)[i], float(len(w))
    form = lambda a: a.reshape((C, n) + a.shape[1:])
    heute = x[i, 0] + b
    return Posterior(
        iterations=np.arange(n), burn_in=0, taxa_weights=form(w[i]), tf_sample=form(np.concatenate([c[i, :, 0], c[i, :, 1]], axis=1)),
        expl_variance=form(r2[i]), recent_temp=form(heute[:, 0]), recent_pann=form(heute[:, 1]),
        log_target=form(g.log_dichte.ravel()[i] + log_l[i]), alpha=form(s[i, 3]), acceptance_rate=rate,
        ref_par=form(np.stack([t.ziehe(v[i], l[i], rng) for t, v, l in reihen], axis=1)) if reihen else None,
        ort=form(b), sigma=form(s[i, :3]), meta=dict(kernel="gelernt", effektive_stichproben=eff))
