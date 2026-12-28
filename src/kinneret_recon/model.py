"""Aufbereitung der Daten und Parameter fuer den Sampler (entspricht load_data.py und
mcmc_preparation.py des Originals)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import gamma, norm

from . import _core
from .config import SamplerConfig
from .data import ARBOREAL_TAXA, Inputs
from .referenzen import Reihe, baue_reihen
from .taxa_modell import TaxaTf, lade_taxa

if TYPE_CHECKING:
    from .taxa_gelernt import Gelernt


@dataclass
class Setup:
    inputs: Inputs
    # Transferfunktion auf dem Klimagitter: Pr(B = b | T, P), Form (n_out, dims_P, dims_T)
    biome_given_climate: np.ndarray
    biome_tf_temp: np.ndarray  # (B, dims) Randverteilung ueber T je Biom
    biome_tf_pann: np.ndarray  # (B, dims) Randverteilung ueber P je Biom
    # Alters-Tiefen-Transformation und Kerndaten im Altersraum
    depth_age_trans: np.ndarray  # (n_age, n_depth)
    taxa_spectrum_depth: np.ndarray  # (n_depth, K), zeilenweise auf 1 normiert
    taxa_spectrum_age: np.ndarray  # (n_age, K)
    ap_age: np.ndarray  # (n_age,)
    # Vorschlags- und Priorparameter
    temp_mean: float  # Prior der rezenten Temperatur N(temp_mean, temp_sd^2)
    temp_sd: float
    pann_mean: float  # Prior des rezenten Niederschlags Gamma mit diesem Mittel und dieser Sd
    pann_sd: float
    pann_shape: float
    pann_rate: float
    dirichlet_spread: float
    jeffreys: np.ndarray
    tf_quantiles_temp: np.ndarray  # (B, 3): untere Grenze, Median, obere Grenze
    tf_quantiles_pann: np.ndarray
    tf_sd: np.ndarray  # (2B,)
    tf_lower: np.ndarray  # (2B,)
    tf_upper: np.ndarray  # (2B,)
    tf_mu: np.ndarray  # (2B,) Erwartungswert der TF-Randverteilungen, mu(psi) in Gl. (14)
    tf_sigma: np.ndarray  # (2B,) Standardabweichung der TF-Randverteilungen, sigma(psi) in Gl. (14)
    beta_shape1: float
    beta_shape2: float
    ap_mask: np.ndarray | None = None  # (n_age,) 1 = Alter geht in R2 ein; None: alle
    # nur Taxon-Modell: inputs ist auf die gewaehlten Taxa beschraenkt, biome_* gilt je Taxon
    taxa_tf: TaxaTf | None = None
    gelernt: Gelernt | None = None  # gelerntes Vorwissen (cfg.taxa_gelernt)
    abdeckung: np.ndarray | None = None  # (n_age,) Anteil der gewaehlten Taxa an der Pollensumme
    reihen: tuple[Reihe, ...] = ()  # Vergleichsreihen, die in die Zielverteilung eingehen (cfg.referenzen)
    nur_vergleich: tuple[Reihe, ...] = ()  # Reihen, die nur gezeigt werden

    @property
    def temp_name(self) -> str:
        return "T_DJF" if self.taxa_tf is None else self.taxa_tf.temp_name

    @property
    def num_taxa(self) -> int:
        return self.inputs.num_taxa

    @property
    def num_biomes(self) -> int:
        return self.inputs.num_biomes

    def core_model(self) -> dict:
        """Modellbeschreibung fuer den C++-Kern."""
        inp = self.inputs
        return dict(
            spectrum=self.taxa_spectrum_age,
            assign=inp.biomes_assign,
            ap=self.ap_age,
            wts_in_hidden=inp.wts_in_hidden,
            wts_hidden_out=inp.wts_hidden_out,
            wts_bias_hidden=inp.wts_bias_hidden,
            wts_bias_out=inp.wts_bias_out,
            normal_params=inp.normal_params,
            dirichlet_spread=float(self.dirichlet_spread),
            jeffreys=self.jeffreys,
            tf_sd=self.tf_sd,
            tf_lower=self.tf_lower,
            tf_upper=self.tf_upper,
            beta_shape1=self.beta_shape1,
            beta_shape2=self.beta_shape2,
            temp_mean=float(self.temp_mean),
            temp_sd=float(self.temp_sd),
            tf_mu=self.tf_mu,
            tf_sigma=self.tf_sigma,
            pann_shape=float(self.pann_shape),
            pann_rate=float(self.pann_rate),
            **({} if self.ap_mask is None else {"ap_mask": self.ap_mask}),
            **({} if self.taxa_tf is None else self.taxa_tf.core_model()),
            **({"refs": [r.core() for r in self.reihen]} if self.reihen else {}),
        )


def ap_without(inp: Inputs, exclude) -> np.ndarray:
    """Baumpollenanteil je Tiefe ohne die Taxa in exclude: AP * (1 - Anteil von exclude an den Gehoelz-Taxa)."""
    names = list(inp.taxa_names)
    unknown = [t for t in exclude if t not in ARBOREAL_TAXA]
    if unknown:
        raise ValueError(f"ap_exclude_taxa: keine Gehoelz-Taxa: {unknown}")
    sp = inp.taxa_counts_depth / np.sum(inp.taxa_counts_depth, axis=1, keepdims=True)
    arb = sp[:, [names.index(t) for t in ARBOREAL_TAXA]].sum(axis=1)
    exc = sp[:, [names.index(t) for t in exclude]].sum(axis=1)
    return inp.ap_depth * (1.0 - exc / arb)


def weighted_quantiles(x: np.ndarray, weights: np.ndarray, probs) -> np.ndarray:
    """Quantile einer diskreten Verteilung auf dem Raster x (wie my_quantiles im Original)."""
    n = len(x)
    rw = np.cumsum(weights) / np.sum(weights)
    q = np.zeros(len(probs))
    for i, p in enumerate(probs):
        if p == 0:
            q[i] = x[0]
        elif p == 1:
            q[i] = x[n - 1]
        else:
            select = np.min(np.where(rw >= p))
            q[i] = np.mean(x[select:(select + 2)]) if rw[select] == p else x[select]
    return q


def normalize_temp(t, normal_params):
    return (t - normal_params[0]) / normal_params[1]


def normalize_pann(p, normal_params):
    return norm.ppf(gamma.cdf(np.sqrt(p), normal_params[2], scale=1 / normal_params[3]))


def transfer_function_grid(inp: Inputs, legacy: bool = False) -> np.ndarray:
    """Pr(B | T, P) des neuronalen Netzes auf dem (P x T)-Gitter, Form (n_out, dims, dims).

    legacy=True wertet das Netz mit der Originalfunktion aus (bitidentisch zum Original)."""
    dims = len(inp.temp_range)
    t_norm = normalize_temp(inp.temp_range, inp.normal_params)
    p_norm = normalize_pann(inp.pann_range, inp.normal_params)
    # Reihenfolge wie im Original: T laeuft schnell, P langsam -> reshape ergibt [P, T]
    grid_t = np.tile(t_norm, dims)
    grid_p = np.repeat(p_norm, dims)
    if legacy:
        probs = _core.legacy_nnet_probs(grid_t, grid_p, inp.wts_in_hidden, inp.wts_hidden_out,
                                        inp.wts_bias_hidden, inp.wts_bias_out)
    else:
        probs = _core.nnet_probs(_nnet_model(inp), grid_t, grid_p)
    return np.ascontiguousarray(probs.T).reshape(-1, dims, dims)


def _nnet_model(inp: Inputs) -> dict:
    # minimale Modellbeschreibung, mit der der C++-Kern nur das Netz auswertet
    k, b = inp.num_taxa, inp.num_biomes
    return dict(
        spectrum=np.ones((1, k)), assign=inp.biomes_assign, ap=np.zeros(1),
        wts_in_hidden=inp.wts_in_hidden, wts_hidden_out=inp.wts_hidden_out,
        wts_bias_hidden=inp.wts_bias_hidden, wts_bias_out=inp.wts_bias_out,
        normal_params=inp.normal_params, dirichlet_spread=1.0, jeffreys=np.ones(k),
        tf_sd=np.ones(2 * b), tf_lower=np.zeros(2 * b), tf_upper=np.ones(2 * b),
        beta_shape1=1.0, beta_shape2=1.0, temp_mean=0.0, temp_sd=1.0, pann_shape=1.0, pann_rate=1.0,
    )


def gamma_moments_grid(mean: float, sd: float) -> tuple[float, float]:
    """Gamma-Parameter wie im Original: Momentenanpassung per Suche auf einem Raster."""
    r = np.linspace(0.001, 0.5, num=3000)
    s1 = r * mean
    s2 = (r * sd) ** 2
    i = np.argmin(np.abs(s1 - s2))
    return float(s1[i]), float(r[i])


def gamma_moments_exact(mean: float, sd: float) -> tuple[float, float]:
    """Gamma-Parameter (Form, Rate) mit Mittelwert mean und Standardabweichung sd."""
    return mean**2 / sd**2, mean / sd**2


def build_setup(inp: Inputs, cfg: SamplerConfig, root: Path | None = None) -> Setup:
    """root: Bezugsverzeichnis der Dateien in cfg (taxa_tf, referenzen; Standard: aktuelles Verzeichnis)."""
    alle, taxa_tf = inp, None
    if cfg.modell == "taxa":
        inp, taxa_tf = lade_taxa(alle, cfg, root)
    gelernt = None
    if cfg.taxa_gelernt:
        from .taxa_gelernt import lade_gelernt

        gelernt = lade_gelernt(cfg, taxa_tf, root)
    B, K = inp.num_biomes, inp.num_taxa

    # Transferfunktion und Randverteilungen je Biom
    # (Summation je Biom auf 2D-Arrays wie im Original, damit die Ergebnisse bitidentisch sind)
    bgc = (transfer_function_grid(inp, legacy=cfg.kernel == "legacy") if taxa_tf is None else np.exp(taxa_tf.log_l))
    biome_tf_temp = np.stack([np.sum(bgc[b], axis=0) for b in range(B)])
    biome_tf_temp = biome_tf_temp / np.sum(biome_tf_temp, axis=1, keepdims=True)
    biome_tf_pann = np.stack([np.sum(bgc[b], axis=1) for b in range(B)])
    biome_tf_pann = biome_tf_pann / np.sum(biome_tf_pann, axis=1, keepdims=True)

    # Alters-Tiefen-Transformation: Pr(Tiefe | Alter) an den Probentiefen, je Alter normiert
    cols = (inp.depth - np.min(inp.depth)).astype(int)
    dat = np.ascontiguousarray(inp.depth_given_age[:, cols], dtype=float)
    for i in range(dat.shape[0]):
        dat[i, :] = dat[i, :] / np.sum(dat[i, :])

    # Anteile an der gesamten Pollensumme, auch wenn das Taxon-Modell nur einen Teil der Taxa nutzt
    spectrum_depth = inp.taxa_counts_depth / np.sum(alle.taxa_counts_depth, axis=1, keepdims=True)
    spectrum_age = np.empty((len(inp.age), K))
    for k in range(K):
        spectrum_age[:, k] = np.matmul(dat, spectrum_depth[:, k])
    if taxa_tf is not None and not (spectrum_age.sum(axis=1).min() > 0 and spectrum_depth.sum(axis=1).min() > 0):
        raise ValueError("Taxon-Modell: in mindestens einer Probe kommt keines der gewaehlten Taxa vor")
    ap_age = np.matmul(dat, ap_without(alle, cfg.ap_exclude_taxa) if cfg.ap_exclude_taxa else inp.ap_depth)
    ap_mask = None
    if cfg.calibration_age_range is not None:
        lo, hi = cfg.calibration_age_range
        ap_mask = ((inp.age >= lo) & (inp.age <= hi)).astype(float)
        if ap_mask.sum() < 3:
            raise ValueError("calibration_age_range enthaelt weniger als 3 Altersstufen")

    # Prior des rezenten Klimas (Standard: Werte aus den Eingangsdaten)
    rc = inp.recent_climate
    pick = lambda v, d: float(d if v is None else v)
    temp_mean, temp_sd = pick(cfg.recent_temp_mean, rc[0]), pick(cfg.recent_temp_sd, rc[1])
    pann_mean, pann_sd = pick(cfg.recent_pann_mean, rc[2]), pick(cfg.recent_pann_sd, rc[3])
    if cfg.exact_gamma_moments:
        pann_shape, pann_rate = gamma_moments_exact(pann_mean, pann_sd)
    else:
        pann_shape, pann_rate = gamma_moments_grid(pann_mean, pann_sd)

    # Vorschlaege fuer die Transferfunktions-Stichproben: trunkierte Normalverteilungen
    t_range, p_range = inp.temp_range, inp.pann_range
    scale = cfg.tf_proposal_scale if cfg.tf_proposal_scale is not None else 2.38**2 / K
    q_t = np.empty((B, 3))
    q_p = np.empty((B, 3))
    sd_t = np.empty(B)
    sd_p = np.empty(B)
    mu = np.empty(2 * B)
    sigma = np.empty(2 * B)
    for b in range(B):
        probs = np.array([cfg.tf_bound_probs[0], 0.5, cfg.tf_bound_probs[1]])
        q_t[b] = weighted_quantiles(t_range, biome_tf_temp[b], probs)
        q_p[b] = weighted_quantiles(p_range, biome_tf_pann[b], probs)
        e_t = np.matmul(t_range, biome_tf_temp[b])
        e_p = np.matmul(p_range, biome_tf_pann[b])
        sigma[b] = np.sqrt(np.matmul((t_range - e_t) ** 2, biome_tf_temp[b]))
        sigma[B + b] = np.sqrt(np.matmul((p_range - e_p) ** 2, biome_tf_pann[b]))
        sd_t[b] = sigma[b] * scale
        sd_p[b] = sigma[B + b] * scale
        mu[b], mu[B + b] = e_t, e_p

    return Setup(
        inputs=inp,
        biome_given_climate=bgc,
        biome_tf_temp=biome_tf_temp,
        biome_tf_pann=biome_tf_pann,
        depth_age_trans=dat,
        taxa_spectrum_depth=spectrum_depth,
        taxa_spectrum_age=spectrum_age,
        ap_age=ap_age,
        temp_mean=temp_mean,
        temp_sd=temp_sd,
        pann_mean=pann_mean,
        pann_sd=pann_sd,
        pann_shape=pann_shape,
        pann_rate=pann_rate,
        dirichlet_spread=float(cfg.dirichlet_spread_factor * K**2),
        jeffreys=np.repeat(float(cfg.taxa_prior_alpha), K),
        tf_quantiles_temp=q_t,
        tf_quantiles_pann=q_p,
        tf_sd=np.concatenate([sd_t, sd_p]),
        tf_lower=np.concatenate([q_t[:, 0], q_p[:, 0]]),
        tf_upper=np.concatenate([q_t[:, 2], q_p[:, 2]]),
        tf_mu=mu,
        tf_sigma=sigma,
        beta_shape1=cfg.beta_shape1,
        beta_shape2=cfg.beta_shape2,
        ap_mask=ap_mask,
        taxa_tf=taxa_tf,
        gelernt=gelernt,
        abdeckung=None if taxa_tf is None else spectrum_age.sum(axis=1),
        reihen=baue_reihen([r for r in cfg.referenzen if not r.nur_vergleich], inp.age, ap_age, root),
        nur_vergleich=baue_reihen([r for r in cfg.referenzen if r.nur_vergleich], inp.age, ap_age, root),
    )
