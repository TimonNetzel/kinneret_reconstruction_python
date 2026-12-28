"""Taxon-Modell (sampler.modell = "taxa", docs/plan_multiproxy.md, M1): jedes Taxon hat eigene Klimawerte.

Rekonstruktion je Alter a: x_a = Summe_k p_ak c_k mit p_ak = s_ak w_k / Summe_j s_aj w_j (s: Pollenanteil, w: Gewicht).
Prior der Klimawerte c_k = (T_ANN oder T_DJF, P_ANN): Transferfunktion des Taxons im Kasten aus ihren Quantilen tf_bound_probs.
Rechnerisch ist das der Biom-Fall mit einer Gruppe je Taxon (Zuordnung = Einheitsmatrix); Sampler und Auswertung sind
deshalb gemeinsam. Hier stehen die Vorauswahl der Taxa, das Setup sowie die eigenen Abbildungen und der Bericht."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .config import SamplerConfig
from .data import Inputs
from .taxa_karten import TEMPERATUREN


def tf_hash(pfad: str | Path) -> str:
    return hashlib.sha256(Path(pfad).read_bytes()).hexdigest()


@dataclass(frozen=True)
class TaxaTf:
    """Transferfunktionen einer Auswahl von Taxa auf dem gleichmaessigen Klimaraster."""

    namen: tuple[str, ...]
    log_l: np.ndarray  # (K, n_P, n_T): log Pr(Taxon kommt vor | T, P)
    temp: np.ndarray  # T-Raster [°C]
    pann: np.ndarray  # P_ANN-Raster [mm]
    temp_name: str = "T_ANN"  # oder "T_DJF"

    def __post_init__(self):
        for x in (self.temp, self.pann):
            if len(x) < 2 or not np.allclose(np.diff(x), x[1] - x[0]) or x[1] <= x[0]:
                raise ValueError("das Klimaraster der Transferfunktionen muss gleichmaessig und aufsteigend sein")

    def core_model(self) -> dict:
        return dict(taxa_log_l=np.ascontiguousarray(self.log_l, dtype=float),
                    taxa_t0=float(self.temp[0]), taxa_dt=float(self.temp[1] - self.temp[0]),
                    taxa_p0=float(self.pann[0]), taxa_dp=float(self.pann[1] - self.pann[0]))


def mittlere_anteile(inp: Inputs) -> np.ndarray:
    """Mittlerer Anteil je Taxon an der Pollensumme des Kerns, (K,)."""
    s = inp.taxa_counts_depth
    return (s / s.sum(axis=1, keepdims=True)).mean(axis=0)


def waehle_taxa(inp: Inputs, cfg: SamplerConfig, namen, brauchbar) -> list[str]:
    """Taxa des Laufs in der Reihenfolge der Kerndaten. Mit cfg.taxa genau diese; sonst alle mit brauchbarer
    Transferfunktion und mittlerem Anteil >= taxa_mindestanteil, ohne taxa_ohne."""
    kern, namen = [str(t) for t in inp.taxa_names], list(namen)
    for feld in ("taxa", "taxa_ohne"):
        fehlt = [t for t in getattr(cfg, feld) if t not in kern]
        if fehlt:
            raise ValueError(f"sampler.{feld}: nicht in den Kerndaten: {fehlt}")
    if cfg.taxa:
        fehlt = [t for t in cfg.taxa if t not in namen]
        if fehlt:
            raise ValueError(f"sampler.taxa: keine Transferfunktion fuer {fehlt}")
        wahl = set(cfg.taxa)
    else:
        ok = {n for n, b in zip(namen, brauchbar) if b}
        anteil = dict(zip(kern, mittlere_anteile(inp)))
        wahl = {t for t in kern if t in ok and anteil[t] >= cfg.taxa_mindestanteil and t not in cfg.taxa_ohne}
    if len(wahl) < 2:
        raise ValueError("das Taxon-Modell braucht mindestens 2 Taxa")
    return [t for t in kern if t in wahl]


def lade_taxa(inp: Inputs, cfg: SamplerConfig, root: Path | None = None) -> tuple[Inputs, TaxaTf]:
    """Eingangsdaten auf die gewaehlten Taxa beschraenkt (je Taxon eine Gruppe) und deren Transferfunktionen."""
    pfad = Path(root or Path.cwd()) / cfg.taxa_tf
    if cfg.taxa_tf_sha256 and tf_hash(pfad) != cfg.taxa_tf_sha256:
        raise ValueError(f"{pfad}: Pruefsumme weicht von sampler.taxa_tf_sha256 ab (andere Transferfunktionen)")
    with np.load(pfad) as d:
        t_name = str(d["klima"]).split()[0]
        if t_name != TEMPERATUREN[cfg.taxa_temperatur][0]:
            raise ValueError(f"{pfad} gilt fuer {t_name}, sampler.taxa_temperatur ist '{cfg.taxa_temperatur}'")
        alle = [str(n) for n in d["pollentyp"]]
        namen = waehle_taxa(inp, cfg, alle, d["brauchbar"])
        tf = TaxaTf(tuple(namen), d["log_l"][[alle.index(n) for n in namen]].astype(float), d["temp"].astype(float),
                    d["pann"].astype(float), t_name)
    i = [list(inp.taxa_names).index(n) for n in namen]
    return replace(inp, taxa_counts_depth=inp.taxa_counts_depth[:, i], taxa_names=inp.taxa_names[i],
                   biomes_assign=np.eye(len(i)), temp_range=tf.temp, pann_range=tf.pann), tf


# ---------------------------------------------------------------------------------------------------------------------
# Abbildungen und Bericht

def _raster(n: int, breite=3.2, hoehe=2.5):
    import matplotlib.pyplot as plt

    sp = min(4, n)
    ze = -(-n // sp)
    fig, axs = plt.subplots(ze, sp, figsize=(breite * sp, hoehe * ze), sharex=True, squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    return fig, axs.ravel()[:n]


def plot_anteile(setup, res, outdir: Path):
    """Anteil jedes Taxons an der Rekonstruktion (Median, Quartile) und abgedeckter Teil der Pollensumme."""
    from .plots import _save

    fig, axs = _raster(setup.num_taxa + 1)
    for k, ax in enumerate(axs[:-1]):
        q = res.biomes_age_q[:, k]
        ax.fill_between(res.age, q[0], q[2], color="#2a78d6", alpha=0.25, lw=0)
        ax.plot(res.age, q[1], color="#2a78d6", lw=1.5)
        ax.set_title(setup.inputs.taxa_names[k], fontsize=9, loc="left")
        ax.set_ylim(0, 1)
    axs[-1].plot(res.age, setup.abdeckung, color="#52514e", lw=1.5)
    axs[-1].set_title("abgedeckte Pollensumme", fontsize=9, loc="left")
    axs[-1].set_ylim(0, 1)
    for ax in axs:
        ax.set_xlabel("Alter [cal a BP]", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _save(fig, outdir, "taxa_anteile")


def plot_klimawerte(setup, res, outdir: Path):
    """Transferfunktion je Taxon (grau), Kasten des Priors und Posterior-Stichproben der Klimawerte."""
    from matplotlib.patches import Rectangle

    from .plots import _save

    tf, K = setup.taxa_tf, setup.num_taxa
    fig, axs = _raster(K)
    n = np.linspace(0, len(res.tf_post_temp) - 1, 1000).astype(int)
    for k, ax in enumerate(axs):
        ax.contourf(tf.temp, tf.pann, np.exp(tf.log_l[k] - tf.log_l[k].max()), levels=np.linspace(0, 1, 6), cmap="Greys",
                    alpha=0.7)
        ax.plot(res.tf_post_temp[n, k], res.tf_post_pann[n, k], ".", ms=1.5, color="#2a78d6", alpha=0.5)
        lo, hi = setup.tf_lower, setup.tf_upper
        ax.add_patch(Rectangle((lo[k], lo[K + k]), hi[k] - lo[k], hi[K + k] - lo[K + k], fill=False, lw=1))
        ax.set(xlim=(-5, 30), ylim=(0, 2200))
        ax.set_title(tf.namen[k], fontsize=9, loc="left")
        ax.set_xlabel(r"$T_\mathrm{ANN}$ [°C]", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel(r"$P_\mathrm{ANN}$ [mm]", fontsize=8)
    fig.tight_layout()
    return _save(fig, outdir, "taxa_klimawerte")


def plot_reihen(setup, post, res, outdir: Path):
    """Je Vergleichsreihe: standardisierter Verlauf neben der Rekonstruktion sowie Prior und Posterior von rho."""
    import matplotlib.pyplot as plt
    from scipy.stats import beta, gaussian_kde

    from .plots import _save

    alle = setup.reihen + setup.nur_vergleich
    n = len(alle)
    fig, axs = plt.subplots(n, 2, figsize=(10, 2.5 * n + 0.4), width_ratios=(3, 1), squeeze=False)
    rho = np.linspace(0.001, 0.999, 300)
    for i, (r, (ax, bx)) in enumerate(zip(alle, axs)):
        z = r.mittel(res.pann_age if r.ref.groesse == "P" else res.temp_age)
        z = (z - z.mean(axis=1, keepdims=True)) / z.std(axis=1, keepdims=True)
        q = np.quantile(z, (0.25, 0.5, 0.75), axis=0)
        x = r.alter / 1000
        ax.fill_between(x, q[0], q[2], color="#2a78d6", alpha=0.2, lw=0)
        ax.plot(x, q[1], color="#2a78d6", lw=2, label="Rekonstruktion (Median, 25–75 %)")
        ax.plot(x, r.ref.vorzeichen * r.y, "o-", color="#eb6834", ms=3.5, lw=1.2, label="Vergleichsreihe")
        richtung = {"P": ("feuchter", "trockener"), "T": ("wärmer", "kälter")}[r.ref.groesse]
        nur = ", nur zum Vergleich" if r.ref.nur_vergleich else ""
        ax.set_title(f"{r.ref.name}{nur} (oben: {richtung[0]}, unten: {richtung[1]})", loc="left", fontsize=9)
        ax.set_xlim(setup.inputs.age.min() / 1000, setup.inputs.age.max() / 1000)
        ax.set_ylabel("standardisiert", fontsize=8)
        for a in (ax, bx):
            a.tick_params(labelsize=8)
            a.spines[["top", "right"]].set_visible(False)
        if r.ref.nur_vergleich:  # geht nicht in den Lauf ein, also kein rho
            bx.axis("off")
            continue
        s = post.pooled("ref_par")[:, i, 0]
        bx.plot(rho, beta.pdf(rho, r.ref.rho_a, r.ref.rho_b), color="#898781", lw=1.5, label="Prior")
        bx.plot(rho, gaussian_kde(s[:: max(len(s) // 4000, 1)])(rho), color="#2a78d6", lw=2, label="Posterior")
        bx.set_title("erklärter Anteil ρ", loc="left", fontsize=9)
        bx.set_yticks([])
    axs[0, 0].legend(frameon=False, fontsize=8)
    if setup.reihen:
        axs[0, 1].legend(frameon=False, fontsize=8)
    axs[-1, 0].set_xlabel("Alter [1000 Jahre cal BP]", fontsize=8)
    fig.tight_layout()
    return _save(fig, outdir, "vergleichsreihen")


def alle_abbildungen(setup, post, res, summary, outdir: Path) -> dict[str, list[Path]]:
    from . import plots

    outdir.mkdir(parents=True, exist_ok=True)
    return {
        "reconstruction": plots.plot_reconstruction(setup, res, outdir),
        "taxa_anteile": plot_anteile(setup, res, outdir),
        "taxa_klimawerte": plot_klimawerte(setup, res, outdir),
        **({"vergleichsreihen": plot_reihen(setup, post, res, outdir)} if setup.reihen + setup.nur_vergleich else {}),
        "independent_proposal_dists": plots.plot_calibration(setup, post, outdir),
        "diagnostics_traces": plots.plot_traces(post, outdir, [n.replace(" ", r"\ ") for n in setup.taxa_tf.namen]),
        "diagnostics_rhat_ess": plots.plot_rhat(summary, outdir),
    }


def ortsname(data_dir: str | Path) -> str:
    """Name des Standorts aus standort.toml im Datenordner; ohne diese Datei der Ordnername."""
    pfad = Path(data_dir) / "standort.toml"
    if not pfad.is_file():
        return Path(data_dir).name
    with open(pfad, "rb") as f:
        return tomllib.load(f)["name"]["de"]


def schreibe_bericht(run, path: Path, root: Path | None = None) -> None:
    import html

    from . import report as r
    from .formel import zu_html

    s, setup, res = run.config.sampler, run.setup, run.results
    figs = {k: [p for p in v if p.suffix == ".png"][0] for k, v in run.figures.items()}
    bild = lambda titel, *ks: [f"<h2>{titel}</h2>", *(r._img(figs[k]) for k in ks if k in figs)]
    schlecht = [x for x in run.summary if not (x["rhat"] <= 1.01 and x["ess_bulk"] >= 400)]
    ap = "ohne Baumpollenkurve"
    if s.use_ap:
        ap = f"Baumpollenkurve über Beta($R^2$; {s.beta_shape1:g}, {s.beta_shape2:g}) mit $P$"
        if s.calibration_age_range is not None:
            ap += " nur für {:g}–{:g} cal a BP".format(*s.calibration_age_range)
    if setup.reihen:
        ap = (f"{ap}; " if s.use_ap else "") + "Vergleichsreihen mit autokorrelierten Abweichungen: " + ", ".join(
            f"{html.escape(r.name)} (${r.groesse}$, {r.von:g}–{r.bis:g} cal a BP)" for r in s.referenzen if not r.nur_vergleich)
    K, rh = setup.num_taxa, zu_html(r"$\hat{R}$")
    text = (f"Taxon-Modell mit {K} Pollentypen. Jeder Typ hat eigene Klimawerte; ihr Prior ist seine Transferfunktion, "
            f"begrenzt auf die {s.tf_bound_probs[0] * 100:g}- bis {s.tf_bound_probs[1] * 100:g}-%-Quantile. Kalibrierung: "
            f"{ap}; rezentes Klima $T_\\mathrm{{ANN}}$ {setup.temp_mean:g} ± {setup.temp_sd:g} °C und $P_\\mathrm{{ANN}}$ "
            f"{setup.pann_mean:g} ± {setup.pann_sd:g} mm in der jüngsten Altersstufe. Die gewählten Typen decken im Mittel "
            f"{100 * setup.abdeckung.mean():.0f} % der Pollensumme ab (mindestens {100 * setup.abdeckung.min():.0f} %).")
    if setup.gelernt is not None:
        st, sp = np.median(run.posterior.pooled("sigma")[:, :2], axis=0)
        text += (f" Klimawerte und Gewichte sind zusätzlich an {setup.gelernt.meta['proben']} modernen Pollenproben gelernt; der See hat eine über die "
                 f"Zeit gleiche Ortsabweichung mit der Streuung {st:.1f} °C und {sp:.0f} mm.")
    med = lambda x: np.median(x, axis=0)
    zeilen = [[html.escape(setup.taxa_tf.namen[k]), r._fmt(100 * setup.taxa_spectrum_age[:, k].mean(), 1),
               r._fmt(med(res.post_weights)[k], 3), r._fmt(med(res.tf_post_temp)[k], 1), r._fmt(med(res.tf_post_pann)[k], 0),
               r._fmt(res.post_temp_ci_size[k] / res.prior_temp_ci_size[k]),
               r._fmt(res.post_pann_ci_size[k] / res.prior_pann_ci_size[k])] for k in range(K)]
    diag = [[html.escape(x["parameter"]), r._fmt(x["mean"], 3), r._fmt(x["sd"], 3), r._fmt(x["rhat"], 3),
             r._fmt(x["ess_bulk"], 0), r._fmt(x["ess_tail"], 0)] for x in run.summary]
    def reihen():
        zl = []
        for i, r in enumerate(setup.reihen + setup.nur_vergleich):
            k = np.quantile(r.korrelation(res.pann_age if r.ref.groesse == "P" else res.temp_age), (0.5, 0.025, 0.975))
            text = lambda q: f"{q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}]"
            if r.ref.nur_vergleich:
                par = ["nicht benutzt", "–"]
            else:
                q = np.quantile(run.posterior.pooled("ref_par")[:, i, :2], (0.5, 0.025, 0.975), axis=0)
                par = [text(q[:, 0]), text(q[:, 1])]
            zl.append([html.escape(r.ref.name), str(len(r.alter)), text(k), *par])
        return r_table(zl, ["Reihe", "Stützstellen", "Korrelation (erwartete Richtung)", "erklärter Anteil ρ", "Autokorrelation φ"])

    r_table = r._table
    teile = [f"<h1>Klimarekonstruktion {html.escape(ortsname(Path(root or Path.cwd()) / run.config.data_dir))}: Taxon-Modell</h1>",
             '<p class="warn">Methodenentwurf' + ("." if setup.reihen else ", noch nicht mit unabhängigen Klimadaten geprüft.") + "</p>",
             f"<p>{zu_html(text)}</p>",
             f"<p>{len(schlecht)} von {len(run.summary)} Größen verfehlen {rh} ≤ 1,01 oder ESS ≥ 400.</p>",
             *bild("Rekonstruktion", "reconstruction"),
             *bild("Anteile der Taxa", "taxa_anteile"), *bild("Klimawerte der Taxa", "taxa_klimawerte"),
             r._table(zeilen, ["Taxon", "Pollensumme [%]", "Gewicht", "$T$ [°C]", "$P$ [mm]", "$T$: CI post/prior",
                               "$P$: CI post/prior"]),
             *((*bild("Vergleichsreihen", "vergleichsreihen"), reihen()) if setup.reihen + setup.nur_vergleich else ()),
             *bild("Kalibrierung", "independent_proposal_dists"),
             *bild("Konvergenzdiagnostik", "diagnostics_traces", "diagnostics_rhat_ess"),
             r._table(diag, ["Größe", "Mittel", "Sd", r"$\hat{R}$", "ESS bulk", "ESS tail"])]
    path.write_text('<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" '
                    f'content="width=device-width, initial-scale=1"><title>Taxon-Modell</title><style>{r.CSS}</style></head>'
                    f"<body>{''.join(teile)}</body></html>", encoding="utf-8")
