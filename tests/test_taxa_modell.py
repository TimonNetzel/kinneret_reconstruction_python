"""Taxon-Modell (sampler.modell = "taxa"): Vorauswahl, Raster-Transferfunktionen, Prior und alte Fingerabdruecke."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from kinneret_recon import _core, sampler
from kinneret_recon.config import CRU_PRIOR_50KM, CRU_PRIOR_50KM_TANN, Config, SamplerConfig
from kinneret_recon.data import CULTIVATED_TAXA, load_inputs
from kinneret_recon.katalog import ZUSATZFELDER, flache_einstellungen
from kinneret_recon.model import build_setup
from kinneret_recon.pipeline import write_toml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def inputs():
    return load_inputs(ROOT / "data/in")


def cfg(**kw):
    return SamplerConfig(**{**CRU_PRIOR_50KM_TANN, "modell": "taxa", "sample_length": 200_000, "burn_in": 50_000, "thin": 10,
                            **kw})


@pytest.fixture(scope="module")
def setup(inputs):
    return build_setup(inputs, cfg(), ROOT)


def test_vorauswahl(inputs, setup):
    s = inputs.taxa_counts_depth / inputs.taxa_counts_depth.sum(axis=1, keepdims=True)
    anteil = dict(zip(inputs.taxa_names, s.mean(axis=0)))
    assert all(anteil[n] >= 0.005 for n in setup.taxa_tf.namen)
    assert not set(setup.taxa_tf.namen) & {*CULTIVATED_TAXA, "Quercus ithaburensis type", "Poaceae"}
    # Anteile beziehen sich auf die gesamte Pollensumme
    np.testing.assert_allclose(setup.taxa_spectrum_depth.sum(axis=0) / len(s), [anteil[n] for n in setup.taxa_tf.namen])
    assert 0 < setup.abdeckung.min() and setup.abdeckung.max() < 1
    eigene = build_setup(inputs, cfg(taxa=("Pistacia", "Olea europaea")), ROOT)
    assert eigene.taxa_tf.namen == ("Olea europaea", "Pistacia")  # Reihenfolge der Kerndaten


@pytest.mark.parametrize("kw", [dict(taxa=("Poaceae", "Pistacia")), dict(taxa=("Unbekannt", "Pistacia")),
                                dict(taxa_ohne=("Unbekannt",)), dict(taxa_mindestanteil=0.9),
                                dict(taxa_tf_sha256="0" * 64)])
def test_falsche_auswahl(inputs, kw):
    with pytest.raises(ValueError):
        build_setup(inputs, cfg(**kw), ROOT)


def test_wintertemperatur(inputs):
    """Transferfunktion, Anker und Beschriftung muessen dieselbe Temperaturgroesse meinen."""
    djf = dict(taxa_temperatur="djf", taxa_tf="data/taxa/transferfunktionen_djf.npz")
    s = build_setup(inputs, cfg(**djf, **CRU_PRIOR_50KM), ROOT)
    assert s.temp_name == "T_DJF" and s.temp_mean == CRU_PRIOR_50KM["recent_temp_mean"]
    for falsch in (dict(taxa_temperatur="djf"), dict(taxa_tf=djf["taxa_tf"])):  # Datei passt nicht zur Angabe
        with pytest.raises(ValueError, match="gilt fuer"):
            build_setup(inputs, cfg(**{**falsch, **CRU_PRIOR_50KM, "recent_temp_mean": 11.0}), ROOT)
    c = Config.from_dict({"sampler": dict(modell="taxa", **djf)})  # Anker folgt der Temperaturgroesse
    assert c.sampler.recent_temp_mean == CRU_PRIOR_50KM["recent_temp_mean"]
    for t, anker in (("djf", CRU_PRIOR_50KM_TANN), ("ann", CRU_PRIOR_50KM), ("jja", CRU_PRIOR_50KM_TANN)):
        with pytest.raises(ValueError, match="taxa_temperatur"):
            Config.from_dict({"sampler": dict(modell="taxa", taxa_temperatur=t, **anker)})


def test_zielverteilung(setup):
    """Kern gegen unabhaengige Rechnung: Anteile, bilineare Transferfunktion, Kalibrierung und Gewichtsprior."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.stats import beta, gamma, norm

    rng = np.random.default_rng(1)
    K, tf, diff = setup.num_taxa, setup.taxa_tf, []
    for _ in range(20):
        w, c = rng.dirichlet(np.full(K, 5.0)), rng.uniform(setup.tf_lower, setup.tf_upper)
        r = _core.evaluate_state(setup.core_model(), dict(use_taxa_prior=False), w, c)
        q = setup.taxa_spectrum_age * w
        q /= q.sum(axis=1, keepdims=True)
        t, p = q @ c[:K], q @ c[K:]
        korr = np.corrcoef(p, setup.ap_age)[0, 1]
        r2 = max(korr, 0) ** 2
        assert (r["recent_temp"], r["recent_pann"]) == pytest.approx((t[0], p[0]))
        assert r["expl_variance"] == pytest.approx(r2, abs=1e-9)
        if r2 == 0:
            assert r["log_target"] == -np.inf
            continue
        lt = sum(RegularGridInterpolator((tf.pann, tf.temp), tf.log_l[k])([[c[K + k], c[k]]])[0] for k in range(K))
        lt += (beta.logpdf(r2, 3, 3) + norm.logpdf(t[0], setup.temp_mean, setup.temp_sd)
               + gamma.logpdf(p[0], setup.pann_shape, scale=1 / setup.pann_rate))
        diff.append(r["log_target"] - lt)
    assert len(diff) > 5
    np.testing.assert_allclose(diff, diff[0], atol=1e-6)  # gleich bis auf eine Konstante


def test_prior_only(inputs, setup):
    """Ohne Kalibrierung folgen die Klimawerte je Taxon der Transferfunktion im Kasten."""
    c = cfg(use_calibration=False, taxa_prior="fixed", taxa_prior_alpha=1.0, seed=5)
    x = sampler.run(build_setup(inputs, c, ROOT), c).pooled("tf_sample")
    K, tf = setup.num_taxa, setup.taxa_tf
    # feines Raster im Kasten, da dessen Grenzen auf Rasterpunkten liegen
    from scipy.interpolate import RegularGridInterpolator

    for k in range(K):
        t = np.linspace(setup.tf_lower[k], setup.tf_upper[k], 201)
        p = np.linspace(setup.tf_lower[K + k], setup.tf_upper[K + k], 201)
        t, p = (t[1:] + t[:-1]) / 2, (p[1:] + p[:-1]) / 2
        d = np.exp(RegularGridInterpolator((tf.pann, tf.temp), tf.log_l[k])(np.stack(np.meshgrid(p, t, indexing="ij"), -1)))
        for y, g, m in ((x[:, k], t, d.sum(axis=0)), (x[:, K + k], p, d.sum(axis=1))):
            m = m / m.sum()
            mu = g @ m
            sd = np.sqrt((g - mu) ** 2 @ m)
            assert y.mean() == pytest.approx(mu, abs=0.08 * sd)
            assert y.std() == pytest.approx(sd, rel=0.05)


def test_use_ap(inputs):
    """Ohne Baumpollen bleibt nur das rezente Klima als Kalibrierung."""
    w, k = np.full(8, 1 / 8), None
    s = build_setup(inputs, cfg(), ROOT)
    k = (s.tf_lower + s.tf_upper) / 2
    a = _core.evaluate_state(s.core_model(), dict(use_ap=False), w, k)["log_target"]
    b = _core.evaluate_state(dataclasses.replace(s, ap_age=s.ap_age[::-1].copy()).core_model(), dict(use_ap=False), w, k)
    assert np.isfinite(a) and a == b["log_target"]


def test_biom_einstellungen_unveraendert(tmp_path):
    """Neue Felder erscheinen bei Biom-Laeufen weder im Fingerabdruck noch in der geschriebenen Konfiguration."""
    e = flache_einstellungen(Config())
    assert not [k for k in ZUSATZFELDER if f"sampler.{k}" in e]
    write_toml(Config(), tmp_path / "c.toml")
    text = (tmp_path / "c.toml").read_text(encoding="utf-8")
    assert not [z for z in text.splitlines() if z.split(" = ")[0] in ZUSATZFELDER]


def test_konfiguration(tmp_path):
    c = Config.from_toml(ROOT / "configs/taxa_kinneret.toml")
    assert flache_einstellungen(c)["sampler.modell"] == "taxa"
    write_toml(c, tmp_path / "c.toml")
    assert Config.from_toml(tmp_path / "c.toml") == c
    assert Config.from_dict({"sampler": {"modell": "taxa"}}).sampler.recent_temp_mean == 18.67
    for falsch in ({"modell": "taxa", "recent_temp_mean": 11.09}, {"modell": "taxa", "recent_temp_mean": "daten"},
                   {"modell": "x"}):
        with pytest.raises(ValueError):
            Config.from_dict({"sampler": falsch})


def test_kompletter_lauf(tmp_path):
    from kinneret_recon.pipeline import execute

    c = Config(output_dir=str(tmp_path / "lauf"), sampler=cfg(sample_length=4_000, burn_in=1_000, thin=10, n_chains=2))
    run = execute(c, ROOT, log=lambda *_: None)
    kopf = (tmp_path / "lauf/rekonstruktion_alter.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "T_ANN_q50" in kopf and "anteil_Pistacia_median" in kopf and "T_DJF" not in kopf
    assert (tmp_path / "lauf/bericht.html").exists() and len(run.config.sampler.taxa_tf_sha256) == 64
