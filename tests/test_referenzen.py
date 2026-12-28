"""Vergleichsreihen als Klima-Referenzen (Modell R2): Daten, Stuetzstellen, Likelihood, Prior und Konfiguration."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from kinneret_recon import _core, sampler
from kinneret_recon.config import Config, Referenz, SamplerConfig
from kinneret_recon.data import load_inputs
from kinneret_recon.katalog import flache_einstellungen
from kinneret_recon.model import build_setup
from kinneret_recon.pipeline import write_toml
from kinneret_recon.referenzen import baue_reihe, datei_hash, lies_reihe, zufallsreihe

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/taxa_multiproxy_kinneret.toml"


@pytest.fixture(scope="module")
def cfg():
    return dataclasses.replace(Config.from_toml(CONFIG).sampler, sample_length=60_000, burn_in=15_000, thin=10, n_chains=2)


@pytest.fixture(scope="module")
def setup(cfg):
    return build_setup(load_inputs(ROOT / "data/in"), cfg, ROOT)


def test_daten():
    """Stichproben gegen die Quelldateien und aufsteigende Alter."""
    for name, n, erste in (("soreq_grant2012", 2565, (0, -4.67)), ("soreq_barmatthews2003", 1390, (0, -5.25)),
                           ("medstack_wang2010", 5331, (0, 0.45))):
        t, v = lies_reihe(ROOT / f"data/proxy/{name}.csv")
        assert len(t) == n and (t[0], v[0]) == erste and np.all(np.diff(t) >= 0) and np.all(np.isfinite(v))
    np.testing.assert_allclose(v[:10], [0.45, 0.19, -0.12, -0.10, -0.10, -0.27, -0.20, -0.57, -0.67, -0.69])


def test_stuetzstellen(setup):
    alter = setup.inputs.age
    (soreq, med), (ap,) = setup.reihen, setup.nur_vergleich
    assert (len(ap.alter), len(soreq.alter), len(med.alter)) == (26, 37, 10)
    np.testing.assert_allclose(med.anzahl, 1)  # Medstack: nur echte Punkte, nichts interpoliert
    t, v = lies_reihe(ROOT / soreq.ref.datei)
    for i in (0, 7, 36):
        m = abs(t - soreq.alter[i]) <= 125
        m &= t < soreq.alter[i] + 125
        assert soreq.wert[i] == pytest.approx(v[m].mean()) and soreq.anzahl[i] == m.sum()
        a = alter[soreq.von[i]:soreq.bis[i]]
        assert a.min() >= max(soreq.alter[i] - 125, 0) and a.max() < soreq.alter[i] + 125
    assert ap.alter.min() == 6500 and alter[ap.von[0]] >= 6500
    # Verschiebung der Chronologie
    s = baue_reihe(dataclasses.replace(soreq.ref, versatz=250), alter, setup.ap_age, ROOT)
    assert s.alter[0] == 250  # am juengsten Punkt fehlen jetzt Messwerte
    np.testing.assert_allclose(s.wert, soreq.wert[:-1])


@pytest.mark.parametrize("gap", [None, [1, 1, 3, 1, 2, 1, 1, 4]])
def test_likelihood(gap):
    """Kern gegen dichte Rechnung: y ~ N(mu + tau s z, tau^2 (1 - rho) R), ueber mu flach integriert."""
    rng, n = np.random.default_rng(3), 8
    gap = np.ones(n) if gap is None else np.array(gap, float)
    y, x = rng.normal(size=n), rng.normal(size=2 * n)
    y = (y - y.mean()) / y.std()
    ref = dict(pann=True, sign=-1.0, y=y, gap=gap, rho_a=3.0, rho_b=3.0, **{"from": np.arange(0, 2 * n, 2), "to": np.arange(2, 2 * n + 1, 2)})
    z = x.reshape(n, 2).mean(1)
    z = (z - z.mean()) / z.std()
    zeit, diff = np.cumsum(gap), []
    for rho, phi, tau in ((0.5, 0.5, 1.0), (0.1, 0.95, 1.7), (0.9, 0.2, 0.4), (0.3, 0.7, 3.0)):
        cov = tau**2 * (1 - rho) * phi ** abs(zeit[:, None] - zeit)
        r, inv, e = y + tau * np.sqrt(rho) * z, np.linalg.inv(cov), np.ones(n)
        ll = -0.5 * np.linalg.slogdet(cov)[1] - 0.5 * np.log(e @ inv @ e) - 0.5 * (r @ inv @ r - (e @ inv @ r) ** 2 / (e @ inv @ e))
        diff.append(_core.reference_log_lik(ref, x, rho, phi, np.log(tau)) - ll)
    np.testing.assert_allclose(diff, diff[0], atol=1e-9)
    # Lage und Einheit der Rekonstruktion sind ohne Einfluss, ihre Richtung nicht
    f = lambda x: _core.reference_log_lik(ref, x, 0.5, 0.5, 0.0)
    assert f(5 + 3 * x) == pytest.approx(f(x)) and f(-x) != pytest.approx(f(x))
    assert f(np.ones(2 * n)) == -np.inf


def test_zielverteilung_im_lauf(setup, cfg):
    """Die im Lauf mitgefuehrte Zielverteilung entspricht der direkten Rechnung aus den gespeicherten Groessen."""
    post = sampler.run(setup, dataclasses.replace(cfg, sample_length=4_000, burn_in=1_000, taxa_prior="fixed",
                                                  weights_proposal="dirichlet", use_taxa_prior=False), 2)
    c, w, k = post.tf_sample[0], post.taxa_weights[0], setup.num_taxa
    ohne = {a: b for a, b in setup.core_model().items() if a != "refs"}
    opt = dict(use_ap=False, use_taxa_prior=False)
    diff = []
    for i in range(50, 400, 25):
        lt = _core.evaluate_state(ohne, opt, w[i], c[i])["log_target"]
        q = setup.taxa_spectrum_age * w[i]
        q /= q.sum(axis=1, keepdims=True)
        for r, (rho, phi, tau) in zip(setup.reihen, post.ref_par[0, i]):
            x = q @ (c[i, k:] if r.ref.groesse == "P" else c[i, :k])
            lt += _core.reference_log_lik(r.core(), x, rho, phi, np.log(tau))
            lt += 3 * np.log(rho) + 3 * np.log1p(-rho) + np.log(phi) + np.log1p(-phi)
        diff.append(lt - post.log_target[0, i])
    assert np.ptp(post.log_target[0]) > 1
    np.testing.assert_allclose(diff, 0, atol=1e-6)


def test_nur_vergleich(setup, cfg):
    """Eine nur gezeigte Reihe aendert die Ketten nicht; benutzt veraendert sie die Zielverteilung."""
    kurz = dataclasses.replace(cfg, sample_length=2_000, burn_in=500)
    lauf = lambda refs: (lambda c: sampler.run(build_setup(load_inputs(ROOT / "data/in"), c, ROOT), c))(
        dataclasses.replace(kurz, referenzen=refs))
    mit = lauf(cfg.referenzen)
    np.testing.assert_array_equal(mit.log_target, lauf(cfg.referenzen[:2]).log_target)
    benutzt = lauf(cfg.referenzen[:2] + (dataclasses.replace(cfg.referenzen[2], nur_vergleich=False),))
    assert benutzt.ref_par.shape[2] == 3 and not np.array_equal(mit.log_target, benutzt.log_target)


def test_korrelation(setup):
    """korrelation() ist positiv, wenn die Reihe der Rekonstruktion in der erwarteten Richtung folgt."""
    r = setup.reihen[0]
    x = np.linspace(0, 1, len(setup.inputs.age))
    z = r.mittel(x)
    assert dataclasses.replace(r, wert=-z).korrelation(x) == pytest.approx(1)  # vorzeichen -1
    y = zufallsreihe(z, r.core()["gap"], -1, 0.999, 0.5, np.random.default_rng(1))
    assert dataclasses.replace(r, wert=y).korrelation(np.stack([x, -x]))[0] > 0.95


def test_konfiguration(tmp_path, cfg):
    c = Config.from_toml(CONFIG)
    assert [r.name for r in c.sampler.referenzen] == ["Soreq", "Medstack", "Baumpollen"]
    write_toml(c, tmp_path / "c.toml")
    assert Config.from_toml(tmp_path / "c.toml") == c
    assert len(flache_einstellungen(c)["sampler.referenzen"]) == 3
    assert "sampler.referenzen" not in flache_einstellungen(Config())
    basis = dict(modell="taxa", use_ap=False)
    for falsch in ([dict(name="a", groesse="X")], [dict(name="a", vorzeichen=0)], [dict(name="a", von=5, bis=1)],
                   [dict(name="a"), dict(name="a")]):
        with pytest.raises(ValueError):
            Config.from_dict({"sampler": {**basis, "referenzen": falsch}})
    with pytest.raises(ValueError, match="doppelt"):  # Baumpollenkurve zweimal
        Config.from_dict({"sampler": {"modell": "taxa", "referenzen": [dict(name="a")]}})
    with pytest.raises(ValueError):
        dataclasses.replace(Config(), sampler=SamplerConfig(kernel="legacy", n_chains=1, referenzen=(Referenz("a", datei="x"),))).validate()


def test_pruefsumme(setup):
    r = setup.reihen[0].ref
    alter = setup.inputs.age
    baue_reihe(dataclasses.replace(r, sha256=datei_hash(ROOT / r.datei)), alter, setup.ap_age, ROOT)
    with pytest.raises(ValueError, match="Pruefsumme"):
        baue_reihe(dataclasses.replace(r, sha256="0" * 64), alter, setup.ap_age, ROOT)


def test_kompletter_lauf(tmp_path):
    from kinneret_recon.pipeline import execute
    from kinneret_recon.sampler import Posterior

    c = Config.from_toml(CONFIG)
    c = dataclasses.replace(c, output_dir=str(tmp_path / "lauf"), sampler=dataclasses.replace(
        c.sampler, sample_length=4_000, burn_in=1_000, thin=10, n_chains=2))
    run = execute(c, ROOT, log=lambda *_: None)
    assert {"rho[Soreq]", "phi[Medstack]"} <= {z["parameter"] for z in run.summary}
    assert Posterior.load(tmp_path / "lauf/posterior.npz").ref_par.shape == (2, 400, 2, 3)
    assert all(len(r.sha256) == 64 for r in run.config.sampler.referenzen if r.datei)
    text = (tmp_path / "lauf/bericht.html").read_text(encoding="utf-8")
    assert "Medstack" in text and "nicht benutzt" in text and (tmp_path / "lauf/plots/vergleichsreihen.png").exists()
