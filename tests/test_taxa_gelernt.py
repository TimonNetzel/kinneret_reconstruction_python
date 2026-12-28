"""Gelerntes Vorwissen des Taxon-Modells (docs/taxa_gelernt.md, Gl. 3 bis 5), nur mit kuenstlichen Proben."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from kinneret_recon import _core, sampler
from kinneret_recon import taxa_gelernt as tg
from kinneret_recon.config import CRU_PRIOR_50KM_TANN, Config, SamplerConfig
from kinneret_recon.data import load_inputs
from kinneret_recon.model import build_setup
from kinneret_recon.pipeline import write_toml
from kinneret_recon.taxa_modell import TaxaTf, tf_hash

ROOT = Path(__file__).resolve().parents[1]
TF = "data/taxa/transferfunktionen.npz"
T, P = np.linspace(-15, 35, 101), np.linspace(5, 2505, 101)


def glocken_tf(mitte):
    return TaxaTf(tuple(f"t{k}" for k in range(len(mitte))), np.array(
        [-0.5 * ((T[None] - t) / 5) ** 2 - 0.5 * ((P[:, None] - p) / 400) ** 2 for t, p in mitte]), T, P)


def kuenstlich(rng, K=6, n=800, sigma=((4.0, 60.0), (60.0, 150.0**2))):
    """Proben aus Gl. 3 mit bekannten c, w und Sigma."""
    mitte = np.column_stack([rng.uniform(2, 14, K), rng.uniform(500, 1300, K)])
    w, c = rng.dirichlet(np.full(K, 2.0)), mitte + rng.normal(size=(K, 2)) * (3, 200)
    a = rng.dirichlet(np.full(K, 0.4), n)
    a[a < 0.02] = 0
    x = (a * w) @ c / (a @ w)[:, None]
    return glocken_tf(mitte), a, x + rng.multivariate_normal([0, 0], sigma, n), w, c


def test_dichte_und_gradient():
    """Kern gegen eine unabhaengige Rechnung (Gl. 4 mit Jacobi-Termen) und gegen Differenzenquotienten."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.special import expit
    from scipy.stats import gamma, multivariate_normal, norm

    rng = np.random.default_rng(0)
    tf, a, klima, *_ = kuenstlich(rng, n=60)
    g, K = rng.random(60), 6
    for cfg in (tg.Lernconfig(), tg.Lernconfig(alpha=3.0, staerke_karten=4.0)):
        m, diff = tg.lernmodell(tf, a, klima, g, cfg), []
        for _ in range(4):
            q = np.r_[rng.normal(0, 0.7, 3 * K), 1.2, 5.3, 0.3, [rng.normal()] * (cfg.alpha is None)]
            u, z, (st, sp, r) = q[:2 * K].reshape(K, 2), q[2 * K:3 * K], (np.exp(q[3 * K]), np.exp(q[3 * K + 1]), np.tanh(q[3 * K + 2]))
            c, y, al = m["lo"] + (m["hi"] - m["lo"]) * expit(u), np.exp(z), np.exp(q[-1]) if cfg.alpha is None else cfg.alpha
            x = (a * y) @ c / (a @ y)[:, None]
            lp = g @ multivariate_normal([0, 0], [[st**2, r * st * sp], [r * st * sp, sp**2]]).logpdf(klima - x)
            lp += cfg.staerke_karten * sum(RegularGridInterpolator((P, T), l)(ck[::-1])[0] for l, ck in zip(tf.log_l, c))
            lp += np.log(expit(u) * expit(-u)).sum() + (gamma.logpdf(y, al) + z).sum()
            lp += norm.logpdf(st, 0, 5) + norm.logpdf(sp, 0, 500) + q[3 * K] + q[3 * K + 1] + np.log(1 - r**2)
            lp += norm.logpdf(np.log(al)) if cfg.alpha is None else 0
            wert, grad = _core.lern_dichte(m, q)
            diff.append(wert - lp)
            h = 1e-5 * np.eye(len(q))
            num = np.array([(_core.lern_dichte(m, q + e)[0] - _core.lern_dichte(m, q - e)[0]) / 2e-5 for e in h])
            np.testing.assert_allclose(grad, num, atol=1e-6 * abs(num).max())
        np.testing.assert_allclose(diff, diff[0], atol=1e-7)


def test_nur_prior():
    """Fast ohne Gewicht der Proben bleiben Karten, Dirichlet und Prior von Sigma."""
    tf, a, klima, *_ = kuenstlich(np.random.default_rng(1), n=20)
    r = tg.lerne(tf, a, klima, np.full(20, 1e-12), tg.Lernconfig(alpha=1.5, n_keep=4000))
    K = 6
    np.testing.assert_allclose(r.w.mean((0, 1)), np.full(K, 1 / K), atol=0.01)
    np.testing.assert_allclose(r.w.var((0, 1)), np.full(K, (K - 1) / K**2 / (1.5 * K + 1)), rtol=0.12)
    assert r.s[..., 0].mean() == pytest.approx(5 * np.sqrt(2 / np.pi), rel=0.05)
    for k in range(K):  # gestutzte Glocke der Karte
        t = np.linspace(r.lo[k, 0], r.hi[k, 0], 2001)
        d = np.exp(-0.5 * ((t - (r.lo[k, 0] + r.hi[k, 0]) / 2) / 5) ** 2)
        assert r.c[..., k, 0].mean() == pytest.approx(t @ d / d.sum(), abs=0.5)
        assert r.c[..., k, 0].std() == pytest.approx(np.sqrt(((t - t @ d / d.sum()) ** 2) @ d / d.sum()), rel=0.08)


def test_wiederfinden():
    """Bekannte Klimawerte, Gewichte und Ortsabweichung; Konvergenz; Speichern und Laden."""
    rng = np.random.default_rng(5)
    tf, a, klima, w, c = kuenstlich(rng)
    r = tg.lerne(tf, a, klima, np.ones(len(a)), tg.Lernconfig(n_warm=600, n_keep=600))
    assert max(d["rhat"] for d in r.diagnose()) < 1.02 and sum(r.meta["divergent"]) < 10
    np.testing.assert_allclose(r.w.mean((0, 1)), w, atol=4 * r.w.std((0, 1)).max())
    z = (r.c.mean((0, 1)) - np.clip(c, r.lo, r.hi)) / r.c.std((0, 1))
    assert abs(z).max() < 4.5
    assert r.s[..., 0].mean() == pytest.approx(2, rel=0.1) and r.s[..., 1].mean() == pytest.approx(150, rel=0.1)
    b = r.ortsabweichung(rng).reshape(-1, 2)
    np.testing.assert_allclose(np.cov(b.T), [[4, 60], [60, 150**2]], rtol=0.35)


def test_zellgewichte_und_auswahl(tmp_path):
    ort = np.array([[50.1, 8.1], [50.4, 8.3], [50.6, 8.1], [50.2, 8.4]])
    np.testing.assert_allclose(tg.zellgewichte(ort), [1 / 3, 1 / 3, 1, 1 / 3])
    w = np.array([[[0.5, 0.3, 0.2]]])
    g = tg.Gelernt(("a", "b", "c"), w, np.array([[[[1.0, 10], [2, 20], [4, 40]]]]), np.array([[[1.0, 2, 0, 1]]]), np.zeros((1, 1)), np.zeros((3, 2)),
                   np.ones((3, 2)), dict(x=1))
    np.testing.assert_allclose(g.schaetze(["c", "a"], [0.5, 0.2]), [[[(0.1 * 4 + 0.1 * 1) / 0.2, 25]]])
    g.speichere(tmp_path / "g.npz")
    h = tg.Gelernt.lade(tmp_path / "g.npz")
    assert h.namen == g.namen and h.meta == g.meta and np.array_equal(h.c, g.c)
    with pytest.raises(ValueError, match="kein gelerntes"):
        g.auswahl(["a", "d"])


def test_ankerterm():
    """Integrierter Anker gegen zweidimensionale Quadratur; Ziehungen folgen derselben Verteilung."""
    from scipy.stats import gamma, multivariate_normal, norm

    class Anker:
        temp_mean, temp_sd, pann_shape, pann_rate = 12.9, 1.2, 200.0, 200 / 692

    x0, s = np.array([[9.0, 900.0], [14.0, 500.0]]), np.array([[2.0, 250.0, 0.4, 1], [0.5, 60.0, -0.3, 1]])
    t, p = np.linspace(0, 25, 600), np.linspace(300, 1200, 900)
    tt, pp = np.meshgrid(t, p, indexing="ij")
    n, rng = 20000, np.random.default_rng(0)
    for x, (st, sp, r, _) in zip(x0, s):
        d = (norm.pdf(tt, 12.9, 1.2) * gamma.pdf(pp, 200, scale=692 / 200)
             * multivariate_normal(x, [[st**2, r * st * sp], [r * st * sp, sp**2]]).pdf(np.stack([tt, pp], -1)))
        ll, c0 = tg.anker_term(np.tile(x, (n, 1)), np.tile([st, sp, r], (n, 1)), Anker, rng)
        assert ll[0] == pytest.approx(np.log(d.sum() * (t[1] - t[0]) * (p[1] - p[0])), abs=1e-3)
        m = [(tt * d).sum() / d.sum(), (pp * d).sum() / d.sum()]
        np.testing.assert_allclose((c0.mean(0) - m) / c0.std(0), 0, atol=0.03)
        kov = ((tt - m[0]) * (pp - m[1]) * d).sum() / d.sum()
        assert np.cov(c0.T)[0, 1] == pytest.approx(kov, abs=0.05 * c0.std(0).prod())


def test_reihenterm():
    """Gitter gegen die Likelihood im C++-Kern; b veraendert den Term nicht."""
    cfg = Config.from_toml(ROOT / "configs/taxa_multiproxy_kinneret.toml").sampler
    r = build_setup(load_inputs(ROOT / "data/in"), cfg, ROOT).reihen[0]
    t = tg.Reihenterm(r)
    x = np.random.default_rng(2).normal(500, 40, (3, 181)).cumsum(axis=1)
    g = t._gitter(t._z(x), np.full(3, 0.6125))
    kern = np.array([[_core.reference_log_lik(r.core(), y, rho, 0.6125, lt) for rho, lt in ((t.rho[8], t.log_tau[20]), (t.rho[30], t.log_tau[35]))] for y in x])
    d = np.column_stack([g[:, 8, 20] - t.log_prior[8], g[:, 30, 35] - t.log_prior[30]]) - kern
    np.testing.assert_allclose(d, d[0, 0], atol=1e-8)
    np.testing.assert_allclose(t(x + 300.0), t(x), atol=1e-6)
    par = t.ziehe(x, t(x), np.random.default_rng(0))
    assert par.shape == (3, 3) and (par > 0).all() and (par[:, :2] < 1).all()


def test_unabhaengiger_mh():
    """Mittel der Kette = Mittel der mit exp(log_l) gewichteten Stichproben; unmoegliche Stichproben kommen nie vor."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 20000))
    ll = np.where(x > 1.5, -np.inf, -0.5 * (x - 1) ** 2)
    idx, rate = tg.unabhaengiger_mh(ll, rng)
    y, g = np.take_along_axis(x, idx, 1), np.exp(ll)
    assert y.max() <= 1.5 and y.mean() == pytest.approx((x * g).sum() / g.sum(), abs=0.02) and (rate > 0.5).all()


@pytest.fixture(scope="module")
def kinneret(tmp_path_factory):
    """Lernt aus kuenstlichen Proben fuer die brauchbaren Kinneret-Pollentypen (lernt(g, **Lernconfig) -> Datei)."""
    ordner = tmp_path_factory.mktemp("gelernt")
    s = build_setup(load_inputs(ROOT / "data/in"), SamplerConfig(**CRU_PRIOR_50KM_TANN, modell="taxa"), ROOT)
    rng, K = np.random.default_rng(3), s.num_taxa
    a = rng.dirichlet(np.full(K, 0.4), 300)
    a[a < 0.02] = 0
    c = np.column_stack([s.tf_mu[:K], s.tf_mu[K:]])
    klima = a @ c / a.sum(1, keepdims=True) + rng.normal(size=(300, 2)) * (1.5, 100)

    def lernt(name, g, fest=None, **kw):
        r = tg.lerne(s.taxa_tf, a, klima, np.full(300, g), tg.Lernconfig(**kw))
        if fest:  # vorgegebene Ortsabweichung
            r.s[..., :3] = fest
        r.meta["taxa_tf_sha256"] = tf_hash(ROOT / TF)
        r.speichere(ordner / name)
        return str(ordner / name)

    return lernt


def test_ohne_proben_wie_bisheriges_modell(kinneret):
    """Ohne Proben und ohne Ortsabweichung ist Gl. 5 das bisherige Taxon-Modell; beide Sampler muessen uebereinstimmen."""
    inp = load_inputs(ROOT / "data/in")
    alt = SamplerConfig(**CRU_PRIOR_50KM_TANN, modell="taxa", sample_length=600_000, burn_in=100_000, thin=50)
    neu = dataclasses.replace(alt, taxa_gelernt=kinneret("prior.npz", 1e-12, fest=(0.05, 5.0, 0.0), n_keep=8000))
    erg = []
    for c in (alt, neu):
        s = build_setup(inp, c, ROOT)
        p = sampler.run(s, c)
        q = s.taxa_spectrum_age[::30] * p.pooled("taxa_weights")[:, None]
        q /= q.sum(2, keepdims=True)
        c_ = p.pooled("tf_sample")
        erg.append(np.concatenate([np.einsum("sak,sk->sa", q, x) for x in (c_[:, :s.num_taxa], c_[:, s.num_taxa:])], axis=1))
    assert p.meta["effektive_stichproben"] > 500
    sd = erg[0].std(0)
    np.testing.assert_allclose((erg[1].mean(0) - erg[0].mean(0)) / sd, 0, atol=0.15)
    np.testing.assert_allclose(erg[1].std(0) / sd, 1, atol=0.1)


def test_kompletter_lauf(kinneret, tmp_path):
    from kinneret_recon.pipeline import execute

    datei = kinneret("voll.npz", 1.0, n_warm=300, n_keep=300)
    c = Config.from_toml(ROOT / "configs/taxa_multiproxy_kinneret.toml")
    c = dataclasses.replace(c, output_dir=str(tmp_path / "lauf"), sampler=dataclasses.replace(c.sampler, taxa=(), taxa_gelernt=datei))
    run = execute(c, ROOT, log=lambda *_: None)
    assert {"b_T", "sigma_P", "rho[Soreq]"} <= {z["parameter"] for z in run.summary}
    assert run.posterior.ort.shape == (4, 300, 2) and len(run.config.sampler.taxa_gelernt_sha256) == 64
    # Klima = Summe(p c) + b, der Verlauf haengt nicht von b ab
    np.testing.assert_allclose(run.results.temp_age[:, 0], run.posterior.pooled("recent_temp"))
    assert "modernen Pollenproben" in (tmp_path / "lauf/bericht.html").read_text(encoding="utf-8")
    write_toml(run.config, tmp_path / "c.toml")
    assert Config.from_toml(tmp_path / "c.toml") == run.config
    wieder = execute(run.config, ROOT, log=lambda *_: None, reuse=tmp_path / "lauf")
    np.testing.assert_array_equal(wieder.results.temp_age_q, run.results.temp_age_q)
    for falsch in (dict(taxa_gelernt_sha256="0" * 64), dict(taxa_tf="data/taxa/transferfunktionen_djf.npz")):
        with pytest.raises(ValueError):
            build_setup(load_inputs(ROOT / "data/in"), dataclasses.replace(c.sampler, **falsch), ROOT)
    with pytest.raises(ValueError, match="taxa_gelernt"):
        Config.from_dict({"sampler": {"taxa_gelernt": "x.npz"}})
