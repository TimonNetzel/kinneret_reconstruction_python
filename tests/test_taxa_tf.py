"""Transferfunktionen je Pollentyp: ohne die lokalen Kartendaten pruefbar (kuenstliche Karten)."""

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import check_grad

from kinneret_recon import taxa_karten as tk
from kinneret_recon import taxa_tf as tf

ROOT = Path(__file__).resolve().parents[1]
ZUORDNUNG = ROOT / "data/taxa/zuordnung_kinneret.toml"
MODELL = ROOT / tf.MODELL_DATEI


@pytest.fixture(scope="module")
def td():
    """Kuenstliche Welt: T faellt nach Norden, P unabhaengig; Nische um 15 Grad C, 700 mm."""
    rng = np.random.default_rng(1)
    la, lo = (a.ravel() for a in np.meshgrid(np.arange(30.25, 70, 1.0), np.arange(-9.75, 60, 1.0), indexing="ij"))
    t = 30 - 0.6 * (la - 30) + rng.normal(0, 2, la.size)
    p = 100 + 1400 * rng.random(la.size)
    nische = np.exp(-0.5 * ((t - 15) / 3) ** 2 - 0.5 * ((p - 700) / 200) ** 2)
    y = rng.random(la.size) < nische
    klein = (np.abs(la - 31) < 2) & (np.abs(lo - 35) < 2)
    selten = np.zeros(la.size, bool)
    selten[:4] = True
    k = tk.Karten(la, lo, t, p, np.array(["Nische", "Klein", "Selten"]), np.stack([y, klein, selten], 1),
                  np.array([y.sum(), klein.sum(), 4]), np.array([False, True, False]))
    return tf.Trainingsdaten.aus(k)


def test_kuenstliche_absenzen_nur_in_leeren_klassen(td):
    t, p = td.karten.temp, td.karten.pann
    at, ap = tf.kuenstliche_absenzen(t, p, n=20)
    rt, w = np.ptp(t) * 0.1, np.sqrt(p)
    et = np.linspace(t.min() - rt, t.max() + rt, 21)
    ew = np.linspace(max(w.min() - np.ptp(w) * 0.1, 0), w.max() + np.ptp(w) * 0.1, 21)
    belegt = np.histogram2d(t, w, [et, ew])[0] > 0
    assert len(at) == (~belegt).sum() > 0
    assert not belegt[np.digitize(at, et) - 1, np.digitize(np.sqrt(ap), ew) - 1].any()


def test_folds_mit_abstand(td):
    k = td.karten
    xyz = tf._xyz(k.lat, k.lon)
    for f, tr in enumerate(td.training):
        te = td.fold == f
        assert te.any() and not te[tr].any()
        km = 6371 * 2 * np.arcsin(np.linalg.norm(xyz[tr][:, None] - xyz[te][None], axis=2).min() / 2)
        assert km > tf.PUFFER_KM


@pytest.mark.parametrize("verfahren", tf.VERFAHREN)
def test_nische_wird_gefunden(td, verfahren):
    y = td.maske(["Nische"])
    lo, mi, hi = tf.quantile(tf.raster(verfahren, td.anpassen(verfahren, y), td.norm)).T
    assert lo[0] < 15 < hi[0] and lo[1] < 700 < hi[1]
    assert abs(mi[0] - 15) < 2 and abs(mi[1] - 700) < 150
    if verfahren == "glm":
        b = tf.bewerten(td, verfahren, y)
        assert b["auc"] > 0.85 and tf.brauchbar(b)


def test_glm_hat_immer_ein_maximum():
    rng = np.random.default_rng(3)
    for q in rng.normal(0, 4, (200, 6)):
        b = tf._glm_koeffizienten(q)
        assert b[3] < 0 and b[4] < 0 and 4 * b[3] * b[4] > b[5] ** 2


def test_glm_gradient(td, monkeypatch):
    """Der an minimize uebergebene Gradient stimmt mit Differenzenquotienten ueberein."""
    gefangen = {}
    original = tf.minimize
    monkeypatch.setattr(tf, "minimize", lambda f, x0, **kw: gefangen.update(f=f) or original(f, x0, **kw))
    y = td.maske(["Nische"]).astype(float)
    for fit in (tf._fit_glm, tf._fit_nnet):
        fit(td.z[::20], y[::20], td.flaeche[::20])
        f = gefangen["f"]
        x = np.random.default_rng(0).normal(0, 0.5, 6 if fit is tf._fit_glm else 4 * tf.N_HIDDEN + 1)
        assert check_grad(lambda q: f(q)[0], lambda q: f(q)[1], x) < 1e-3 * (1 + np.linalg.norm(f(x)[1]))


def test_status(td):
    assert tf.status(td, ()) == "keine Karte"
    assert tf.status(td, ("Klein",)) == "nur Levante-Teilkarte"
    assert tf.status(td, ("Selten",)) == "zu wenige Zellen"
    assert tf.status(td, ("Nische", "Klein")) == "ok"
    with pytest.raises(KeyError):
        tf.status(td, ("nische",))


def test_rdata_karten_lesen(tmp_path):
    form = (3, 4, 5)
    a = np.random.default_rng(0).integers(0, 2, form).astype(float)
    a[:, 0, 0] = np.nan
    namen = ["Olea europaea", "Olea Europaea", "x"]
    roh = b"RDX3\nKopf" + struct.pack(">ii", 14, a.size) + a.astype(">f8").tobytes() + b"attr" \
        + struct.pack(">ii", 16, 3) + b"".join(struct.pack(">ii", 0x40009, len(n)) + n.encode() for n in namen)
    pfad = tmp_path / "k.rdata"
    pfad.write_bytes(gzip.compress(roh))
    karten, gelesen = tk.lies_rdata_karten(pfad, form)
    assert gelesen == namen
    np.testing.assert_array_equal(karten, np.where(np.isnan(a), -1, a))


def test_zuordnung_deckt_alle_kinneret_taxa_ab():
    kern = np.load(ROOT / "data/in/core_data.npz")["taxa_names"]
    assert {t.name for t in tf.lade_zuordnung(ZUORDNUNG)} == set(kern)


def test_gespeicherte_transferfunktionen():
    d = np.load(MODELL)
    typen = {t.name: " + ".join(t.karten) for t in tf.lade_zuordnung(ZUORDNUNG)}
    assert [typen[n] for n in d["pollentyp"]] == list(d["karten"])  # passt zur aktuellen Zuordnung
    norm = tf.Normierung(*d["normierung"])
    for p, l in zip(d["parameter"], d["log_l"]):
        soll = tf.raster(str(d["verfahren"]), p, norm, d["temp"], d["pann"])
        np.testing.assert_allclose(l, soll, rtol=1e-5, atol=1e-6)
        assert np.isfinite(l).all() and (l <= 0).all()
