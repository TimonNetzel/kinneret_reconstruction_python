"""Zweiter Standort Birkat Ram: Register, Konfiguration, Umwandlung der Rohdaten. Die Kerndaten liegen nur lokal."""

import dataclasses
import importlib.util
import tomllib
from pathlib import Path

import numpy as np
import pytest

from kinneret_recon.config import Config
from kinneret_recon.cru import CruData, PriorSettings, recent_prior
from kinneret_recon.data import load_inputs
from kinneret_recon.katalog import standort
from kinneret_recon.model import build_setup
from kinneret_recon.taxa_modell import ortsname

ROOT = Path(__file__).resolve().parents[1]
LOKAL = ROOT / "_local_data/birkat_ram"
spec = importlib.util.spec_from_file_location("birkat_ram_daten", ROOT / "tools/birkat_ram_daten.py")
daten = importlib.util.module_from_spec(spec)
spec.loader.exec_module(daten)


@pytest.fixture(scope="module")
def cfg():
    return Config.from_toml(ROOT / "configs/taxa_multiproxy_birkat_ram.toml")


def test_konfiguration_wie_kinneret(cfg):
    """Nur Klimaanker, Typenauswahl und Schritt der Baumpollenkurve weichen vom Kinneret-Hauptlauf ab."""
    k = Config.from_toml(ROOT / "configs/taxa_multiproxy_kinneret.toml").sampler
    b = cfg.sampler
    abweichend = {f.name for f in dataclasses.fields(k) if getattr(k, f.name) != getattr(b, f.name)}
    assert abweichend == {"taxa", "recent_temp_mean", "recent_pann_mean", "recent_pann_sd", "referenzen"}
    assert set(k.taxa) - set(b.taxa) == {"Sarcopoterium spinosum type"} and set(b.taxa) < set(k.taxa)
    assert k.referenzen[:2] == b.referenzen[:2]
    assert dataclasses.replace(k.referenzen[2], schritt=500) == b.referenzen[2]


def test_klimaanker(cfg):
    st = standort("birkat_ram", ROOT)
    assert st.biome == () and st.elevation_m == 940.0
    r = recent_prior(CruData.load(st.cru_pfad(ROOT)), PriorSettings.fuer_standort(st, temperatur="ann"))
    s = cfg.sampler
    np.testing.assert_allclose([r.temp_mean, r.temp_sd], [s.recent_temp_mean, s.recent_temp_sd], atol=0.006)
    np.testing.assert_allclose([r.pann_mean, r.pann_sd], [s.recent_pann_mean, s.recent_pann_sd], atol=0.06)


def test_zuordnung(cfg):
    with open(ROOT / "data/taxa/zuordnung_birkat_ram.toml", "rb") as f:
        z = {t["name"]: t for t in tomllib.load(f)["pollentyp"]}
    assert {n for n, t in z.items() if t["bestaetigt"]} == set(cfg.sampler.taxa)  # vom Autor am 01.01.2027; die uebrigen gehen nicht ein
    assert all({"spalten_komposit", "spalten_epd", "spalten_2010"} <= set(z[n]) for n in cfg.sampler.taxa)
    assert "spalten_komposit" not in z["Sarcopoterium spinosum type"]


def test_ortsname(tmp_path):
    assert ortsname(ROOT / "data/in") == "See Genezareth" and ortsname(ROOT / "data/birkat_ram") == "Birkat Ram"
    assert ortsname(tmp_path) == tmp_path.name


def test_zaehlungen(tmp_path):
    p = tmp_path / "z.csv"
    p.write_text('depth,Aster,Aster ,,AP,NAP\n"2,5",1,2,9,30,70\n8.5,4,,9,20,60\n\n', encoding="utf-8")
    t, sp = daten.lies_zaehlungen(p)
    np.testing.assert_array_equal(t, [2.5, 8.5])
    np.testing.assert_array_equal(sp["Aster"], [3, 4])  # gleichnamige Spalten addiert, unbenannte uebergangen
    k = daten.kerndaten(t, sp, [dict(name="A", x=["Aster"]), dict(name="B")], "x")
    np.testing.assert_allclose(k["taxa_spectrum_depth"], [[0.03, 0.97], [0.05, 0.95]])
    np.testing.assert_allclose(k["ap_depth"], [30, 25])


def test_altersmodell(tmp_path):
    """Kuenstlicher Bacon-Lauf mit bekannten Sedimentationsraten."""
    K, dicke, rng = 40, 5.0, np.random.default_rng(1)
    rate = rng.normal(10, 0.3, (4000, 1)) * np.ones(K)  # Jahre je cm
    o = np.column_stack([np.full(4000, -57.0), rate, np.full(4000, 0.5), np.zeros(4000)])
    np.savetxt(tmp_path / "age_depth_40.out", o)
    (tmp_path / "age_depth_40.bacon").write_text(f"Bacon 0: FixT, {K},  -72,  1e+06,  -56,  -58,  2.8,  1.2,  1.5,  0.05, 1, {1 + K * dicke:g}, 7;\n")
    stuetz, alter = daten.lies_bacon(tmp_path, 40)
    assert (stuetz[0], stuetz[-1], len(stuetz)) == (1, 201, 41)
    np.testing.assert_allclose(daten.alter_der_tiefe(53.5, stuetz, alter)[:, 0], -57 + 52.5 * rate[:, 0], rtol=1e-6)
    x = daten.tiefe_des_alters(900.0, stuetz, alter)
    np.testing.assert_allclose(x, 1 + 957 / rate[:, 0], rtol=1e-6)
    am = daten.altersmodell(np.arange(2.5, 150, 5), stuetz, alter)
    d = am["depth_given_age"]
    assert am["age_regular"][0] == -50 and am["age_regular"][-1] <= am["age_mean"].max()  # endet mit der untersten Probe
    np.testing.assert_allclose(d.sum(axis=1), 1)
    i, raster = list(am["age_regular"]).index(900.0), 2.5 + np.arange(d.shape[1])
    assert (d[i] * raster).sum() == pytest.approx(x.mean(), abs=0.05)
    assert np.sqrt((d[i] * (raster - x.mean()) ** 2).sum()) == pytest.approx(x.std(), rel=0.1)


def test_baumpollen_ohne_olea(monkeypatch):
    monkeypatch.chdir(ROOT)
    s = importlib.util.spec_from_file_location("standort_vergleich", ROOT / "tools/standort_vergleich.py")
    vergleich = importlib.util.module_from_spec(s)
    s.loader.exec_module(vergleich)
    # 20 von 100 Pollen sind Olea, 30 andere Baeume: ohne Olea 30 von 80, nicht 30 von 100
    inp = dataclasses.replace(load_inputs(ROOT / "data/in"), ap_depth=np.array([50.0]), taxa_counts_depth=np.array([[0.2, 0.3, 0.5]]),
                              taxa_names=np.array(["Olea europaea", "Quercus", "Uebrige Pollentypen"]))
    np.testing.assert_allclose(vergleich.baumpollen_ohne_olea(inp), 37.5)
    np.testing.assert_allclose(vergleich.baumpollen_ohne_olea(inp, neue_summe=False), 30)
    kinneret = load_inputs(ROOT / "data/in")
    neu, alt = (vergleich.baumpollen_ohne_olea(kinneret, x) for x in (True, False))
    assert (neu >= alt - 1e-9).all() and neu.max() <= 100


@pytest.mark.skipif(not (LOKAL / "core_data.npz").is_file(), reason="Kerndaten von Birkat Ram liegen nur lokal")
def test_kerndaten(cfg):
    inp = load_inputs(LOKAL)
    np.testing.assert_allclose(inp.taxa_counts_depth.sum(axis=1), 1)
    assert len(inp.depth) == 145 and (inp.depth.min(), inp.depth.max()) == (2.5, 703)
    # Chronologie der Literatur: rund 6500 Jahre bei 539 cm (Neumann u. a. 2007)
    assert inp.age_mean[inp.depth == 539][0] == pytest.approx(6459, abs=5)
    setup = build_setup(inp, cfg.sampler, ROOT)
    assert setup.num_taxa == 8 and 0.1 < setup.abdeckung.min() < setup.abdeckung.max() < 1
    assert [len(r.alter) for r in setup.reihen + setup.nur_vergleich] == [37, 10, 6]
