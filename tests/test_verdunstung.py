"""Verdunstung: Einheiten und Budyko-Kurve, ohne die lokalen CRU-Dateien pruefbar."""

import gzip
import hashlib

import numpy as np
import pytest

from kinneret_recon import taxa_karten as tk
from kinneret_recon import verdunstung as v


def test_jahressumme_rechnet_tage_um():
    np.testing.assert_allclose(v.jahressumme(np.ones((12, 2)), 1961), [365, 365])
    np.testing.assert_allclose(v.jahressumme(np.ones((48, 1)), 1961), [365.25])  # 1964 ist ein Schaltjahr
    juli = np.zeros((12, 1))
    juli[6] = 2.0
    np.testing.assert_allclose(v.jahressumme(juli, 1961), [62])
    with pytest.raises(ValueError, match="ganze Jahre"):
        v.jahressumme(np.ones((13, 1)), 1961)


def test_verdunstungsanteil():
    x = np.linspace(0, 50, 501)
    a = v.verdunstungsanteil(x)
    assert a[0] == 0 and (np.diff(a) > 0).all() and a[-1] < 1
    assert (a <= np.minimum(x, 1) + 1e-12).all()  # nie mehr als Wasserangebot oder Bedarf


@pytest.mark.parametrize("einheit", ["mm/day", "mm/month"])
def test_pet_je_zelle(tmp_path, monkeypatch, einheit):
    from scipy.io import netcdf_file

    monkeypatch.setattr(v, "PET_DATEIEN", {})
    for d, wert in (("1961.1970", 1.0), ("1971.1980", 3.0)):
        roh = tmp_path / "x.nc"
        with netcdf_file(str(roh), "w") as nc:
            for n, x in (("time", np.arange(120.0)), ("lat", np.array([30.25, 30.75])), ("lon", np.array([35.25, 35.75]))):
                nc.createDimension(n, len(x))
                nc.createVariable(n, "f4", (n,))[:] = x
            pet = nc.createVariable("pet", "f4", ("time", "lat", "lon"))
            pet[:] = wert
            pet[:, 0, 0] = 9.96921e36
            pet.units = einheit
        name = f"cru_ts4.00.{d}.pet.dat.nc.gz"
        (tmp_path / name).write_bytes(gzip.compress(roh.read_bytes()))
        v.PET_DATEIEN[name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    k = tk.Karten(np.array([30.25, 30.75]), np.array([35.25, 35.75]), *[None] * 6)
    if einheit != "mm/day":
        with pytest.raises(ValueError, match="Einheit"):
            v.pet_je_zelle(k, tmp_path)
        return
    a = v.pet_je_zelle(k, tmp_path)
    assert np.isnan(a[0]) and a[1] == pytest.approx((3652 + 3 * 3653) / 20)  # Schaltjahre 1964, 1968; 1972, 1976, 1980
    v.PET_DATEIEN[name] = "0" * 64
    with pytest.raises(ValueError, match="Pruefsumme"):
        v.pet_je_zelle(k, tmp_path)
