"""Transferfunktionen je Pollentyp: ohne die lokalen Kartendaten pruefbar (kuenstliche Karten)."""

import gzip
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import check_grad

from kinneret_recon import gbif, pollenproben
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
    y = td.maske(tf.Auswahl(("Nische",)))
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
    y = td.maske(tf.Auswahl(("Nische",))).astype(float)
    for fit in (tf._fit_glm, tf._fit_nnet):
        fit(td.z[::20], y[::20], td.flaeche[::20])
        f = gefangen["f"]
        x = np.random.default_rng(0).normal(0, 0.5, 6 if fit is tf._fit_glm else 4 * tf.N_HIDDEN + 1)
        assert check_grad(lambda q: f(q)[0], lambda q: f(q)[1], x) < 1e-3 * (1 + np.linalg.norm(f(x)[1]))


def test_status(td):
    assert tf.status(td, tf.Auswahl(("Klein",))) == "nur Levante-Teilkarte"
    assert tf.status(td, tf.Auswahl(("Selten",))) == "zu wenige Vorkommen"
    assert tf.status(td, tf.Auswahl(("Nische", "Klein"))) == "ok"
    with pytest.raises(KeyError):
        tf.status(td, tf.Auswahl(("nische",)))
    with pytest.raises(ValueError):
        tf.Auswahl(("Nische",), "empd2")  # Mindestanteil fehlt


def test_nicht_erfasstes_klima_ist_keine_absenz(td, monkeypatch):
    """Fehlen Zellen (schlecht erfasste Gebiete), bleiben die kuenstlichen Absenzen die des ganzen Fensters."""
    k = td.karten
    kalt = k.temp < 15
    teil = tk.Karten(k.lat[kalt], k.lon[kalt], k.temp[kalt], k.pann[kalt], k.namen, k.vorkommen[kalt],
                     k.zellen_global, k.teilkarte)
    t2 = tf.Trainingsdaten.aus(teil, klima=(k.temp, k.pann))
    assert t2.norm == td.norm
    zahl = []
    monkeypatch.setattr(tf, "fit", lambda verfahren, z, y, w: zahl.append(len(y)))
    td.anpassen("glm", td.maske(tf.Auswahl(("Nische",))))
    t2.anpassen("glm", t2.maske(tf.Auswahl(("Nische",))))
    assert zahl[0] - len(k.lat) == zahl[1] - kalt.sum() > 0


def _feld(nr, art, wert):
    def varint(n):
        out = b""
        while n > 127:
            out, n = out + bytes([n & 127 | 128]), n >> 7
        return out + bytes([n])
    return varint(nr << 3 | art) + (varint(wert) if art == 0 else varint(len(wert)) + wert)


def test_gbif_kachel_lesen():
    def punkt(x, y, wert):  # Geometrie: MoveTo(1), zickzack-kodiert
        zz = [(v << 1) ^ (v >> 31) for v in (x, y)]
        g = b"".join(_feld(0, 0, v)[1:] for v in (9, *zz))
        return _feld(2, 2, _feld(2, 2, bytes([0, wert])) + _feld(3, 0, 1) + _feld(4, 2, g))
    ebene = _feld(1, 2, b"occurrence") + punkt(10, 511, 0) + punkt(-3, 5, 0) + punkt(300, 0, 1) \
        + _feld(3, 2, b"total") + _feld(4, 2, _feld(4, 0, 7)) + _feld(4, 2, _feld(4, 0, 900)) + _feld(5, 0, 512)
    soll = [(10.5 / 512, 511.5 / 512, 7), (300.5 / 512, 0.5 / 512, 900)]  # (-3, 5) liegt im Randpuffer
    assert gbif.lies_kachel(_feld(3, 2, ebene)) == soll
    assert gbif.lies_kachel(b"") == []


def test_gbif_absenz_nur_bei_genug_aufwand(td):
    k = td.karten
    funde = np.zeros((2, tk.N_LAT, tk.N_LON), int)
    i, j = np.floor((k.lat + 90) * 2).astype(int), np.floor((k.lon + 180) * 2).astype(int)
    funde[0, i[:10], j[:10]] = gbif.MIN_AUFWAND
    funde[0, i[10], j[10]] = gbif.MIN_AUFWAND - 1
    funde[1, i[3], j[3]] = 1
    g = gbif.als_karten(k, [gbif.AUFWAND, "Art"], funde)
    np.testing.assert_array_equal(g.lat, k.lat[:10])
    assert list(g.namen) == ["Art"] and np.flatnonzero(g.vorkommen[:, 0]).tolist() == [3]


def test_pollenproben_lesen(td, tmp_path):
    k = td.karten
    pfad = tmp_path / "empd.sqlite3"
    with closing(sqlite3.connect(pfad)) as c:
        c.executescript("""CREATE TABLE metadata (samplename, latitude, longitude, locationreliability, samplecontext);
            CREATE TABLE p_vars (var_, acc_varname, groupid);
            CREATE TABLE p_counts (samplename, var_, count);
            INSERT INTO p_vars VALUES (1, 'Artemisia', 'HERB'), (2, 'Quercus', 'TRSH'), (3, 'Typha', 'AQUA'),
                                      (4, 'Artemisia', 'HERB');""")
        orte = {"a": (k.lat[0], k.lon[0], "A", "lake"), "b": (k.lat[0], k.lon[0], "NULL", "NULL"),
                "c": (k.lat[5], k.lon[5], "B", "bog"), "meer": (k.lat[5], k.lon[5], "A", "marine"),
                "x": (k.lat[5], k.lon[5], "X", "lake"), "null": ("NULL", "NULL", "A", "lake"),
                "wenig": (k.lat[5], k.lon[5], "A", "lake"), "fern": (-40.0, 100.0, "A", "lake")}
        for n, o in orte.items():
            c.execute("INSERT INTO metadata VALUES (?,?,?,?,?)", (n, *o))
            x = [(1, 10), (4, 10), (2, 180), (3, 999)] if n != "wenig" else [(1, 5), (2, 20), (3, 999)]
            c.executemany("INSERT INTO p_counts VALUES (?,?,?)", [(n, *v) for v in x])
        c.commit()
    d, w = pollenproben.lies(pfad, k, pruefe=False)
    assert list(d.namen) == ["Artemisia", "Quercus"]
    np.testing.assert_allclose(d.vorkommen, [[0.1, 0.9]] * 3)  # Synonyme addiert, Wasserpflanzen nicht in der Summe
    np.testing.assert_allclose(w, [0.5, 0.5, 1])
    np.testing.assert_allclose(d.temp, k.temp[[0, 0, 5]])
    t = tf.Trainingsdaten.aus(d, w, (k.temp, k.pann))
    assert t.maske(tf.Auswahl(("Artemisia",), "empd2", 0.1)).all()
    assert not t.maske(tf.Auswahl(("Artemisia",), "empd2", 0.11)).any()
    with pytest.raises(ValueError, match="Pruefsumme"):
        pollenproben.lies(pfad, k)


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


@pytest.mark.parametrize("datei, klima", [(MODELL, "T_ANN"), (MODELL.with_name("transferfunktionen_djf.npz"), "T_DJF")])
def test_gespeicherte_transferfunktionen(datei, klima):
    d = np.load(datei)
    assert str(d["klima"]).startswith(klima + " ")
    assert sum(x.startswith("cru_") for x in d["quellen"]) == 2  # nur die benutzte Temperaturdatei und P
    typen = {t.name: (str(t.auswahl), t.auswahl.quelle) for t in tf.lade_zuordnung(ZUORDNUNG)}
    assert [typen[n] for n in d["pollentyp"]] == list(zip(d["karten"], d["quelle"]))  # passt zur aktuellen Zuordnung
    norm = tf.Normierung(*d["normierung"])
    for p, l in zip(d["parameter"], d["log_l"]):
        soll = tf.raster(str(d["verfahren"]), p, norm, d["temp"], d["pann"])
        np.testing.assert_allclose(l, soll, rtol=1e-5, atol=1e-6)
        assert np.isfinite(l).all() and (l <= 0).all()


def test_temperaturgroesse_beim_laden(tmp_path):
    felder = dict(lat=np.zeros(2), lon=np.zeros(2), temp=np.array([10.0, 20.0]), pann=np.ones(2), namen=np.array(["A"]),
                  vorkommen=np.packbits(np.array([[True], [False]]), axis=1), zellen_global=np.ones(1),
                  teilkarte=np.zeros(1, bool))
    np.savez(tmp_path / "alt.npz", **felder)
    np.savez(tmp_path / "neu.npz", temp_djf=np.array([1.0, 2.0]), **felder)
    np.testing.assert_array_equal(tk.lade(tmp_path / "alt.npz").temp, [10, 20])
    np.testing.assert_array_equal(tk.lade(tmp_path / "neu.npz").temp, [10, 20])
    np.testing.assert_array_equal(tk.lade(tmp_path / "neu.npz", "djf").temp, [1, 2])
    with pytest.raises(ValueError, match="keine Wintertemperatur"):
        tk.lade(tmp_path / "alt.npz", "djf")
    with pytest.raises(ValueError, match="unbekannte"):
        tk.lade(tmp_path / "neu.npz", "jja")
