"""Welche Quelle sagt modernen Pollen am besten voraus? python tools/taxa_quellen_vergleich.py

Jede Quelle wird ohne den Testblock (10 Grad, 100 km Abstand) trainiert und auf denselben EMPD2-Zellen bewertet:
AUC fuer "Pollenanteil >= Schwelle", ein Wert je 0,5-Grad-Zelle (mittlerer Anteil der Proben)."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from kinneret_recon import taxa_tf as tf

D = tf.Dateien("_local_data/taxa_karten.npz", "_local_data/gbif_karten.npz", "_local_data/empd2/empd2.sqlite3")
A = tf.Auswahl
CHENO = "Chenopodiaceae/Amaranthaceae"
FAELLE = {  # Pollentyp in EMPD2 -> Kandidaten
    "Artemisia": [A(("Artemisia herba-alba", "Artemisia sieberi"), "gbif"), A(("Artemisia",), "empd2", 0.02),
                  A(("Artemisia",), "empd2", 0.05)],
    CHENO: [A(("Haloxylon", "Anabasis", "Noaea mucronata", "Atriplex halimus"), "gbif"),
            A(("Chenopodium glaucum",)), A((CHENO,), "empd2", 0.02), A((CHENO,), "empd2", 0.05)],
    "Asteraceae subf. Cichorioideae": [A(("Asteraceae subf. Cichorioideae",), "empd2", s) for s in (0.02, 0.05)],
    "Poaceae": [A(("Poaceae",), "empd2", s) for s in (0.05, 0.1, 0.2)],
    "Olea europaea": [A(("Olea europaea", "Olea Europaea")), A(("Olea europaea",), "empd2", 0.02)],
    "Quercus ilex-type": [A(("Quercus ilex-type", "Quercus Calliprinos")), A(("Quercus ilex-type",), "empd2", 0.02)],
    "Pistacia": [A(("Pistacia Europe", "Pistacia lentiscus", "Pistacia Lentiscus")), A(("Pistacia",), "empd2", 0.005)],
}


def lauf(fall):
    typ, a = fall
    if not tf._DATEIEN:
        tf._start(D)
    pr, td = tf._td("empd2"), tf._td(a.quelle)
    xp, xt = tf._xyz(pr.karten.lat, pr.karten.lon), tf._xyz(td.karten.lat, td.karten.lon)
    sehne = 2 * np.sin(tf.PUFFER_KM / 6371 / 2)
    y, eta = td.maske(a), np.empty(len(xp))
    for k in range(tf.N_FOLDS):
        te = pr.fold == k
        fern = ~np.isfinite(cKDTree(xp[te]).query(xt, distance_upper_bound=sehne)[0])
        eta[te] = tf.logit("glm", td.anpassen("glm", y, np.flatnonzero(fern)), pr.z[te])
    zelle = np.unique(np.floor(np.c_[pr.karten.lat, pr.karten.lon] * 2), axis=0, return_inverse=True)[1].ravel()
    n = np.bincount(zelle)
    anteil = np.bincount(zelle, pr.karten.vorkommen[:, pr.karten.ebenen(typ)[0]]) / n
    e = np.bincount(zelle, eta) / n
    lat = np.bincount(zelle, pr.karten.lat) / n
    sued = lat < 42
    return typ, a, [tf.auc(anteil[m] >= s, e[m]) for m in (np.ones(len(n), bool), sued) for s in (0.02, 0.05, 0.1)]


if __name__ == "__main__":
    print("AUC je Schwelle     ganzes Fenster: 2%   5%  10%   suedlich 42 N: 2%   5%  10%")
    with ProcessPoolExecutor(6) as ex:
        for typ, a, w in ex.map(lauf, [(t, a) for t, k in FAELLE.items() for a in k]):
            print(f"{typ[:22]:22s} {a.quelle:6s} {str(a)[:60]:60s}", " ".join(f"{x:.2f}" for x in w), flush=True)
