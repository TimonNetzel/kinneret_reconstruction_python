# Taxon-Modell mit gelerntem Vorwissen

Methodenentwurf. Erweitert das [Taxon-Modell](taxa_modell.md): Klimawerte $c_k$ und Gewichte $\omega_k$ der Pollentypen werden zusätzlich zu
den Verbreitungskarten aus modernen Pollenproben gelernt, deren Klima bekannt ist.

## Modell

Für moderne Proben $i$ mit Anteilen $s_{ik}$ und Klima $C_{m,i}=(T,P)$ gilt mit $p_{ik}=s_{ik}\omega_k/\sum_j s_{ij}\omega_j$

$$C_{m,i}=\sum_k p_{ik}\,c_k+b_i,\qquad b_i\sim\mathcal N(0,\Sigma)\tag{3}$$

$$\pi(c,\omega,\Sigma\mid\text{moderne Proben})\propto\prod_i\mathcal N\Big(C_{m,i}\,\Big|\,\sum_k p_{ik}c_k,\Sigma\Big)^{g_i}\cdot\prod_k L_k(c_k)^{\lambda}\,\mathbf 1[c_k\in B_k]\cdot\pi(\omega)\cdot\pi(\Sigma)\tag{4}$$

Für den einzelnen Kern ist (4) das Vorwissen, und der See bekommt eine eigene, über die Zeit gleiche Ortsabweichung $b$:

$$\pi(c,\omega,b,\Sigma\mid\ldots)\propto\pi(PP\mid C)\cdot\pi(C_m)\cdot\pi(c,\omega,\Sigma\mid\text{moderne Proben})\cdot\mathcal N(b\mid 0,\Sigma),\qquad C_a=x_a+b\tag{5}$$

$g_i$ ist 1 geteilt durch die Zahl der Lernproben in derselben 0,5-Grad-Zelle.

## Festlegung vor der Rechnung (28.12.2026)

Geschrieben und committet, bevor (4) an echten Daten gerechnet wurde. Angesehen wurde bis dahin nur das Vorwissen selbst (Karten, Kästen) und die
Zahl der Proben und Zellen.

**Hauptmodell: Karten und Dirichlet ziehen genau so stark wie im bisherigen Taxon-Modell.**

| Baustein | Festlegung | Was das heißt |
|---|---|---|
| Karten | $\lambda=1$ | Jede Karte zählt wie **eine** Beobachtung für ihren Typ, rund 1300 Zellen stehen ihr gegenüber. |
| Kasten $B_k$ | 5- bis 95-%-Quantile der Karte, wie bisher | Harte Grenze: Ein Klimawert kann den Kasten auch dann nicht verlassen, wenn die Proben es verlangen. |
| Dirichlet | $\omega\sim\mathrm{Dir}(\alpha,\ldots,\alpha)$, $\log\alpha\sim\mathcal N(0,1)$, wie bisher | Im Mittel gleiche Gewichte; wie ungleich sie sind, wird mitgeschätzt. |
| $\Sigma$ | $\sigma_T\sim$ Halbnormal(5 °C), $\sigma_P\sim$ Halbnormal(500 mm), Korrelation gleichverteilt auf (−1, 1) | Schwach; die Proben bestimmen $\Sigma$. |

**Warum so:** Gleichung (4) übernimmt beide Faktoren „wie bisher“. Jede andere Stärke wäre eine zusätzliche, an Daten abzustimmende Zahl.
Es wird nichts abgestimmt.

**Varianten, vorab festgelegt.** Je eine Änderung am Hauptmodell. Sie zeigen, ob die Stärke zählt; ein Urteil wird aus ihnen nicht abgeleitet.

| Variante | Änderung |
|---|---|
| Karten schwach | Kasten = ganzes Klimaraster (−15 bis 35 °C, 5 bis 2505 mm) |
| Karten stark | $\lambda=10$ im bisherigen Kasten |
| Dirichlet stark | $\alpha=10$ fest: Gewichte bleiben nahe an gleich |

**Rechnung:** 4 Ketten. Verlangt sind R̂ ≤ 1,01 und ESS ≥ 400 für alle Größen. Verfahren, Kettenlänge und Schrittweiten dürfen dafür geändert
werden, das Modell nicht. Was auch dann verfehlt wird, gilt als nicht belastbar.

**Bekannte Schwächen, vor der Rechnung:**

- Benachbarte Zellen sind nicht unabhängig. $c$, $\omega$ und $\Sigma$ erscheinen dadurch genauer bestimmt, als sie sind.
- $b_i$ ist normalverteilt und überall gleich breit. Beim Niederschlag, der schief verteilt ist, passt das vermutlich schlechter.
- $C_a=x_a+b$ ist beim Niederschlag nicht nach unten durch 0 begrenzt.

## Umsetzung

- **Gl. (4):** `cpp/gelernt.hpp`, Sampler NUTS mit exaktem Gradienten und voller Massenmatrix. Dazu zwei exakte Zwischenschritte: $\alpha$ und die Skala der
  Gewichte bei festen Gewichten, und große Sprünge einzelner Gewichte. Sie helfen bei Pollentypen, deren Gewicht nahe 0 liegt.
- **Gl. (5):** `src/kinneret_recon/taxa_gelernt.py`, in zwei Stufen (Lunn u. a. 2013, doi:10.1111/rssc.12007). Die Stichproben aus (4) sind die Vorschläge
  eines unabhängigen Metropolis-Hastings-Laufs, über die Annahme entscheiden nur Klimaanker, Vergleichsreihen und gegebenenfalls Baumpollenkurve.
  $b$ und die Parameter der Vergleichsreihen sind dabei numerisch integriert. Moderne Proben müssen so nur einmal gerechnet werden.
- **Grenze der zwei Stufen:** Passen Kern und Vorwissen schlecht zusammen, bleiben nur wenige wirksame Stichproben. Ihre Zahl steht als
  `effektive_stichproben` in `meta.json`; unter 400 ist der Lauf nicht belastbar, dann mit `--samples` mehr lernen.
- Vergleichsreihen und Baumpollenkurve sehen nur den Verlauf. $b$ verschiebt nur das Niveau und ändert diese Terme deshalb nicht.
- Ohne `sampler.taxa_gelernt` rechnet das Taxon-Modell wie bisher.

## Benutzung

```
kinneret-recon taxa-lernen <Zuordnung.toml> --tf <Transferfunktionen.npz> -o <gelernt.npz>
```

Die Zuordnung braucht je Pollentyp zusätzlich `epd = [Namen in den Pollenproben]`; Typen mit `anbau = true` werden nicht gelernt. Im Lauf dann:

```toml
[sampler]
modell = "taxa"
taxa_tf = "<Transferfunktionen.npz>"   # dieselbe Datei wie beim Lernen, wird geprüft
taxa_gelernt = "<gelernt.npz>"
```

Kettenzahl und -länge kommen dann aus der gelernten Datei. Für Kinneret und Birkat Ram fehlt diese Zuordnung noch; die Hauptläufe sind unverändert.

## Prüfungen an künstlichen Daten

`tests/test_taxa_gelernt.py`:

- Dichte und Gradient von (4) stimmen mit einer unabhängigen Rechnung in Python überein.
- Fast ohne Gewicht der Proben ergeben sich die Karten, die Dirichlet-Verteilung und der Prior von $\Sigma$.
- Bekannte Klimawerte, Gewichte und Ortsabweichungen werden wiedergefunden.
- Der Klimaanker mit integriertem $b$ stimmt mit zweidimensionaler Quadratur überein, der Term der Vergleichsreihen mit dem bisherigen C++-Kern.
- **Ohne Proben und fast ohne Ortsabweichung liefert (5) dieselbe Kinneret-Kurve wie das bisherige Taxon-Modell**, obwohl beide mit verschiedenen
  Samplern rechnen.
