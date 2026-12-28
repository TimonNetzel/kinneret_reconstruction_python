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
