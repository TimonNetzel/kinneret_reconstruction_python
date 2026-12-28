# Niederschlag oder pflanzenverfügbares Wasser?

Stand 28.12.2026. Frage: Sagt P/PET (Jahresniederschlag durch potenzielle Verdunstung) das Vorkommen der Pollentypen besser voraus als
der Jahresniederschlag P allein?

**Antwort: nicht gesichert.** Im Jahresmittel bringt P/PET neben der Temperatur kaum neue Information. Der Jahresniederschlag bleibt deshalb
Standard, und ein Kinneret-Lauf mit P/PET wurde nicht gerechnet.

## Ergebnis

Räumlich getrennte Prüfung (10°-Blöcke, 100 km Abstand), Mittel über die neun Pollentypen des Hauptlaufs. Unterschied: log-loss-Gewinn gegenüber
der bisherigen Wahl (Jahrestemperatur und P) mit 95-%-Intervall aus 2.000 Ziehungen der Blöcke.

| Temperatur | Feuchte | AUC, ganz | Unterschied, ganz | AUC, südlich 42° N | Unterschied, südlich 42° N |
|---|---|---|---|---|---|
| Jahr | P (Standard) | 0,885 | – | 0,812 | – |
| Jahr | P/PET | 0,887 | +0,003 [−0,019, 0,025] | 0,797 | −0,008 [−0,026, 0,013] |
| Jahr | AET/PET | 0,884 | −0,003 [−0,033, 0,024] | 0,788 | −0,029 [−0,055, 0,002] |
| Winter | P | 0,876 | −0,022 [−0,053, 0,000] | 0,812 | −0,000 [−0,024, 0,027] |
| Winter | P/PET | 0,894 | +0,019 [−0,018, 0,051] | 0,801 | +0,009 [−0,040, 0,045] |
| Winter | AET/PET | 0,894 | +0,026 [−0,009, 0,058] | 0,796 | −0,007 [−0,050, 0,031] |

- **Grund:** P/PET lässt sich südlich 42° N zu 99 % aus Temperatur und Niederschlag berechnen (R² einer quadratischen Regression), im ganzen Fenster zu
  95 bis 97 %. Die Transferfunktionen kennen diese Information also schon.
- **Wintertemperatur mit P/PET** ist besser als Wintertemperatur mit P (ganzes Fenster: +0,042 [0,010, 0,073]), aber nicht gesichert besser als der
  Standard. Südlich 42° N verschwindet der Vorteil.
- **Trockenzeiger:** Im ganzen Fenster steigt der Gewinn mit P/PET bei Amaranthaceae von 0,14 auf 0,21 und bei *Artemisia* von 0,13 auf 0,18. Südlich 42° N,
  also in der für Kinneret wichtigen Region, sinkt er dagegen (0,10 auf 0,05 und 0,19 auf 0,18).
- Über alle 16 Pollentypen ist P/PET südlich 42° N mit der Jahrestemperatur sogar etwas schlechter (−0,028 [−0,049, −0,001]).
- Es wurden viele Vergleiche angestellt; einzelne knapp gesicherte Unterschiede besagen deshalb wenig.

**Was der Test nicht zeigt:** ob Sommertrockenheit hilft. Jahreswerte unterscheiden nicht zwischen Winter- und Sommerregen. Dafür bräuchte es eine monatliche
Wasserbilanz mit dem Monatsniederschlag.

## Daten

- PET: CRU TS 4.00, 1961–1990, Climatic Research Unit, University of East Anglia, Open Database License. Drei Dateien (17,8 MB) von
  `https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.00/cruts.1701270849.v4.00/pet/`, nur lokal in `_local_data/cru_pet/`; Prüfsummen in
  [verdunstung.py](../src/kinneret_recon/verdunstung.py). Gleiche Version wie Temperatur und Niederschlag.
- 157 der 10.166 Zellen haben keine PET und fehlen in allen Varianten. Die Werte des Standards weichen deshalb leicht vom
  [Bericht zu den Transferfunktionen](taxa_transferfunktionen.md) ab.
- AET/PET: tatsächliche durch potenzielle Verdunstung aus P/PET nach der Budyko-Kurve von Fu mit w = 2,6. Das ist eine Näherung, kein Bodenwassermodell.
- Zelle am See Genezareth: P 472 mm, PET 1.448 mm, P/PET 0,33.
- **Nicht verwendet:** `diss/src/my_reconst/my_kinneret_bbm/data/in/climate_data/cru_ts4.00_annual_cwd_levante.nc` (gleich benannt auch in `my_gedi_bbm`).
  Laut Dateigeschichte wurde dort PET in mm/Tag minus Niederschlag in mm/Jahr gerechnet; die Werte sind praktisch −P (Korrelation 0,99999).
  Die Datei wurde nicht geändert.

Nachrechnen: `python tools/feuchte_vergleich.py reference/vergleiche/feuchte/guete.csv` (rund 30 s). Werte je Pollentyp: [guete.csv](../reference/vergleiche/feuchte/guete.csv).
