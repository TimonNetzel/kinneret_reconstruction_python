// Prueft die private App mit den Laeufen des Taxon-Modells im Browser: Einstieg, "Woher kommt die Kurve?" mit allen acht
// Schalterstellungen, "Pollentypen" statt "Biome", Wechsel zum Biom-Modell und zurueck, Export, Sprache, Breite.
//
// Aufruf: node tools/app_taxa_pruefen.js APP.html [--fotos ORDNER]      (APP.html aus kinneret-recon app --privat)
const path = require("path");
const fs = require("fs");
const { chromium } = require("playwright");

const args = process.argv.slice(2);
const fi = args.indexOf("--fotos");
const fotos = fi >= 0 ? args.splice(fi, 2)[1] : null;
if (fotos) fs.mkdirSync(fotos, { recursive: true });
const MIT_LAUF = ["rekonstruktion", "gewichte", "transferfunktionen", "lauf"];
const DIAGRAMM = { rekonstruktion: "#rek-anteile", herkunft: "#her-aenderung", gewichte: "#gew-plot", transferfunktionen: "#tf-ci", lauf: "#lauf-kalibrierung" };

async function pruefe(browser, datei, groesse, thema, name) {
  const ctx = await browser.newContext({ viewport: groesse, colorScheme: thema, offline: true, deviceScaleFactor: 1, locale: "de-DE" });
  const page = await ctx.newPage();
  const fehler = [];
  page.on("console", (m) => { if (m.type() === "error") fehler.push(m.text()); });
  page.on("pageerror", (e) => fehler.push(String(e)));
  page.on("request", (r) => { if (!/^(file|data|blob):/.test(r.url())) fehler.push("Netz: " + r.url()); });
  const soll = (ok, text) => { if (!ok) fehler.push(text); };
  await page.goto("file://" + path.resolve(datei));
  const warte = (sel) => page.waitForSelector(sel + " .main-svg", { timeout: 20000 }).catch(() => fehler.push("kein Diagramm: " + sel));
  const ansicht = async (a) => { await page.click(`.reiter button[data-ansicht="${a}"]`); await page.waitForTimeout(500); };
  // sichtbarer Text einer Ansicht ohne Auswahllisten (dort stehen beide Modelle)
  const text = (a) => page.evaluate((a) => {
    const w = document.createTreeWalker(document.querySelector("#ansicht-" + a), NodeFilter.SHOW_TEXT), out = [];
    while (w.nextNode()) { const e = w.currentNode.parentElement; if (!e.closest("select, script") && e.getClientRects().length) out.push(w.currentNode.data); }
    return out.join(" ");
  }, a);
  // hohes Fenster statt fullPage: Playwright setzt dafuer den Viewport kurz auf 1 x 1, Plotly behaelt die Breite
  const foto = async (a) => {
    if (!fotos) return;
    await page.setViewportSize({ width: groesse.width, height: await page.evaluate(() => document.documentElement.scrollHeight) });
    await page.waitForTimeout(500);
    await page.screenshot({ path: `${fotos}/${name}_${a}.png` });
    await page.setViewportSize(groesse);
  };

  // Einstieg: Hauptlauf des Taxon-Modells, gekennzeichnet als privat und als Methodenentwurf
  await warte("#rek-plot");
  const start = await page.evaluate(() => [KR.Z.lauf, document.querySelector("#privat").getClientRects().length, document.querySelector("#rek-hinweis").textContent]);
  soll(start[0] === "taxa_kinneret" && start[1] && start[2].includes("Methodenentwurf"), "Einstieg: " + start);

  // Alle Ansichten mit Lauf: Pollentypen statt Biome, T_ANN statt T_DJF, nichts breiter als das Fenster
  for (const a of MIT_LAUF) {
    await ansicht(a);
    await warte(DIAGRAMM[a]);
    const s = await text(a);
    soll(!/biom|DJF/i.test(s), `${a}: ${(/.{0,40}(biom|DJF).{0,40}/i.exec(s) || [])[0]}`);
    soll(!/undefined|NaN|\\mathrm|\$[A-Za-z\\]/.test(s), `${a}: ${(/.{0,30}(undefined|NaN|\\mathrm|\$[A-Za-z\\]).{0,30}/.exec(s) || [])[0]}`);
    const b = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
    soll(b[0] <= b[1], `${a}: breiter als das Fenster ${b}`);
    await foto(a);
  }
  soll(/Pollentyp/.test(await text("lauf")), "Methodentext nennt keine Pollentypen");
  await ansicht("transferfunktionen");
  soll(await page.evaluate(() => document.querySelectorAll("#tf-tabelle tbody tr").length) === 9, "Transferfunktionen: nicht neun Pollentypen");
  // Detail zu einem Alter und Tiefenachse
  await ansicht("rekonstruktion");
  await page.selectOption("#rek-detail-wahl", "40");
  await page.waitForSelector("#rek-detail:not([hidden]) #rek-detail-spektrum .main-svg", { timeout: 10000 }).catch(() => fehler.push("Detail erscheint nicht"));
  await page.click('#rek-achse button[data-wert="tiefe"]');
  await page.waitForTimeout(400);
  await page.click('#rek-achse button[data-wert="alter"]');

  // Woher kommt die Kurve: acht Schalterstellungen, sechs davon gerechnet
  await ansicht("herkunft");
  await warte("#her-aenderung");
  await foto("herkunft");
  const S = ["anker", "soreq", "medstack"];
  let gerechnet = 0;
  for (let i = 0; i < 8; i++) {
    const w = S.map((_, k) => !!(i >> k & 1));
    for (let k = 0; k < 3; k++) await page.setChecked("#her-" + S[k], w[k]);
    await page.waitForTimeout(400);
    const z = await page.evaluate((w) => {
      const H = KR.K.herkunft.kinneret, S = ["anker", "soreq", "medstack"];
      const r = H.laeufe.find((l) => S.every((s, k) => l.schalter[s] === w[k]));
      const n = (g) => Object.values(r.aenderung[g]).filter((a) => a.median !== undefined && (a.lo > 0 || a.hi < 0)).length;
      const zahl = [...document.querySelector("#her-text").textContent.matchAll(/(\d) von 3|in (\d) of 3/g)].map((m) => +m[1]);
      return { id: r && r.id, zahl, soll: r && [n("T"), n("P")], zeile: (document.querySelector("#her-tabelle tr.gewaehlt") || { dataset: {} }).dataset.lauf,
        knoepfe: document.querySelectorAll("#her-text button").length,
        kurven: document.querySelector("#her-plot").data.filter((t) => t.line && t.line.width >= 1.8).length };
    }, w);
    if (z.id) {
      gerechnet++;
      soll(z.zeile === z.id && z.zahl.join() === z.soll.join() && z.kurven === (z.id === "taxa_kinneret" ? 2 : 4), `Schalter ${w}: ${JSON.stringify(z)}`);
    } else soll(z.knoepfe >= 2 && !z.zeile && z.kurven === 2, `nicht gerechnet ${w}: ${JSON.stringify(z)}`);
    if (fotos && (i === 0 || i === 2)) await foto("herkunft_" + (z.id || "nicht_gerechnet"));
  }
  soll(gerechnet === 6, "gerechnete Schalterstellungen: " + gerechnet);
  // Kennzeichen der Tabelle folgen der Regel, nachgerechnet aus den gezeigten Laeufen
  const falsch = await page.evaluate(() => {
    const H = KR.K.herkunft.kinneret, l = (id) => H.laeufe.find((x) => x.id === id);
    const text = { pollen: "aus den Pollen", anker: "erst mit Anker", reihen: "erst mit den Isotopenreihen", nicht: "nicht gesichert" };
    return [...document.querySelectorAll("#her-tabelle td[data-g]")].filter((td) => {
      const ja = (id) => { const a = l(id).aenderung[td.dataset.g][td.dataset.f]; return a.lo > 0 || a.hi < 0; };
      const k = ja("taxa_kinneret_pollen") ? "pollen" : ja("taxa_kinneret_anker") ? "anker" : ja("taxa_kinneret") ? "reihen" : "nicht";
      return td.dataset.k !== k || td.textContent.trim() !== text[k];
    }).map((td) => td.outerHTML).concat(document.querySelectorAll("#her-tabelle td[data-g]").length === 6 ? [] : ["Zahl der Kennzeichen"]);
  });
  soll(!falsch.length, "Kennzeichen: " + falsch);
  await page.click('#her-tabelle tr[data-lauf="taxa_kinneret"] button');
  await page.waitForTimeout(300);
  soll(await page.isChecked("#her-medstack"), "Zeile der Tabelle waehlt den Lauf nicht");

  // Export in den Ansichten des Taxon-Modells
  await page.evaluate(() => { window.$vorschauFertig = () => { const b = document.querySelector("#export-bild"); return b.src.startsWith("data:") && b.complete; }; });
  for (const a of ["herkunft", ...MIT_LAUF]) {
    await ansicht(a);
    await page.click(`#ansicht-${a} .export-knopf`);
    const ok = await page.waitForFunction(() => $vorschauFertig(), null, { timeout: 15000 }).then(() => true, () => false);
    const n = await page.evaluate(() => [document.querySelectorAll("#export-figur option").length, document.querySelectorAll("#export-csv button").length,
      document.querySelector("#export-fehler").textContent]);
    soll(ok && n[0] >= 1 && n[1] >= 1 && !n[2], `Export ${a}: ${ok} ${n}`);
    await page.click('#export button[value="zu"]');
  }

  // Biom-Modell (Paper) daneben: Wechsel zeigt Biome und T_DJF, Vergleiche bleiben im Modell
  await ansicht("rekonstruktion");
  await page.selectOption("#rek-lauf", "standard_v3");
  await page.waitForTimeout(700);
  const paper = await text("rekonstruktion");
  soll(/Biom/.test(paper) && /DJF/.test(paper) && !/Pollentypen/.test(paper), "Biom-Modell: Texte");
  soll(!(await page.evaluate(() => document.querySelector("#rek-reihen").getClientRects().length)), "Biom-Modell zeigt Vergleichsreihen");
  await ansicht("gewichte");
  const fremd = () => page.evaluate(() => [...document.querySelectorAll("#gew-vergleich option")].filter((o) => o.value && KR.modell(o.value) !== KR.modell(KR.Z.lauf)).length);
  soll(!(await fremd()), "Vergleich mischt die Modelle (Biom)");
  await ansicht("sensitivitaet");
  await warte("#sens-plot");
  await page.waitForFunction(() => document.querySelectorAll("#sens-tabelle tbody tr").length >= 2, null, { timeout: 15000 }).catch(() => fehler.push("Sensitivitaet leer"));
  soll(!(await page.evaluate(() => [...document.querySelectorAll("#ansicht-sensitivitaet option")].some((o) => o.value.startsWith("taxa_")))), "Sensitivitaet bietet Taxon-Laeufe an");
  await ansicht("rekonstruktion");
  await page.selectOption("#rek-lauf", "taxa_kinneret_pollen");
  await page.waitForTimeout(700);
  await ansicht("gewichte");
  soll(!(await fremd()), "Vergleich mischt die Modelle (Taxon)");

  // Englisch
  await page.click("#sprache");
  await ansicht("herkunft");
  const en = await text("herkunft");
  soll(/not established/.test(en) && !/gesichert|Pollen allein/.test(en), "Englisch: " + en.slice(0, 200));
  await foto("herkunft_en");
  await ansicht("lauf");
  soll(/pollen types/.test(await text("lauf")), "Methodentext en");
  await ctx.close();
  return fehler;
}

(async () => {
  const browser = await chromium.launch();
  let n = 0;
  for (const datei of args) {
    const faelle = [["handy", { width: 390, height: 844 }], ["pc", { width: 1366, height: 900 }]].flatMap(([g, m]) => ["light", "dark"].map((t) => [g, m, t]));
    const erg = [];
    for (let i = 0; i < 4; i += 2) erg.push(...await Promise.all(faelle.slice(i, i + 2).map(async ([g, m, t]) => [`${g}_${t}`, await pruefe(browser, datei, m, t, `${g}_${t}`)])));
    erg.forEach(([name, f]) => { console.log(`${path.basename(datei, ".html")}_${name}: ${f.length ? "FEHLER" : "ok"}`); f.forEach((x) => console.log("   " + x)); n += f.length; });
  }
  await browser.close();
  process.exit(n ? 1 : 0);
})();
