// Abbildungen der App fuer Druck und LaTeX: dieselben Diagramme wie im Export-Dialog (docs/app_konzept.md, Abschnitt 12),
// als PDF (Vektor, Seite = Abbildung) oder PNG mit 300 dpi (--png) in einen Ordner.
//
// Aufruf: node tools/app_abbildungen.js APP.html LISTE.json ZIELORDNER [--png]
// LISTE.json: [{ "datei": "...", "standort": "kinneret", "sprache": "en", "ansicht": "herkunft", "lauf": "taxa_...", "diagramm": "her-plot",
//               "breite": 17.5, "hoehe": 13, "schrift": 8 }, ...]; standort, sprache, lauf, hoehe und schrift duerfen fehlen.
"use strict";
const path = require("path"), fs = require("fs");
const { chromium } = require("playwright");
const args = process.argv.slice(2), png = args.includes("--png");
const [app, liste, ziel] = args.filter((a) => a !== "--png");

async function abbildung(page, a) {
  const wahl = async (sel, wert) => { await page.selectOption(sel, wert); await page.waitForTimeout(900); };
  if (a.standort && (await page.locator("#standort-wahl").count())) await wahl("#standort-wahl", a.standort);
  if (a.sprache && (await page.evaluate(() => window.KR.Z.sprache)) !== a.sprache) await page.click("#sprache");
  await page.click(`#reiter button[data-ansicht="${a.ansicht}"]`);
  await page.waitForTimeout(500);
  if (a.lauf) { // Woher kommt die Kurve: Lauf in der Tabelle, sonst die Auswahl der Rekonstruktion
    if (a.ansicht !== "herkunft") throw new Error("lauf gibt es nur in der Ansicht herkunft");
    await page.evaluate((id) => document.querySelector(`#her-tabelle tr[data-lauf="${id}"]`).click(), a.lauf);
  }
  await page.waitForFunction((id) => { const d = document.getElementById(id); return d && d._krFigur && d.querySelector(".main-svg"); }, a.diagramm, { timeout: 15000 });
  await page.waitForTimeout(700);
  return page.evaluate(async ({ a, png }) => {
    const E = window.KR.exportTest, div = document.getElementById(a.diagramm);
    const m = { b: a.breite, h: a.hoehe || div._krFigur.hoehe(a.breite), s: a.schrift || 8 }, fig = E.abbildung(div, m);
    const svg = await E.svgText(fig, m), probe = document.createElement("div");
    probe.style.cssText = "position:fixed;left:0;top:0;opacity:0"; // Texte, die ueber den Rand der Abbildung reichen
    probe.innerHTML = svg;
    document.body.append(probe);
    const r = probe.firstElementChild.getBoundingClientRect();
    const raus = [...probe.querySelectorAll("text")].filter((t) => { const q = t.getBoundingClientRect(); return q.width && (q.left < r.left - 1 || q.right > r.right + 1 || q.top < r.top - 1 || q.bottom > r.bottom + 1); }).map((t) => t.textContent);
    probe.remove();
    if (raus.length) throw new Error(`${a.datei}: Text ragt ueber den Rand: ${raus.join(" | ")}`);
    if (!png) return { m, svg };
    const b = new Uint8Array(await (await E.pngBlob(fig, 300, m)).arrayBuffer());
    return { m, png: btoa(Array.from(b, (c) => String.fromCharCode(c)).join("")) };
  }, { a, png });
}

(async () => {
  const eintraege = JSON.parse(fs.readFileSync(liste, "utf8"));
  fs.mkdirSync(ziel, { recursive: true });
  const browser = await chromium.launch();
  // je Standort und Ansicht eine eigene Seite, hoechstens drei zugleich
  const gruppen = Object.values(eintraege.reduce((g, a) => { (g[`${a.standort}|${a.ansicht}`] ??= []).push(a); return g; }, {}));
  const arbeite = async () => {
    for (let g; (g = gruppen.shift()); ) {
      const kontext = await browser.newContext({ viewport: { width: 1366, height: 900 } }), page = await kontext.newPage();
      page.setDefaultTimeout(15000);
      await page.goto("file://" + path.resolve(app));
      await page.waitForFunction(() => window.KR && document.querySelector("#reiter button"));
      await page.waitForTimeout(800);
      for (const a of g) {
        const r = await abbildung(page, a), datei = path.join(ziel, a.datei + (png ? ".png" : ".pdf"));
        if (png) fs.writeFileSync(datei, Buffer.from(r.png, "base64"));
        else {
          const druck = await kontext.newPage();
          await druck.setContent(`<style>@page{size:${r.m.b}cm ${r.m.h}cm;margin:0}html,body{margin:0}svg{display:block;width:${r.m.b}cm;height:${r.m.h}cm;break-after:avoid}</style>${r.svg}`);
          // feste Zeit statt der aktuellen, damit gleiche Abbildungen gleiche Dateien ergeben
          const pdf = (await druck.pdf({ preferCSSPageSize: true, printBackground: true })).toString("latin1")
            .replace(/\/(CreationDate|ModDate) \(D:\d{14}/g, "/$1 (D:20000101000000");
          const seiten = (pdf.match(/\/Type \/Page\b/g) || []).length;
          if (seiten !== 1) throw new Error(`${a.datei}: ${seiten} Seiten`);
          fs.writeFileSync(datei, Buffer.from(pdf, "latin1"));
          await druck.close();
        }
        console.log(`${path.basename(datei)}  ${r.m.b} x ${r.m.h} cm`);
      }
      await kontext.close();
    }
  };
  await Promise.all([arbeite(), arbeite(), arbeite()]);
  await browser.close();
})().catch((e) => { console.error(String(e.message || e)); process.exit(1); });
