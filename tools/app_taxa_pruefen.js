// Prueft die private App mit den Laeufen des Taxon-Modells im Browser: Einstieg, "Woher kommt die Kurve?" mit allen acht
// Schalterstellungen, "Pruefungen" gegen die eingebetteten Daten, "Pollentypen" statt "Biome", Wechsel zum Biom-Modell und zurueck, Export, Sprache, Breite.
//
// Aufruf: node tools/app_taxa_pruefen.js APP.html [--fotos ORDNER] [--nur handy|pc]   (APP.html aus kinneret-recon app --privat)
const path = require("path");
const fs = require("fs");
const { chromium } = require("playwright");

const args = process.argv.slice(2);
const fi = args.indexOf("--fotos");
const fotos = fi >= 0 ? args.splice(fi, 2)[1] : null;
const ni = args.indexOf("--nur"); // nur "handy" oder nur "pc", damit sich die Pruefung aufteilen laesst
const nur = ni >= 0 ? args.splice(ni, 2)[1] : null;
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

  // Export in den Ansichten des Taxon-Modells
  await page.evaluate(() => { window.$vorschauFertig = () => { const b = document.querySelector("#export-bild"); return b.src.startsWith("data:") && b.complete; }; });
  const pruefeExport = async (ansichten) => { for (const a of ansichten) {
    await ansicht(a);
    await page.click(`#ansicht-${a} .export-knopf`);
    const ok = await page.waitForFunction(() => $vorschauFertig(), null, { timeout: 15000 }).then(() => true, () => false);
    const n = await page.evaluate(() => [document.querySelectorAll("#export-figur option").length, document.querySelectorAll("#export-csv button").length,
      document.querySelector("#export-fehler").textContent]);
    soll(ok && n[0] >= 1 && n[1] >= 1 && !n[2], `Export ${a}: ${ok} ${n}`);
    await page.click('#export button[value="zu"]');
  } };

  // Ein See im Taxon-Modell
  const pruefeSee = async (key, typen) => {
    // Alle Ansichten mit Lauf: Pollentypen statt Biome, T_ANN statt T_DJF, nichts breiter als das Fenster
    for (const a of MIT_LAUF) {
      await ansicht(a);
      await warte(DIAGRAMM[a]);
      const s = await text(a);
      soll(!/biom|DJF/i.test(s), `${a}: ${(/.{0,40}(biom|DJF).{0,40}/i.exec(s) || [])[0]}`);
      soll(!/undefined|NaN|\\mathrm|\$[A-Za-z\\]/.test(s), `${a}: ${(/.{0,30}(undefined|NaN|\\mathrm|\$[A-Za-z\\]).{0,30}/.exec(s) || [])[0]}`);
      const b = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
      soll(b[0] <= b[1], `${a}: breiter als das Fenster ${b}`);
      await foto(key + "_" + a);
    }
    soll(/Pollentyp/.test(await text("lauf")), "Methodentext nennt keine Pollentypen");
    await ansicht("transferfunktionen");
    soll(await page.evaluate(() => document.querySelectorAll("#tf-tabelle tbody tr").length) === typen, `Transferfunktionen: nicht ${typen} Pollentypen`);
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
    await foto(key + "_herkunft");
    const S = ["anker", "soreq", "medstack"];
    let gerechnet = 0;
    for (let i = 0; i < 8; i++) {
      const w = S.map((_, k) => !!(i >> k & 1));
      for (let k = 0; k < 3; k++) await page.setChecked("#her-" + S[k], w[k]);
      await page.waitForTimeout(400);
      const z = await page.evaluate(([w, KEY]) => {
        const H = KR.K.herkunft[KEY], S = ["anker", "soreq", "medstack"];
        const r = H.laeufe.find((l) => S.every((s, k) => l.schalter[s] === w[k]));
        const n = (g) => Object.values(r.aenderung[g]).filter((a) => a.median !== undefined && (a.lo > 0 || a.hi < 0)).length;
        const zahl = [...document.querySelector("#her-text").textContent.matchAll(/(\d) von 3|in (\d) of 3/g)].map((m) => +m[1]);
        return { id: r && r.id, zahl, soll: r && [n("T"), n("P")], zeile: (document.querySelector("#her-tabelle tr.gewaehlt") || { dataset: {} }).dataset.lauf,
          knoepfe: document.querySelectorAll("#her-text button").length,
          kurven: document.querySelector("#her-plot").data.filter((t) => t.line && t.line.width >= 1.8).length };
      }, [w, key]);
      if (z.id) {
        gerechnet++;
        soll(z.zeile === z.id && z.zahl.join() === z.soll.join() && z.kurven === (z.id === "taxa_" + key ? 2 : 4), `Schalter ${w}: ${JSON.stringify(z)}`);
      } else soll(z.knoepfe >= 2 && !z.zeile && z.kurven === 2, `nicht gerechnet ${w}: ${JSON.stringify(z)}`);
      if (fotos && (i === 0 || i === 2)) await foto(key + "_herkunft_" + (z.id || "nicht_gerechnet"));
    }
    soll(gerechnet === 6, "gerechnete Schalterstellungen: " + gerechnet);
    // Kennzeichen der Tabelle folgen der Regel, nachgerechnet aus den gezeigten Laeufen
    const falsch = await page.evaluate((KEY) => {
      const H = KR.K.herkunft[KEY], l = (id) => H.laeufe.find((x) => x.id === id);
      const text = { pollen: "aus den Pollen", anker: "erst mit Anker", reihen: "erst mit den Isotopenreihen", nicht: "nicht gesichert" };
      return [...document.querySelectorAll("#her-tabelle td[data-g]")].filter((td) => {
        const ja = (id) => { const a = l(id).aenderung[td.dataset.g][td.dataset.f]; return a.lo > 0 || a.hi < 0; };
        const k = ja(H.haupt + "_pollen") ? "pollen" : ja(H.haupt + "_anker") ? "anker" : ja(H.haupt) ? "reihen" : "nicht";
        return td.dataset.k !== k || td.textContent.trim() !== text[k];
      }).map((td) => td.outerHTML).concat(document.querySelectorAll("#her-tabelle td[data-g]").length === 6 ? [] : ["Zahl der Kennzeichen"]);
    }, key);
    soll(!falsch.length, "Kennzeichen: " + falsch);
    await page.click(`#her-tabelle tr[data-lauf="taxa_${key}"] button`);
    await page.waitForTimeout(300);
    soll(await page.isChecked("#her-medstack"), "Zeile der Tabelle waehlt den Lauf nicht");
  };
  // Pruefungen: alle Urteile des Sees und Europas, Saetze ohne offene Platzhalter, Diagramme und Tabellen mit allen Werten
  const pruefePruefungen = async (key) => {
    if (!await page.evaluate(() => !!KR.K.pruefungen)) return;
    await ansicht("pruefungen");
    await page.waitForTimeout(400);
    await foto(key + "_pruefungen");
    const falsch = await page.evaluate((KEY) => {
      const f = [], P = KR.K.pruefungen, ps = P.pruefungen.filter((p) => !p.standort || p.standort === KEY), L = KR.L;
      const karten = [...document.querySelectorAll("#pru-karten article")];
      if (karten.map((k) => k.id).join() !== ps.map((p) => "pru-" + p.key).join()) f.push("Karten " + karten.map((k) => k.id));
      P.gruppen.forEach((g) => {
        const e = document.querySelector(`#pru-ueberblick [data-gruppe="${g.key}"]`), pg = ps.filter((p) => p.gruppe === g.key);
        const zaehlt = pg.filter((p) => !p.wiederholung).flatMap((p) => p.urteile), summe = e && e.querySelector(".pru-summe").textContent;
        if (!e || !summe.startsWith(`${zaehlt.filter((u) => u.gut).length} von ${zaehlt.length} bestanden`)) f.push("Summe " + g.key + ": " + summe);
        if (e && [...e.querySelectorAll(".marke")].map((m) => m.textContent.slice(2)).join() !== pg.flatMap((p) => p.urteile.map((u) => L(u.text))).join()) f.push("Urteile " + g.key);
      });
      ps.forEach((p, i) => {
        const k = karten[i], div = k.querySelector(".plot"), svg = div.getBoundingClientRect();
        if (/[{}$]|NaN|undefined|null/.test(k.textContent)) f.push(p.key + ": Platzhalter");
        if (div.data.reduce((n, t) => n + t.x.length, 0) !== p.zeilen.length) f.push(p.key + ": Punkte");
        const z = [...k.querySelectorAll("tbody tr")];
        if (z.length !== p.zeilen.length || !z.every((r, j) => r.lastElementChild.textContent.includes(L(p.zeilen[j].urteil.text)) &&
          r.children[1].textContent.startsWith(KR.fmtS(p.zeilen[j].wert, p.bereich ? 2 : 1).replace(/^-(?=0,0+$)/, "").replace("-", "−")))) f.push(p.key + ": Tabelle");
        div.querySelectorAll("text").forEach((e) => { const b = e.getBoundingClientRect(); if (b.width && (b.left < svg.left - 1 || b.right > svg.right + 1)) f.push(p.key + ": abgeschnitten " + e.textContent); });
      });
      return f;
    }, key);
    soll(!falsch.length, `Pruefungen ${key}: ${falsch.join("; ")}`);
  };
  await pruefeSee("kinneret", 9);
  await pruefePruefungen("kinneret");
  if (await page.evaluate(() => !!KR.K.pruefungen)) await pruefeExport(["pruefungen"]);
  await pruefeExport(["herkunft", ...MIT_LAUF]);

  // Zweiter See (nur privat): Waehler, eigener Hauptlauf und Hinweis, Listen nur mit seinen Laeufen, kein Biom-Modell
  if (await page.evaluate(() => KR.K.standorte.some((s) => s.key === "birkat_ram"))) {
    soll(await page.evaluate(() => !document.querySelector("#standort-wahl").hidden), "Standort-Waehler fehlt");
    await ansicht("rekonstruktion");
    await page.selectOption("#standort-wahl", "birkat_ram");
    await page.waitForTimeout(700);
    const z = await page.evaluate(() => [KR.Z.lauf, [...document.querySelectorAll("#rek-lauf option")].map((o) => KR.LAEUFE.get(o.value).standort + "/" + KR.modell(o.value)),
      document.querySelector("#rek-hinweis").textContent, document.title]);
    soll(z[0] === "taxa_birkat_ram" && z[1].length === 6 && z[1].every((x) => x === "birkat_ram/taxa") && /fünf Proben/.test(z[2]) && !/unbestätigt/.test(z[2]) && z[3].includes("Birkat Ram"), "Birkat Ram: " + JSON.stringify(z));
    await pruefeSee("birkat_ram", 8);
    soll(/fünf Proben/.test(await text("herkunft")) && /beiden Seen stützen einander nicht/.test(await text("herkunft")), "Birkat Ram: Hinweise in Woher kommt die Kurve");
    await pruefePruefungen("birkat_ram");
    await pruefeExport(["herkunft", "rekonstruktion"]);
    await ansicht("sensitivitaet");
    soll(/keine Sensitivitätsläufe/.test(await text("sensitivitaet")), "Birkat Ram: Sensitivitaet");
    await ansicht("rekonstruktion");
    await page.selectOption("#standort-wahl", "kinneret");
    await page.waitForTimeout(700);
    soll(await page.evaluate(() => KR.Z.lauf === "taxa_kinneret" && ![...document.querySelectorAll("#rek-lauf option")].some((o) => KR.LAEUFE.get(o.value).standort !== "kinneret")), "Rueckwechsel zu Kinneret");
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
  soll(!/Baumpollen/.test(await page.textContent("#lauf-methoden")), "Methodentext en: deutscher Name der Baumpollen");
  soll(/^Climate reconstruction/.test(await page.title()), "Titel en: " + (await page.title()));
  await ansicht("rekonstruktion");
  soll(!/Baumpollen/.test(await text("rekonstruktion")), "Rekonstruktion en: deutscher Name der Baumpollen");
  await ctx.close();
  return fehler;
}

(async () => {
  const browser = await chromium.launch();
  let n = 0;
  for (const datei of args) {
    const faelle = [["handy", { width: 390, height: 844 }], ["pc", { width: 1366, height: 900 }]].filter(([g]) => !nur || g === nur).flatMap(([g, m]) => ["light", "dark"].map((t) => [g, m, t]));
    const erg = [];
    for (let i = 0; i < faelle.length; i += 2) erg.push(...await Promise.all(faelle.slice(i, i + 2).map(async ([g, m, t]) => [`${g}_${t}`, await pruefe(browser, datei, m, t, `${g}_${t}`)])));
    erg.forEach(([name, f]) => { console.log(`${path.basename(datei, ".html")}_${name}: ${f.length ? "FEHLER" : "ok"}`); f.forEach((x) => console.log("   " + x)); n += f.length; });
  }
  await browser.close();
  process.exit(n ? 1 : 0);
})();
