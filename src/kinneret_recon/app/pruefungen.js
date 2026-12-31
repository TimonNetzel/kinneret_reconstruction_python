// Ansicht "Pruefungen": bestandene und nicht bestandene Tests des Verfahrens, je Pruefung Urteil, Werte mit 95-%-Bereich
// und Regel. Inhalt, Texte und Urteile kommen fertig aus den privaten Daten (pruefungen.json); hier wird nur dargestellt.
// Werte in Saetzen stehen als {name} im Text und als Zahl daneben, damit jede Zahl aus einer Tabelle stammt.
(function (KR) {
  "use strict";
  const { $, K, Z, t, L, css, fmt, fmtS, achse, layout, titel, schmal, aktuellerStandort, STANDORTE, F, FT } = KR;
  if (!K.pruefungen) return;
  const tx = (k) => F(t(k));
  const minus = (s) => s.replace(/-(?=0(?:[.,]0+)?(?![\d.,]))/g, "").replace(/-/g, "−"); // auch kein "−0,0"
  const zahl = (w) => (w === null ? "–" : minus(w.art === "%" ? `${fmt(100 * w.wert, w.stellen)} %` : (w.art === "+" ? fmtS : fmt)(w.wert, w.stellen)) +
    (w.einheit ? " " + w.einheit : ""));
  const satz = (p) => F(L(p.satz)).replace(/\{(\w+)\}/g, (_, k) => zahl(p.werte[k]));
  const marke = (u) => `<span class="marke marke-${u.gut ? "gut" : "nicht"}">${u.gut ? "✓" : "✗"} ${F(L(u.text))}</span>`;
  const amOrt = () => K.pruefungen.pruefungen.filter((p) => !p.standort || p.standort === aktuellerStandort());
  const stellen = (p) => (p.bereich ? 2 : 1);
  const wertBereich = (p, z) => minus(fmtS(z.wert, stellen(p)) + (z.lo === null ? "" : ` [${fmt(z.lo, stellen(p))}; ${fmt(z.hi, stellen(p))}]`));
  const gruppen = (p) => [...new Map(p.zeilen.map((z) => [z.gruppe.de, z.gruppe])).values()];

  function zeige() {
    const ps = amOrt();
    $("pru-hinweis").innerHTML = `<span class="warn">⚠ ${tx("pru_warnung")}</span>`;
    // Ueberblick: je Gruppe alle Urteile, zum Springen
    $("pru-ueberblick").innerHTML = K.pruefungen.gruppen.map((g) => {
      const pg = ps.filter((p) => p.gruppe === g.key), us = pg.filter((p) => !p.wiederholung).flatMap((p) => p.urteile), w = pg.filter((p) => p.wiederholung).length;
      if (!us.length) return "";
      const name = F(L(g.titel)) + (pg[0].standort ? ": " + F(L(STANDORTE.get(pg[0].standort).name)) : "");
      const summe = tx("pru_summe").replace("{n}", us.filter((u) => u.gut).length).replace("{m}", us.length) + (w ? tx("pru_wiederholung") : "");
      return `<div class="karte" data-gruppe="${g.key}"><h2>${name}</h2> <span class="pru-summe">${summe}</span><ul>` + pg.flatMap((p) => p.urteile.map((u) =>
        `<li><button type="button" data-ziel="${p.key}">${F(L(u.was))}</button>${marke(u)}</li>`)).join("") + `</ul><p class="hinweis-klein">${F(L(g.text))}</p></div>`;
    }).join("");
    $("pru-ueberblick").querySelectorAll("button").forEach((b) => {
      b.onclick = () => $("pru-" + b.dataset.ziel).scrollIntoView({ behavior: "smooth", block: "start" });
    });
    const el = $("pru-karten");
    el.querySelectorAll(".plot").forEach((d) => Plotly.purge(d));
    el.innerHTML = ps.map((p) => `<article class="karte pruefung" id="pru-${p.key}"><h2>${F(L(p.titel))}</h2>
      <p class="pru-frage">${F(L(p.frage))}</p>
      <p class="pru-urteile">${p.urteile.map((u) => `<span>${F(L(u.was))}: ${marke(u)}</span>`).join("")}</p>
      <p>${satz(p)}</p>
      ${p.reihen ? `<p class="hinweis-klein pru-reihen">${p.reihen.map((r, i) => `<span style="color:${farbe(i)}">●</span> ${F(L(r))}`).join(" &nbsp; ")}</p>` : ""}
      <div class="plot" id="pru-plot-${p.key}"></div><p class="hinweis-klein pru-achse">${F(L(p.achse))}</p>
      <details class="hilfe"><summary>${tx("pru_zahlen")}</summary><p>${F(L(p.regel))}</p><div class="tabelle-rahmen"><table>${tabelle(p)}</table></div>
        <p class="hinweis-klein">${tx("pru_bericht")}: ${F(p.bericht)}</p></details></article>`).join("");
    ps.forEach((p) => {
      const div = $("pru-plot-" + p.key), masse = plan(p, schmal(div));
      div.style.height = masse.hoehe + "px";
      KR.plot(div, () => baue(p, div), { name: "pruefung_" + p.key, titel: L(p.titel), laeufe: [], hoehe: () => Math.min(16, 2.2 + 0.62 * masse.zeilen), csv: () => [csv(p)] });
    });
  }

  const farbe = (i) => css(i ? "--muted" : "--serie1");
  const label = (p, z) => F(L(z.label)) + (p.reihen ? ` (${F(L(p.reihen[z.reihe]))})` : "");
  function tabelle(p) {
    return `<thead><tr><th>${tx("pru_pruefgroesse")}</th><th>${tx("pru_wert")}</th>${p.spalten.map((s) => `<th>${F(L(s))}</th>`).join("")}<th>${tx("pru_urteil")}</th></tr></thead><tbody>` +
      p.zeilen.map((z) => `<tr><td>${F(L(z.gruppe))} · ${label(p, z)}</td><td>${wertBereich(p, z)}</td>${z.zellen.map((c) => `<td>${zahl(c)}</td>`).join("")}` +
        `<td>${z.urteil.gut ? "✓ " : ""}${F(L(z.urteil.text))}</td></tr>`).join("") + "</tbody>";
  }

  // Zeilen des Diagramms von oben nach unten; jede Gruppe beginnt mit einer Ueberschrift
  function plan(p, eng) {
    let y = 0;
    const lage = new Map(), koepfe = [];
    const gs = gruppen(p), dreizeilig = eng && p.zeilen.some((z) => L(z.label).includes(" ("));
    gs.forEach((g) => {
      if (gs.length > 1) { koepfe.push([g, y]); y += 0.85; }
      p.zeilen.filter((z) => z.gruppe.de === g.de).forEach((z) => {
        const k = g.de + "|" + z.label.de;
        if (!lage.has(k)) { lage.set(k, y); y += 1; }
      });
    });
    return { lage, koepfe, zeilen: y, hoehe: Math.round(y * (dreizeilig ? 52 : eng ? 40 : 30) + 36) };
  }
  function baue(p, div) {
    const eng = schmal(div), { lage, koepfe, zeilen } = plan(p, eng), pos = (z) => lage.get(z.gruppe.de + "|" + z.label.de);
    const n = p.reihen ? p.reihen.length : 1, b = p.bereich, ann = [], ticks = new Map();
    const laenge = (f) => Math.max(...p.zeilen.map((z) => F(L(f(z))).replace(/<[^>]+>/g, "").length)); // Zeichen, je rund 0,52 Schriftgroessen breit
    // im Druckstil gibt es keinen rechten Rand; die Urteile bekommen so viel Breite, wie das laengste braucht
    const rand = KR.druck && !eng ? 1 - (0.52 * KR.druck.schrift * laenge((z) => z.urteil.text) + 10) / (KR.druck.breite * 28.35 - 0.52 * KR.druck.schrift * laenge((z) => z.label) - 16) : 1;
    const traces = Array.from({ length: n }, (_, i) => {
      const zs = p.zeilen.filter((z) => z.reihe === i), mitte = zs.map((z) => (b ? Math.min(b[1], Math.max(b[0], z.wert)) : z.wert)), c = farbe(i);
      const y = zs.map((z) => pos(z) + (n > 1 ? (i ? 0.2 : -0.16) : 0));
      zs.forEach((z, j) => {
        if (b && z.lo !== null && z.lo < b[0]) ann.push({ text: "◂", x: b[0] - 0.04, y: y[j], xanchor: "left", yanchor: "middle", showarrow: false, font: { size: 12, color: c } });
        if (i) return;
        const u = F(L(z.urteil.text)), name = F(L(z.label));
        ticks.set(pos(z), eng ? name.replace(" (", "<br>(") + `<br><i>${u}</i>` : name);
        if (!eng) ann.push({ text: u, xref: "paper", x: rand + 0.01, y: pos(z), xanchor: "left", yanchor: "middle", showarrow: false, font: { size: 12, color: css(z.urteil.gut ? "--fg" : "--muted") } });
      });
      return { type: "scatter", mode: "markers", x: mitte, y, name: p.reihen ? F(L(p.reihen[i])) : "", showlegend: n > 1,
        marker: { color: c, size: i ? 7 : 9, symbol: zs.map((z) => (z.urteil.gut ? "circle" : "circle-open")), line: { width: 2, color: c } },
        error_x: { type: "data", symmetric: false, array: zs.map((z, j) => (z.hi === null ? 0 : z.hi - mitte[j])), arrayminus: zs.map((z, j) => (z.lo === null ? 0 : mitte[j] - z.lo)),
          color: c, thickness: i ? 1.4 : 2, width: zs.every((z) => z.lo === null) ? 0 : 4 },
        customdata: zs.map((z) => `${label(p, z)}: ${wertBereich(p, z)}, ${F(L(z.urteil.text))}`), hovertemplate: "%{customdata}<extra></extra>" };
    });
    koepfe.forEach(([g, y]) => ann.push({ text: `<b>${F(L(g))}</b>`, xref: "paper", x: 0, xshift: eng ? (KR.druck ? -Math.min(50, 0.42 * KR.druck.schrift * Math.max(laenge((z) => z.urteil.text), laenge((z) => z.label))) : -90) : 0, y, xanchor: "left", yanchor: "middle", showarrow: false, bgcolor: css("--bg"), borderpad: 1, font: { size: 12, color: css("--fg") } }));
    const text = F(L(p.achse));
    return [traces, layout({ hovermode: "closest", annotations: ann, showlegend: !!KR.druck && n > 1, margin: { l: 60, r: eng ? 12 : 120, t: 6, b: 28 },
      xaxis: achse(Object.assign({ domain: [0, rand], zeroline: true, zerolinecolor: css("--fg"), zerolinewidth: 1.5, title: KR.druck ? { text: eng ? text.replace(" (", "<br>(") : text } : undefined }, b ? { range: [b[0] - 0.04, b[1] + 0.04] } : {})),
      yaxis: achse({ range: [zeilen - 0.4, -0.5], tickvals: [...ticks.keys()], ticktext: [...ticks.values()], showgrid: false, zeroline: false }) })];
  }
  function csv(p) {
    const roh = (c) => (c === null ? null : c.wert);
    return { name: "pruefung", titel: L(p.titel), spalten: ["gruppe", "zeile", ...(p.reihen ? ["fassung"] : []), "wert", "q2_5", "q97_5", ...p.spalten.map((s) => FT(L(s))), "urteil"],
      zeilen: p.zeilen.map((z) => [FT(L(z.gruppe)), FT(L(z.label)), ...(p.reihen ? [FT(L(p.reihen[z.reihe]))] : []), z.wert, z.lo, z.hi, ...z.zellen.map(roh), FT(L(z.urteil.text))]),
      kopf: [`${FT(L(p.titel))}; ${FT(L(p.achse))}`, `Bericht: ${p.bericht}; Tabellen: ${p.quellen.join(", ")}`] };
  }

  KR.ansicht({ key: "pruefungen", zeige });
})(window.KR);
