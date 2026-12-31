// Ansicht "Woher kommt die Kurve?": Klimaanker, Soreq und Medstack ein- und ausschalten (sechs gerechnete Laeufe des
// Taxon-Modells) und je Aenderung gegen 0-2 ka zeigen, ab welcher Zutat sie gesichert ist. Nur mit privaten Daten.
(function (KR) {
  "use strict";
  const { $, K, Z, t, L, css, fmt, fmtS, esc, merke, LAEUFE, ladeLauf, achse, layout, zeilen, titel, band, schmal,
    aktuellerStandort, F } = KR;
  if (!K.herkunft) return;
  const SCHALTER = ["anker", "soreq", "medstack"], G = ["T", "P"];
  const ND = { T: 1, P: 0 };
  const QS = ["q2_5", "q25", "q50", "q75", "q97_5"];
  const temp = (l) => LAEUFE.get(l).temperatur;
  let token = 0;

  const wahl = () => (Z.herkunft = Object.assign({ anker: true, soreq: true, medstack: true }, Z.herkunft));
  const abstand = (r, w) => SCHALTER.filter((s) => r.schalter[s] !== w[s]).length;
  const bereich = (a, nd) => `${fmtS(a.median, nd)} [${fmt(a.lo, nd)}; ${fmt(a.hi, nd)}]`.replace(/-/g, "−");
  const marke = (k) => t("her_k_" + k);
  const lauftitel = (id) => F(L(LAEUFE.get(id).titel));

  function setze(schalter) {
    Z.herkunft = Object.assign({}, schalter);
    merke();
    zeige();
  }

  async function zeige() {
    const my = ++token, H = K.herkunft[aktuellerStandort()], w = wahl();
    const tx = (k) => F(t(k).replace(/DJF/g, temp(H ? H.haupt : Z.lauf).slice(2)));
    if (!H) return;
    SCHALTER.forEach((s) => {
      $("her-" + s).checked = w[s];
      $("her-" + s).onchange = (e) => setze(Object.assign({}, w, { [s]: e.target.checked }));
    });
    $("her-hinweis").innerHTML = `<span class="warn">⚠ ${tx("her_warnung")}${H.hinweis ? " " + F(L(H.hinweis)) : ""}` +
      `${Object.keys(K.herkunft).length > 1 ? " " + tx("her_seen") : ""}</span>`;
    $("her-legende").innerHTML = ["pollen", "anker", "reihen", "nicht"].map((k) =>
      `<p><span class="marke marke-${k}">${F(marke(k))}</span> ${tx("her_kt_" + k)}</p>`).join("");
    const r = H.laeufe.find((x) => abstand(x, w) === 0);
    text(H, r, w, tx);
    tabelle(H, r, tx);
    let d, h;
    try {
      [h, d] = await Promise.all([ladeLauf(H.haupt), r ? ladeLauf(r.id) : null]);
    } catch (e) {
      $("her-text").innerHTML = `<span class="warn">${tx("fehler_laden")}: ${esc(e.message)}</span>`;
      return;
    }
    if (my !== token) return;
    const laeufe = r && r.id !== H.haupt ? [r.id, H.haupt] : [H.haupt];
    const name = `herkunft_${r ? r.id : "ohne_lauf"}`;
    KR.plot($("her-plot"), () => baueKurven(H, r, d, h, tx, $("her-plot")), {
      name, titel: "ansicht_herkunft", laeufe, hoehe: (b) => (b < 10 ? 11 : 13), csv: () => [csvKurven(H, r, d, h)] });
    KR.plot($("her-aenderung"), () => baueAenderung(H, r, tx, $("her-aenderung")), {
      name: name + "_aenderung", titel: "her_aenderung", laeufe: H.laeufe.map((x) => x.id), hoehe: (b) => (b < 12 ? 11 : 6),
      csv: () => [csvAenderung(H)] });
  }

  function text(H, r, w, tx) {
    const el = $("her-text");
    if (r) {
      const n = (g) => Object.values(r.aenderung[g]).filter((a) => a.gesichert).length;
      el.innerHTML = `<strong>${lauftitel(r.id)}.</strong> ` + tx("her_satz").replace("{t}", n("T")).replace("{p}", n("P"));
      return;
    }
    // Von den acht Kombinationen sind sechs gerechnet
    el.innerHTML = `<span class="warn">${tx("her_fehlt")}</span>`;
    H.laeufe.filter((x) => abstand(x, w) === 1).forEach((x) => {
      const b = document.createElement("button");
      b.className = "knopf";
      b.innerHTML = lauftitel(x.id);
      b.onclick = () => setze(x.schalter);
      el.append(" ", b);
    });
  }

  function baueKurven(H, r, d, h, tx, div) {
    const x = h.rekonstruktion.alter.x, dom = zeilen([1, 1], 0.1);
    const farbe = css("--serie1"), grau = css("--muted"), eigen = r && r.id !== H.haupt;
    const traces = [], shapes = [], ann = [], ya = ["y", "y2"], bereiche = [];
    const zeigeHaupt = eigen || !r;
    G.forEach((g, i) => {
      const quellen = [];
      if (r) {
        const q = d.rekonstruktion.alter.mean[g];
        quellen.push(q.q2_5, q.q97_5);
        traces.push(...band(x, q.q2_5, q.q97_5, farbe, 0.15, ya[i], tx("band95")));
        traces.push(...band(x, q.q25, q.q75, farbe, 0.32, ya[i], tx("band50")));
        traces.push({ x, y: q.q50, yaxis: ya[i], type: "scatter", mode: "lines", line: { color: farbe, width: 2 }, name: lauftitel(r.id),
          showlegend: i === 0, hovertemplate: `${tx("her_gewaehlt")} %{y:.${ND[g]}f}<extra></extra>` });
      }
      if (zeigeHaupt) {
        const q = h.rekonstruktion.alter.mean[g].q50;
        quellen.push(q);
        traces.push({ x, y: q, yaxis: ya[i], type: "scatter", mode: "lines", line: { color: grau, width: 1.8, dash: "dash" }, name: tx("her_haupt"),
          showlegend: i === 0, hovertemplate: `${tx("her_haupt")} %{y:.${ND[g]}f}<extra></extra>` });
      }
      const alle = quellen.flat(), lo = Math.min(...alle), hi = Math.max(...alle), s = hi - lo;
      bereiche.push([lo - 0.04 * s, hi + 0.3 * s]); // oben Platz fuer die Kennzeichen
      const [y0, y1] = dom[i];
      shapes.push({ type: "rect", xref: "x", yref: "paper", x0: H.jung[0], x1: H.jung[1], y0, y1, fillcolor: KR.alpha("#888888", 0.14),
        line: { width: 0 }, layer: "below" });
      Object.values(H.fenster).forEach(([v]) => shapes.push({ type: "line", xref: "x", yref: "paper", x0: v, x1: v, y0, y1,
        line: { color: css("--line"), width: 1 }, layer: "below" }));
      const schrift = (zeile, x0, x1) => ann.push({ text: zeile, xref: "x", yref: ya[i] + " domain", x: (x0 + x1) / 2, y: 0.985, xanchor: "center",
        yanchor: "top", showarrow: false, font: { size: 11, color: css("--fg") } });
      schrift(F(t("her_bezug")).replace("|", "<br>"), H.jung[0], H.jung[1]);
      Object.entries(H.fenster).forEach(([f, [v, b]]) => {
        const k = H.kennzeichen[g][f];
        schrift(F(t((schmal(div) ? "her_ks_" : "her_kk_") + k)).replace(/\|/g, "<br>"), v, Math.min(b, x[x.length - 1]));
      });
      ann.push(titel(`(${"ab"[i]}) ${tx(g)}`, ya[i] + " domain"));
    });
    const legende = [r ? `<span style="color:${farbe}">━</span> ${tx("her_gewaehlt")}` : "", zeigeHaupt ? `<span style="color:${grau}">╸╸</span> ${tx("her_haupt")}` : ""];
    if (!KR.druck) ann.push({ text: legende.filter(Boolean).join("   "), xref: "paper", yref: "paper", x: 1, y: 1, xanchor: "right", yanchor: "bottom",
      showarrow: false, font: { size: 12, color: css("--fg") } });
    return [traces, layout({ hovermode: "x", shapes, annotations: ann, showlegend: !!KR.druck,
      xaxis: achse({ title: { text: tx("alter_achse") }, anchor: "y2", range: [x[0], x[x.length - 1]], showgrid: false }),
      yaxis: achse({ domain: dom[0], range: bereiche[0], title: { text: "°C" } }),
      yaxis2: achse({ domain: dom[1], range: bereiche[1], title: { text: "mm" } }) })];
  }

  function baueAenderung(H, r, tx, div) {
    const eng = schmal(div), traces = [], fenster = Object.keys(H.fenster);
    const haupt = H.laeufe.find((x) => x.id === H.haupt);
    const reihen = [...(r ? [[r, css("--serie1"), "her_gewaehlt"]] : []), ...(r && r.id === H.haupt ? [] : [[haupt, css("--muted"), "her_haupt"]])];
    const dom = eng ? zeilen([1, 1], 0.16) : null;
    G.forEach((g, i) => reihen.forEach(([lauf, farbe, name], k) => {
      const a = fenster.map((f) => lauf.aenderung[g][f]), off = reihen.length > 1 ? (k ? 0.13 : -0.13) : 0;
      traces.push({ type: "scatter", mode: "markers", x: fenster.map((_, j) => j + off), y: a.map((z) => z.median), xaxis: i ? "x2" : "x", yaxis: i ? "y2" : "y",
        name: KR.druck ? lauftitel(lauf.id) : tx(name), showlegend: i === 0, // im Druck gibt es keine Auswahl, auf die sich „gewählt“ bezieht
        marker: { color: farbe, size: 9, symbol: a.map((z) => (z.gesichert ? "circle" : "circle-open")), line: { width: 2, color: farbe } },
        error_y: { type: "data", symmetric: false, array: a.map((z) => z.hi - z.median), arrayminus: a.map((z) => z.median - z.lo), color: farbe, thickness: 2, width: 5 },
        customdata: a.map((z) => bereich(z, ND[g])), hovertemplate: `${tx(name)}: %{customdata}<extra></extra>` });
    }));
    const xa = (extra) => achse(Object.assign({ tickvals: fenster.map((_, j) => j), ticktext: fenster.map((f) => F(t("her_ka").replace("{f}", f.replace("-", "–").replace(/\./g, Z.sprache === "de" ? "," : ".")))),
      range: [-0.5, fenster.length - 0.5], showgrid: false, zeroline: false }, extra));
    const ya = (extra) => achse(Object.assign({ zeroline: true, zerolinecolor: css("--fg"), zerolinewidth: 1.5 }, extra));
    return [traces, layout({ hovermode: "closest", showlegend: !!KR.druck,
      xaxis: xa({ domain: eng ? [0, 1] : [0, 0.46], anchor: "y" }), xaxis2: xa({ domain: eng ? [0, 1] : [0.54, 1], anchor: "y2" }),
      yaxis: ya({ domain: eng ? dom[0] : [0, 0.94], title: { text: "°C" } }), yaxis2: ya({ domain: eng ? dom[1] : [0, 0.94], anchor: "x2", title: { text: "mm" } }),
      annotations: [titel(`(${KR.druck ? "a" : "c"}) ` + tx("her_dT"), "y domain", "x domain"), titel(`(${KR.druck ? "b" : "d"}) ` + tx("her_dP"), "y2 domain", "x2 domain")] })];
  }

  function tabelle(H, r, tx) {
    const fenster = Object.keys(H.fenster);
    const kopf = `<tr><th>${tx("lauf")}</th>` + G.flatMap((g) => fenster.map((f) => `<th>${tx(g === "T" ? "her_kopf_T" : "her_kopf_P")}<br>` +
      `${F(t("her_ka").replace("{f}", f.replace("-", "–").replace(/\./g, Z.sprache === "de" ? "," : ".")))}</th>`)).join("") + "</tr>";
    const zeile0 = `<tr class="kennzeichen"><td><strong>${tx("her_legende")}</strong></td>` + G.flatMap((g) => fenster.map((f) => {
      const k = H.kennzeichen[g][f];
      return `<td data-g="${g}" data-f="${f}" data-k="${k}"><span class="marke marke-${k}">${F(marke(k))}</span></td>`;
    })).join("") + "</tr>";
    const rest = H.laeufe.map((l) => `<tr data-lauf="${l.id}" class="${r && l.id === r.id ? "gewaehlt" : ""}"><td><button type="button">${lauftitel(l.id)}</button></td>` +
      G.flatMap((g) => fenster.map((f) => {
        const a = l.aenderung[g][f];
        return `<td class="${a.gesichert ? "sicher" : ""}">${bereich(a, ND[g])}${a.gesichert ? " ✓" : ""}</td>`;
      })).join("") + "</tr>").join("");
    $("her-tabelle").innerHTML = `<thead>${kopf}</thead><tbody>${zeile0}${rest}</tbody>`;
    $("her-tabelle").querySelectorAll("tr[data-lauf]").forEach((z) => {
      z.onclick = () => setze(H.laeufe.find((l) => l.id === z.dataset.lauf).schalter);
    });
  }

  function csvKurven(H, r, d, h) {
    const spalten = ["alter_cal_a_bp"], werte = [];
    [[r && r.id, d], [H.haupt, h]].forEach(([id, q], i) => {
      if (!id || (i && r && r.id === id)) return;
      G.forEach((g) => QS.forEach((k) => {
        spalten.push(`${g === "T" ? temp(id) : "P_ANN"}_${k}_${id}`);
        werte.push(q.rekonstruktion.alter.mean[g][k]);
      }));
    });
    return { name: "kurven", titel: "csv_kurven", spalten, zeilen: h.rekonstruktion.alter.x.map((x, i) => [x, ...werte.map((v) => v[i])]) };
  }
  function csvAenderung(H) {
    return { name: "aenderung", titel: "her_aenderung",
      spalten: ["lauf", ...SCHALTER, "groesse", "fenster_ka", "median", "q2_5", "q97_5", "gesichert", "kennzeichen"],
      zeilen: H.laeufe.flatMap((l) => G.flatMap((g) => Object.entries(l.aenderung[g]).map(([f, a]) =>
        [l.id, ...SCHALTER.map((s) => l.schalter[s]), g === "T" ? temp(l.id) : "P_ANN", f, a.median, a.lo, a.hi, a.gesichert, KR.FT(marke(H.kennzeichen[g][f]))]))),
      kopf: ["Aenderung: Mittel im Fenster minus Mittel 0-2 ka je Stichprobe; gesichert: 95-%-Bereich ohne 0"] };
  }

  KR.ansicht({ key: "herkunft", zeige });
})(window.KR);
