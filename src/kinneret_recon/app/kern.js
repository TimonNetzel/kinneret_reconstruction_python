// App Klimarekonstruktion, Kern: Zustand, Daten, Farben, Plotly-Helfer, Texte (docs/app_konzept.md). Die Ansichten liegen in
// eigenen Dateien und melden sich mit KR.ansicht({key, init, zeige}) an; die Reihenfolge der Skripte ist die
// Reihenfolge der Reiter. Laeuft offline, auch ueber file://.
(function () {
  "use strict";

  const D = (window.KR_DATEN = window.KR_DATEN || {});
  const K = D.katalog;
  const TX = window.KR_TEXTE;
  const $ = (id) => document.getElementById(id);

  // ---------------------------------------------------------------------------------------------------------------
  // Zustand (pro Geraet im Browser gespeichert; ohne Speicher laeuft die App mit Voreinstellungen)

  const SPEICHER = {
    get(k, d) {
      try { const v = localStorage.getItem("kr-" + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; }
    },
    set(k, v) { try { localStorage.setItem("kr-" + k, JSON.stringify(v)); } catch (e) { /* ohne Speicher */ } },
  };
  const LAEUFE = new Map(K.laeufe.map((l) => [l.id, l]));
  const FAKTOREN = new Map(K.faktoren.map((f) => [f.key, f]));
  // Standort-Register: Standort eines Laufs und sein Standardlauf (katalog.json, "standorte")
  const STANDORTE = new Map(K.standorte.map((s) => [s.key, s]));
  // Modell eines Laufs: "biom" (Paper, T_DJF) oder "taxa" (Klimawerte je Pollentyp, T_ANN; nur mit privaten Daten).
  // Laeufe verschiedener Modelle werden nie im selben Diagramm verglichen, weil ihre Temperaturgroesse verschieden ist.
  const modell = (id) => (LAEUFE.get(id) || {}).modell || "biom";
  const MIT_TAXA = K.laeufe.some((l) => l.modell === "taxa");
  const standardLauf = (key, m) => {
    const s = STANDORTE.get(key);
    if (m === "biom" && s && s.standard_lauf_biom) return s.standard_lauf_biom;
    if (s && s.standard_lauf && LAEUFE.has(s.standard_lauf)) return s.standard_lauf;
    const l = K.laeufe.find((x) => x.standort === key && x.app_json);
    return l ? l.id : K.standard_lauf;
  };
  const Z = Object.assign({
    sprache: (navigator.language || "de").toLowerCase().startsWith("de") ? "de" : "en",
    thema: "auto", ansicht: "rekonstruktion", lauf: K.standard_lauf, achse: "alter", art: null,
    faktor: "klima_prior", basis: null, auswahl: null, extra: [], baender: false, vergleich: [],
  }, SPEICHER.get("zustand", {}));
  if (!LAEUFE.has(Z.lauf) || !LAEUFE.get(Z.lauf).app_json) Z.lauf = K.standard_lauf;
  if (!FAKTOREN.has(Z.faktor)) Z.faktor = K.faktoren[0].key;
  const merke = () => SPEICHER.set("zustand", Z);

  const t = (k) => (TX[Z.sprache] && TX[Z.sprache][k]) || TX.de[k] || k;
  // Text passend zum Modell des gewaehlten Laufs: beim Taxon-Modell "<k>_taxa", falls vorhanden, und dessen
  // Temperaturgroesse (T_ANN statt T_DJF)
  function tm(k) {
    if (modell(Z.lauf) !== "taxa") return t(k);
    const eigen = TX[Z.sprache][k + "_taxa"] || TX.de[k + "_taxa"] || t(k);
    return eigen.replace(/DJF/g, LAEUFE.get(Z.lauf).temperatur.slice(2));
  }
  // Gruppen (Biome bzw. Pollentypen) und Taxa des Modells: beim Taxon-Modell ist jeder Pollentyp eine eigene Gruppe
  const sicht = (d, st) => (d.modell !== "taxa" ? st :
    { biome: d.gruppen, taxa: { namen: d.gruppen.namen, biom: d.gruppen.namen.map((_, i) => i) } });
  const L = (o) => (o ? o[Z.sprache] || o.de || "" : "");
  // Druckstil fuer den Abbildungsexport (export.js): solange gesetzt, liefern css(), layout(), achse() usw. die Werte
  // fuer eine Abbildung im Format der Zeitschrift (hell, Masse in pt, Schriftgroesse druck.schrift)
  let druck = null;
  const DRUCK_FARBEN = { "--bg": "#ffffff", "--bg2": "#ffffff", "--fg": "#000000", "--muted": "#555555",
    "--line": "#999999", "--accent": "#1f5f8b", "--warn": "#a4410e", "--plot-grid": "#e3e3e3", "--base": "#000000",
    "--serie1": "#257de0", "--serie2": "#f47230" };
  function mitDruck(stil, fn) {
    const alt = druck;
    druck = stil;
    try { return fn(); } finally { druck = alt; }
  }
  const css = (v) => (druck ? DRUCK_FARBEN[v] : getComputedStyle(document.documentElement).getPropertyValue(v).trim());
  const locale = () => (Z.sprache === "de" ? "de-DE" : "en-GB");
  const fmt = (x, nd) => (x === null || x === undefined || !isFinite(x) ? "–" :
    Number(x).toLocaleString(locale(), { minimumFractionDigits: nd, maximumFractionDigits: nd }));
  const fmtS = (x, nd) => (x === null || x === undefined || !isFinite(x) ? "–" : (x > 0 ? "+" : "") + fmt(x, nd));

  // ---------------------------------------------------------------------------------------------------------------
  // Daten laden: eingebettet (KR_DATEN), komprimiert eingebettet (eine Datei) oder als JS-Datei nachladen (Ordner)

  const cache = {};
  let laedt = 0;
  function ladeAnzeige(d) {
    laedt += d;
    $("laden").hidden = laedt <= 0;
  }
  function ladeSkript(src) {
    return new Promise((ok, fehler) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = ok;
      s.onerror = () => fehler(new Error(src));
      document.head.appendChild(s);
    });
  }
  async function entpacke(el) {
    const bin = Uint8Array.from(atob(el.textContent.trim()), (c) => c.charCodeAt(0));
    const strom = new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"));
    return JSON.parse(await new Response(strom).text());
  }
  function lade(schluessel, eingebettet, datei) {
    if (!cache[schluessel]) {
      cache[schluessel] = (async () => {
        ladeAnzeige(1);
        try {
          if (D[schluessel]) return D[schluessel];
          const el = eingebettet && document.getElementById(eingebettet);
          if (el) D[schluessel] = await entpacke(el);
          else await ladeSkript(datei);
          if (!D[schluessel]) throw new Error(schluessel);
          return D[schluessel];
        } finally {
          ladeAnzeige(-1);
        }
      })();
      cache[schluessel].catch(() => delete cache[schluessel]);
    }
    return cache[schluessel];
  }
  const ladeLauf = (id) => lade("lauf/" + id, "kr-lauf-" + id, "daten/laeufe/" + id + ".js");
  const ladeStandort = (key) => lade("standort/" + key, null, "daten/standort_" + key + ".js");
  // Moderne raeumliche Validierung (Shared37-Baseline, unabhaengig von Lauf und Standort)
  const ladeValidierung = () => lade("validierung", null, "daten/validierung.js");

  // ---------------------------------------------------------------------------------------------------------------
  // Farben: eine Farbe je Lauf ueber alle Ansichten (farbsehschwaechen-taugliche Palette nach Tol und Okabe-Ito)

  const PALETTE = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#E69F00", "#009E73",
    "#D55E00", "#0072B2", "#CC79A7", "#999933", "#882255", "#44AA99"];
  const farben = new Map();
  function farbe(id) {
    if (!farben.has(id)) {
      const frei = PALETTE.filter((c) => ![...farben.values()].includes(c));
      farben.set(id, frei.length ? frei[0] : PALETTE[farben.size % PALETTE.length]);
    }
    return farben.get(id);
  }
  function alpha(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }
  function dunkel() {
    if (druck) return false;
    return Z.thema === "dark" || (Z.thema === "auto" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }
  function dichteSkala() {
    return dunkel()
      ? [[0, "rgba(0,0,0,0)"], [0.02, "#10324f"], [0.3, "#1f6aa5"], [0.7, "#69b3e7"], [1, "#e3f2ff"]]
      : [[0, "rgba(255,255,255,0)"], [0.02, "#e3eef9"], [0.3, "#7fb2dc"], [0.7, "#2a6fb0"], [1, "#0b2d5c"]];
  }

  // ---------------------------------------------------------------------------------------------------------------
  // Plotly-Grundeinstellungen. Tippen oder Klicken in ein Diagramm zeigt nur die Werte. Auf Touch-Geraeten (Handy,
  // Tablet) zieht ein Finger nichts auf, damit Wischen die Seite scrollt, und es gibt keinen Doppelklick (ein Tipp
  // loest sonst zwei Klicks aus, und der zweite setzte die Achsen zurueck); gezoomt und zurueckgesetzt wird ueber die
  // Leiste des Diagramms. Mit der Maus zieht man einen Zoom-Rahmen, ein Doppelklick setzt ihn zurueck.

  const TOUCH = window.matchMedia("(pointer: coarse)").matches;
  const PLOT_CONFIG = {
    responsive: true, displaylogo: false, scrollZoom: false, doubleClick: TOUCH ? false : "reset+autosize",
    modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines", "hoverClosestCartesian",
      "hoverCompareCartesian"],
    modeBarButtonsToAdd: [{ name: "kr-export", title: "Export", icon: Plotly.Icons.disk,
      click: (gd) => KR.oeffneExport && KR.oeffneExport(gd) }],
    toImageButtonOptions: { format: "png", scale: 2 },
  };
  const DRUCK_SCHRIFT = "Helvetica, Arial, 'Liberation Sans', 'Nimbus Sans', sans-serif";
  function achse(extra) {
    const a = Object.assign({ gridcolor: css("--plot-grid"), zerolinecolor: css("--line"), linecolor: css("--line"),
      tickcolor: css("--line"), automargin: true }, extra);
    if (druck) {
      Object.assign(a, { linecolor: "#000000", tickcolor: "#000000", linewidth: 0.6, showline: true, ticks: "outside",
        ticklen: 2.5, tickwidth: 0.6, gridwidth: 0.5, zerolinewidth: 0.6, zeroline: !!(extra && extra.zerolinecolor),
        title: Object.assign({}, a.title, { standoff: 3, font: { size: druck.schrift } }),
        tickfont: Object.assign({}, a.tickfont, { size: druck.schrift - 1 }) });
    }
    return a;
  }
  function layout(extra) {
    if (druck) {
      return Object.assign({ paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff", showlegend: false,
        separators: Z.sprache === "de" ? ",." : ".,", dragmode: false }, extra, {
        autosize: false, font: { color: "#000000", family: DRUCK_SCHRIFT, size: druck.schrift },
        margin: { l: 2, r: 4, t: Math.round(druck.schrift * 1.8), b: 2, pad: 0 },
      }); // eine Legende (showlegend) setzt export.js als Text ueber das Diagramm
    }
    return Object.assign({
      autosize: true, paper_bgcolor: css("--bg"), plot_bgcolor: css("--bg"), showlegend: false,
      font: { color: css("--fg"), family: "system-ui, -apple-system, Segoe UI, Roboto, sans-serif", size: 12 },
      margin: { l: 60, r: 14, t: 26, b: 44 }, separators: Z.sprache === "de" ? ",." : ".,",
      hoverlabel: { bgcolor: css("--bg2"), bordercolor: css("--line"), font: { color: css("--fg") } },
      dragmode: TOUCH ? false : "zoom",
    }, extra);
  }
  // Zeilen eines Diagramms untereinander: Bereiche der y-Achsen (von oben), Anteile in hoehen
  function zeilen(hoehen, abstand) {
    const summe = hoehen.reduce((a, b) => a + b, 0);
    const frei = 1 - abstand * (hoehen.length - 1);
    let oben = 1;
    return hoehen.map((h) => {
      const unten = oben - (frei * h) / summe;
      const d = [Math.max(0, unten), oben];
      oben = unten - abstand;
      return d;
    });
  }
  // Titel oben links ueber einem Feld; ref/xref z. B. "y2 domain"/"x2 domain" fuer Felder nebeneinander
  function titel(text, ref, xref) {
    return { text, xref: xref || "paper", yref: ref, x: 0, y: 1, xanchor: "left", yanchor: "bottom", showarrow: false,
      font: { size: 12, color: druck ? "#000000" : css("--muted") } };
  }
  function band(x, lo, hi, color, a, yaxis, name) {
    return [
      { x, y: lo, yaxis, type: "scatter", mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x, y: hi, yaxis, type: "scatter", mode: "lines", line: { width: 0 }, fill: "tonexty",
        fillcolor: alpha(color, a), hoverinfo: "skip", name, showlegend: false },
    ];
  }

  // // Texte, Thema, Reiter

  // Ansichten, deren Texte sich nach dem Modell des gewaehlten Laufs richten
  const JE_LAUF = "#ansicht-rekonstruktion, #ansicht-gewichte, #ansicht-transferfunktionen, #ansicht-lauf";
  function setzeTexte() {
    document.documentElement.lang = Z.sprache;
    document.querySelectorAll("[data-t]").forEach((el) => {
      el.innerHTML = F((el.closest(JE_LAUF) ? tm : t)(el.dataset.t));
    });
    document.querySelectorAll("[data-modell]").forEach((el) => { el.hidden = el.dataset.modell !== modell(Z.lauf); });
    document.querySelectorAll("[data-t-title]").forEach((el) => { el.title = FT(t(el.dataset.tTitle)); });
    $("sprache").textContent = Z.sprache === "de" ? "EN" : "DE";
    PLOT_CONFIG.modeBarButtonsToAdd[0].title = FT(t("export_titel"));
    document.title = FT(t("app_titel")) + " · " + (D["standort/" + aktuellerStandort()] ? FT(L(D["standort/" + aktuellerStandort()].name)) : "");
  }
  function setzeThema() {
    if (Z.thema === "auto") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = Z.thema;
    $("thema").textContent = FT(t("thema_" + Z.thema));
  }
  function setzeAnsicht() {
    document.querySelectorAll(".reiter button").forEach((b) => b.setAttribute("aria-selected", b.dataset.ansicht === Z.ansicht));
    ansichten.forEach((a) => { $("ansicht-" + a.key).hidden = a.key !== Z.ansicht; });
  }
  const aktuellerStandort = () => (LAEUFE.get(Z.lauf) || K.laeufe[0]).standort;
  // Laeufe des gewaehlten Standorts (Auswahllisten, Vergleiche, Sensitivitaet)
  const amStandort = (l) => l.standort === aktuellerStandort();
  function waehleStandort(key) {
    if (key === aktuellerStandort() || !STANDORTE.has(key)) return;
    Object.assign(Z, { lauf: standardLauf(key), vergleich: [], extra: [], basis: null, auswahl: null });
    merke();
  }

  function umschalter(id, wert, beiWahl) {
    const el = $(id);
    el.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", b.dataset.wert === wert);
      b.onclick = () => beiWahl(b.dataset.wert);
    });
  }

  const ROLLEN_FOLGE = ["referenz", "variante", "sensitivitaet", "validierung", "experiment"];
  const GRUPPEN_FOLGE = Object.keys(K.gruppen);
  function laufOptionen(select, gewaehlt, filter) {
    select.innerHTML = "";
    const option = (l) => {
      const o = document.createElement("option");
      o.value = l.id;
      o.textContent = ([standardLauf(l.standort), standardLauf(l.standort, "biom")].includes(l.id) ? "★ " : "") + FT(L(l.titel));
      o.selected = l.id === gewaehlt;
      return o;
    };
    const taxa = K.laeufe.filter((l) => l.modell === "taxa" && l.app_json && amStandort(l) && (!filter || filter(l)));
    if (taxa.length) { // Reihenfolge des Index: Hauptlauf zuerst
      const grp = document.createElement("optgroup");
      grp.label = FT(t("gruppe_taxa"));
      grp.append(...taxa.map(option));
      select.appendChild(grp);
    }
    for (const rolle of ROLLEN_FOLGE) {
      const ls = K.laeufe.filter((l) => l.rolle === rolle && l.modell !== "taxa" && l.app_json && amStandort(l) && (!filter || filter(l)));
      if (!ls.length) continue;
      const grp = document.createElement("optgroup");
      grp.label = (MIT_TAXA ? FT(t("gruppe_paper")) + " · " : "") + FT(L(K.rollen[rolle]));
      ls.sort((a, b) => (GRUPPEN_FOLGE.indexOf(gruppeVon(a)) - GRUPPEN_FOLGE.indexOf(gruppeVon(b))) ||
        FT(L(a.titel)).localeCompare(FT(L(b.titel)), locale()));
      grp.append(...ls.map(option));
      select.appendChild(grp);
    }
  }
  const gruppeVon = (l) => (l.faktor && FAKTOREN.has(l.faktor) ? FAKTOREN.get(l.faktor).gruppe : "referenz");
  const stufeLabel = (l, faktor) => {
    const f = FAKTOREN.get(faktor);
    const s = f && l.stufen && f.stufen.find((x) => x.key === l.stufen[faktor]);
    return s ? L(s.label) : "–";
  };

  // Formeln in Texten: LaTeX-Schreibweise zwischen $...$ (z. B. "$T_\mathrm{DJF}$ [°C]"), umgesetzt nach HTML
  // (kursive Variablen, echte Indizes; versteht auch Plotly), reinem Text (Unicode) oder LaTeX. Gleiche Regeln wie
  // kinneret_recon/formel.py.
  const GRIECH = { alpha: "α", beta: "β", gamma: "γ", delta: "δ", kappa: "κ", mu: "μ", rho: "ρ", phi: "φ", tau: "τ", sigma: "σ", psi: "ψ", chi: "χ",
    Sigma: "Σ", Delta: "Δ", Gamma: "Γ" };
  const SYMBOL = { ldots: "…", dots: "…", cdot: "·", times: "×", pm: "±", ",": " ", ";": " ", "%": "%" };
  const RELATION = { sim: "∼", le: "≤", ge: "≥", to: "→", approx: "≈" };
  const FUNKTION = new Set(["log", "exp", "ln"]);
  const MIT_ARGUMENT = new Set(["mathrm", "text", "hat"]);
  const TIEF = Object.fromEntries([..."0123456789+-()aehijklmnoprstuvx"].map((c, k) => [c, [..."₀₁₂₃₄₅₆₇₈₉₊₋₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"][k]]));
  const HOCH = Object.fromEntries([..."0123456789+-()n"].map((c, k) => [c, [..."⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿ"][k]]));
  const BEFEHL = /\\([A-Za-z]+|.)/y;
  function mathe(s, html) {
    let i = 0;
    const out = [];
    const e = html ? esc : (x) => x;
    const befehl = () => { BEFEHL.lastIndex = i; const m = BEFEHL.exec(s); i = BEFEHL.lastIndex; return m; };
    const gruppe = () => {
      if (s[i] === "{") {
        let tiefe = 1;
        const j = ++i;
        while (i < s.length && tiefe) { tiefe += s[i] === "{" ? 1 : s[i] === "}" ? -1 : 0; i++; }
        return s.slice(j, i - 1);
      }
      if (s[i] === "\\") {
        const m = befehl();
        return MIT_ARGUMENT.has(m[1]) && i < s.length ? m[0] + "{" + gruppe() + "}" : m[0];
      }
      return s[i++];
    };
    while (i < s.length) {
      const c = s[i];
      if (c === "\\") {
        const n = befehl()[1];
        if (n === "mathrm" || n === "text") out.push(e(gruppe()));
        else if (n === "hat") {
          const inner = mathe(gruppe(), html);
          out.push(inner.endsWith("</i>") ? inner.slice(0, -4) + "̂</i>" : inner + "̂");
        } else if (GRIECH[n]) out.push(html && n[0] === n[0].toLowerCase() ? `<i>${GRIECH[n]}</i>` : GRIECH[n]);
        else if (FUNKTION.has(n)) out.push(n + " ");
        else if (RELATION[n]) out.push(` ${RELATION[n]} `);
        else if (n in SYMBOL) out.push(SYMBOL[n]);
        else out.push(e(n));
      } else if (c === "_" || c === "^") {
        i++;
        const inner = mathe(gruppe(), html);
        if (html) { const tag = c === "_" ? "sub" : "sup"; out.push(`<${tag}>${inner}</${tag}>`); } else {
          const tab = c === "_" ? TIEF : HOCH;
          out.push(inner && [...inner].every((x) => tab[x]) ? [...inner].map((x) => tab[x]).join("") : c + inner);
        }
      } else if (/[A-Za-z]/.test(c)) {
        let j = i;
        while (j < s.length && /[A-Za-z]/.test(s[j])) j++;
        out.push(html ? `<i>${s.slice(i, j)}</i>` : s.slice(i, j));
        i = j;
      } else if (s.startsWith("{,}", i)) { out.push(","); i += 3; } else if ("{} ".includes(c)) i++;
      else if ("=<>".includes(c)) { out.push(` ${e(c)} `); i++; } else if (c === ",") { out.push(", "); i++; } else { out.push(e(c)); i++; }
    }
    return out.join("").replace(/^ +| +$/g, "");
  }
  const LATEX_TEXT = { "\\": "\\textbackslash{}", "%": "\\%", "&": "\\&", "#": "\\#", _: "\\_", "{": "\\{", "}": "\\}",
    "~": "\\textasciitilde{}", "^": "\\textasciicircum{}", " ": "\\," };
  function formel(s, modus) {
    modus = modus || "html";
    return String(s ?? "").split("$").map((teil, k) => {
      if (!teil) return "";
      if (k % 2) return modus === "latex" ? `$${teil}$` : mathe(teil, modus === "html");
      if (modus === "html") return esc(teil);
      return modus === "latex" ? [...teil].map((x) => LATEX_TEXT[x] || x).join("") : teil;
    }).join("");
  }
  const F = (s) => formel(s, "html"); // fuer innerHTML und Plotly-Beschriftungen
  const FT = (s) => formel(s, "text"); // fuer Auswahllisten und title-Attribute

  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  // Vergleichslaeufe (gemeinsam fuer mehrere Ansichten): Chips zum Entfernen, Auswahl zum Hinzufuegen
  const MAX_VERGLEICH = 6;
  function vergleichsAuswahl(container, beiAenderung) {
    Z.vergleich = Z.vergleich.filter((id) => id !== Z.lauf && LAEUFE.has(id) && LAEUFE.get(id).app_json &&
      amStandort(LAEUFE.get(id)) && modell(id) === modell(Z.lauf));
    container.innerHTML = "";
    const chips = document.createElement("div");
    chips.className = "chips";
    Z.vergleich.forEach((id) => {
      const c = document.createElement("span");
      c.className = "chip";
      c.innerHTML = `<span class="farbe" style="background:${farbe(id)}"></span>${F(L(LAEUFE.get(id).titel))}`;
      const x = document.createElement("button");
      x.textContent = "✕";
      x.title = FT(t("entfernen"));
      x.onclick = () => { Z.vergleich = Z.vergleich.filter((v) => v !== id); merke(); beiAenderung(); };
      c.appendChild(x);
      chips.appendChild(c);
    });
    container.appendChild(chips);
    if (Z.vergleich.length < MAX_VERGLEICH) {
      const sel = document.createElement("select");
      laufOptionen(sel, null, (l) => l.id !== Z.lauf && !Z.vergleich.includes(l.id) && modell(l.id) === modell(Z.lauf));
      const leer = document.createElement("option");
      leer.value = "";
      leer.textContent = FT(t("vergleich_hinzu"));
      leer.selected = true;
      sel.prepend(leer);
      sel.onchange = () => { if (sel.value) { Z.vergleich.push(sel.value); merke(); beiAenderung(); } };
      container.appendChild(sel);
    }
    return [Z.lauf, ...Z.vergleich];
  }
  const schmal = (el) => (druck ? druck.breite < 12 : el.clientWidth < 700);

  // Diagramm zeichnen und fuer den Export anmelden. baue() liefert [traces, layout] und wird beim Export im Druckstil
  // erneut aufgerufen (mitDruck); info: name (Dateiname), titel (Text-Schluessel), hoehe(breite_cm) in cm,
  // laeufe (Lauf-IDs fuer die Kopfzeilen der CSV), csv() -> [{name, titel, spalten, zeilen}]
  function plot(div, baue, info) {
    div._krFigur = Object.assign({ baue }, info);
    if (TOUCH && !div._krTipp) {
      div._krTipp = true;
      div.addEventListener("touchend", tippe, true);
    }
    const [traces, lay] = baue();
    return Plotly.react(div, traces, lay, PLOT_CONFIG);
  }
  // Tipp in ein Diagramm: Werte an der Stelle zeigen. Die Maus-Ereignisse, die der Browser einem Tipp nachschickt,
  // werden unterdrueckt; sonst zaehlt Plotly zwei Klicks und blendet die Werte beim folgenden mouseout wieder aus.
  function tippe(e) {
    const p = e.changedTouches[0];
    const ziel = p && document.elementFromPoint(p.clientX, p.clientY);
    if (!ziel || !ziel.classList.contains("nsewdrag") || !this.contains(ziel)) return;
    e.preventDefault();
    const subplot = ziel.parentNode.getAttribute("class");
    Plotly.Fx.hover(this, { clientX: p.clientX, clientY: p.clientY, target: ziel }, subplot);
  }

  // Register der Ansichten
  const ansichten = [];
  // Pollentyp als HTML: Gattungen und Arten kursiv, Familien und das Wort „type“ nicht
  const taxon = (name) => (/(aceae|oideae)$/.test(name) ? esc(name) : esc(name).replace(/^(.*?)( type)?$/, "<i>$1</i>$2"));

  window.KR = {
    taxon,
    D, K, Z, TX, $, t, tm, L, modell, MIT_TAXA, sicht, css, locale, fmt, fmtS, esc, merke, LAEUFE, FAKTOREN, ladeLauf, ladeStandort,
    ladeValidierung, farbe, alpha,
    dunkel, dichteSkala, TOUCH, PLOT_CONFIG, achse, layout, zeilen, titel, band, setzeTexte, setzeThema, setzeAnsicht,
    STANDORTE, standardLauf, amStandort, waehleStandort, aktuellerStandort, umschalter, laufOptionen, gruppeVon,
    stufeLabel, ROLLEN_FOLGE, GRUPPEN_FOLGE, ansichten, vergleichsAuswahl, schmal, formel, F, FT, ansicht: (a) => ansichten.push(a), plot, mitDruck,
    get druck() { return druck; },
  };
})();
