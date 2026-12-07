"use strict";
// Review page for the proposed OCR corpus sample. Everything is local: the data is inline above,
// the images are beside this file, the state is kept in localStorage, and "Export selection"
// downloads selection.json.
(function () {
  const D = JSON.parse(document.getElementById("data").textContent);
  const KEY = "corpus-gallery-" + D.key;
  const byId = new Map(D.docs.map((d) => [d.id, d]));
  const MIN_DOCS = 3;

  // State: only what the reviewer changed; the proposal is the default.
  let S = { pages: {}, dropped: {}, added: {}, kindFix: {}, notes: {}, needMore: {} };
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "null");
    if (saved) S = Object.assign(S, saved);
  } catch (e) { /* a fresh review */ }
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { /* storage full or off */ } };

  const el = (tag, attrs, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") e.className = v;
      else if (k === "text") e.textContent = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== false && v !== undefined && v !== null) e.setAttribute(k, v === true ? "" : v);
    }
    for (const k of kids) if (k !== null && k !== undefined) e.append(k);
    return e;
  };
  const img = (id, n, size) => "img/" + id + "-p" + n + "-" + size + ".jpg";

  const isIn = (d) => !S.dropped[d.id] && (d.proposed || !!S.added[d.id]);
  const pageOn = (d, n) => {
    const o = S.pages[d.id] && S.pages[d.id][n];
    if (o !== undefined) return o;
    return d.picks.some((p) => p.n === n);
  };
  const kindOf = (d) => S.kindFix[d.id] || d.kind;
  const selectedPages = (d) => {
    if (!isIn(d)) return [];
    const all = d.picks.map((p) => ({ n: p.n, role: p.role }))
      .concat(d.strip.map(([n, roles]) => ({ n, role: roles[0] || "other" })));
    return all.filter((p) => pageOn(d, p.n)).sort((a, b) => a.n - b.n);
  };

  // ---- header: filters, counters, export ----
  const bar = document.getElementById("bar");
  const kinds = D.kinds;
  const captures = [...new Set(D.docs.map((d) => d.capture))].sort();
  const roles = ["cover", "first_text", "signature", "numbers", "body", "first_page", "toc", "blank", "other"];
  const opt = (v, label) => el("option", { value: v, text: label || v });
  const fKind = el("select", { onchange: applyFilter }, opt("", "all kinds"), ...kinds.map((k) => opt(k)));
  const fSrc = el("select", { onchange: applyFilter }, opt("", "all sources"), ...captures.map((k) => opt(k)));
  const fRole = el("select", { onchange: applyFilter }, opt("", "all roles"), ...roles.map((k) => opt(k)));
  const counters = el("div", { class: "counters" });
  bar.append(
    el("div", { class: "row" },
      el("h1", { text: "OCR corpus sample" }),
      el("label", { text: "Kind " }, fKind), el("label", { text: "Source " }, fSrc), el("label", { text: "Role " }, fRole),
      el("button", { class: "primary", onclick: exportSelection, text: "Export selection" }),
      el("button", { onclick: resetAll, text: "Reset review" }),
      el("span", { class: "keys", text: "j/k next/previous document, h/l previous/next page, x toggle page, d drop document, Esc close zoom" })),
    counters);

  // ---- documents, grouped by kind ----
  const main = document.getElementById("main");
  const cards = [];
  for (const k of kinds) {
    const docs = D.docs.filter((d) => d.proposed && d.kind === k);
    if (!docs.length) continue;
    const need = el("input", { type: "checkbox", onchange: (e) => { S.needMore[k] = e.target.checked; save(); } });
    need.checked = !!S.needMore[k];
    const sec = el("section", { class: "kind", "data-kind": k },
      el("h2", {}, k, el("label", {}, need, " need more of these")));
    for (const d of docs) sec.append(card(d, false));
    main.append(sec);
  }

  function figure(d, n, size, label, why) {
    const cb = el("input", { type: "checkbox" });
    cb.checked = pageOn(d, n);
    const fig = el("figure", { class: "pg" + (size === "s" ? " small" : ""), "data-n": n });
    const sync = () => { fig.classList.toggle("on", pageOn(d, n)); cb.checked = pageOn(d, n); };
    cb.addEventListener("change", () => { S.pages[d.id] = S.pages[d.id] || {}; S.pages[d.id][n] = cb.checked; save(); sync(); refresh(); });
    fig._toggle = () => { cb.checked = !cb.checked; cb.dispatchEvent(new Event("change")); };
    const im = el("img", { src: img(d.id, n, size), loading: "lazy", alt: "page " + n, title: why || "" });
    im.addEventListener("click", () => zoom(img(d.id, n, "z"), d.name + ", page " + n + (label ? " (" + label + ")" : "")));
    fig.append(im, el("figcaption", {}, cb, el("span", { text: "p" + n }), el("span", { class: "role", text: label || "" })));
    if (why && size !== "s") fig.append(el("span", { class: "why", text: why }));
    sync();
    return fig;
  }

  function card(d, candidate) {
    const c = el("div", { class: "doc", "data-id": d.id });
    c._doc = d;
    const kindSel = el("select", { onchange: (e) => { if (e.target.value === d.kind) delete S.kindFix[d.id]; else S.kindFix[d.id] = e.target.value; save(); refresh(); } },
      ...kinds.map((k) => opt(k, k === d.kind ? k + " (proposed)" : k)));
    kindSel.value = kindOf(d);
    const drop = el("input", { type: "checkbox", onchange: (e) => { S.dropped[d.id] = e.target.checked; save(); c.classList.toggle("dropped", e.target.checked); refresh(); } });
    drop.checked = !!S.dropped[d.id];
    c._drop = () => { drop.checked = !drop.checked; drop.dispatchEvent(new Event("change")); };
    c.classList.toggle("dropped", drop.checked);
    const note = el("textarea", { placeholder: "note", oninput: (e) => { S.notes[d.id] = e.target.value; save(); } });
    note.value = S.notes[d.id] || "";
    const src = [d.capture, d.dpi === "unreliable" ? "dpi ?" : d.dpi + " dpi", d.colour, d.family].filter(Boolean).join(", ");
    c.append(
      el("div", { class: "head" },
        el("span", { class: "name", title: d.path, text: d.name }),
        el("span", { class: "meta", text: d.folder }),
        el("span", { class: "meta", text: d.pages + " pages, " + d.scan_pages + " scan" + (d.sampling !== "all" ? ", read " + d.sampling : "") + (d.year ? ", " + d.year : "") }),
        el("span", { class: "meta", text: src }),
        el("span", { class: "badge" + (d.low ? " low" : ""), title: "second: " + d.second + " " + d.second_score.toFixed(0), text: d.kind + " " + d.score.toFixed(0) + (d.low ? " (unsure)" : "") })),
      el("div", { class: "controls" },
        el("label", {}, "kind ", kindSel),
        el("label", {}, drop, " drop document"),
        note));
    const pages = el("div", { class: "pages" });
    for (const p of d.picks) pages.append(figure(d, p.n, candidate ? "s" : "t", p.role, p.why));
    c.append(pages);
    if (!candidate && d.strip.length) {
      const strip = el("div", { class: "pages" });
      for (const [n, rs] of d.strip) strip.append(figure(d, n, "s", rs.join(", "), ""));
      c.append(el("details", { class: "strip" }, el("summary", { text: "other pages read (" + d.strip.length + ")" }), strip));
    }
    cards.push(c);
    return c;
  }

  // ---- kinds short of documents, with candidates ----
  const short = document.getElementById("short");
  function renderShort() {
    short.replaceChildren(el("h2", { text: "Kinds with fewer than " + MIN_DOCS + " documents selected" }));
    const counts = tally();
    let any = false;
    for (const k of kinds) {
      const n = (counts[k] || { docs: 0 }).docs;
      if (n >= MIN_DOCS) continue;
      any = true;
      const cands = (D.candidates[k] || []).map((id) => byId.get(id)).filter(Boolean);
      const box = el("div", { class: "kind" }, el("h3", { text: k + ": " + n + " selected, " + cands.length + " more candidates" }));
      for (const d of cands) {
        const add = el("input", { type: "checkbox", onchange: (e) => { S.added[d.id] = e.target.checked; save(); refresh(); } });
        add.checked = !!S.added[d.id];
        const pages = el("div", { class: "pages" });
        for (const p of d.picks) pages.append(figure(d, p.n, "s", p.role, p.why));
        box.append(el("div", { class: "cand", "data-id": d.id },
          el("div", {}, el("label", {}, add, " add document"), el("div", { class: "meta", title: d.path, text: d.name }),
            el("div", { class: "meta", text: d.folder }),
            el("div", { class: "meta", text: d.pages + " pages, " + d.capture + ", " + d.dpi + ", score " + d.score.toFixed(0) })),
          pages));
      }
      short.append(box);
    }
    if (!any) short.append(el("p", { text: "Every kind has at least " + MIN_DOCS + " documents selected." }));
  }

  function tally() {
    const t = {};
    for (const d of D.docs) {
      const pages = selectedPages(d);
      if (!pages.length) continue;
      const k = kindOf(d);
      t[k] = t[k] || { docs: 0, pages: 0 };
      t[k].docs += 1;
      t[k].pages += pages.length;
    }
    return t;
  }

  function refresh() {
    const t = tally();
    let docs = 0, pages = 0;
    const spans = [];
    for (const k of kinds) {
      const v = t[k] || { docs: 0, pages: 0 };
      docs += v.docs; pages += v.pages;
      spans.push(el("span", { class: v.docs < MIN_DOCS ? "low" : "", text: k + " " + v.docs + "/" + v.pages }));
    }
    counters.replaceChildren(el("strong", { text: "selected " + docs + " documents, " + pages + " pages" }), ...spans);
    renderShort();
  }

  // ---- filters ----
  function applyFilter() {
    for (const c of cards) {
      const d = c._doc;
      const ok = (!fKind.value || kindOf(d) === fKind.value) && (!fSrc.value || d.capture === fSrc.value) &&
        (!fRole.value || d.picks.some((p) => p.role === fRole.value) || d.strip.some(([, rs]) => rs.includes(fRole.value)));
      c.classList.toggle("hidden", !ok);
    }
    for (const sec of main.querySelectorAll("section.kind")) {
      sec.classList.toggle("hidden", !sec.querySelector(".doc:not(.hidden)"));
    }
  }

  // ---- zoom ----
  const zoomBox = document.getElementById("zoom");
  function zoom(src, caption) {
    zoomBox.querySelector("img").src = src;
    zoomBox.querySelector("p").textContent = caption;
    zoomBox.hidden = false;
  }
  zoomBox.addEventListener("click", () => { zoomBox.hidden = true; });

  // ---- keyboard ----
  let cur = -1, pcur = -1;
  const visible = () => cards.filter((c) => !c.classList.contains("hidden") && c.isConnected && main.contains(c));
  function focusDoc(step) {
    const v = visible();
    if (!v.length) return;
    const i = v.indexOf(cards[cur]);
    const next = v[Math.max(0, Math.min(v.length - 1, i < 0 ? 0 : i + step))];
    if (cards[cur]) cards[cur].classList.remove("focus");
    cur = cards.indexOf(next);
    next.classList.add("focus");
    next.scrollIntoView({ block: "start", behavior: "smooth" });
    setPage(0);
  }
  function figs() {
    const c = cards[cur];
    if (!c) return [];
    return [...c.querySelectorAll("figure.pg")].filter((f) => f.offsetParent !== null);
  }
  function setPage(i) {
    const f = figs();
    document.querySelectorAll("figure.pfocus").forEach((x) => x.classList.remove("pfocus"));
    if (!f.length) { pcur = -1; return; }
    pcur = Math.max(0, Math.min(f.length - 1, i));
    f[pcur].classList.add("pfocus");
  }
  document.addEventListener("keydown", (e) => {
    if (e.target.closest && e.target.closest("textarea, input[type=text], select")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "Escape") { zoomBox.hidden = true; return; }
    if (e.key === "j") focusDoc(1);
    else if (e.key === "k") focusDoc(-1);
    else if (e.key === "l" || e.key === "ArrowRight") setPage(pcur + 1);
    else if (e.key === "h" || e.key === "ArrowLeft") setPage(pcur - 1);
    else if (e.key === "x") { const f = figs()[pcur]; if (f && f._toggle) f._toggle(); }
    else if (e.key === "d") { const c = cards[cur]; if (c && c._drop) c._drop(); }
    else return;
    e.preventDefault();
  });

  // ---- export and reset ----
  function exportSelection() {
    const documents = [], dropped = [];
    for (const d of D.docs) {
      if (S.dropped[d.id]) { dropped.push({ id: d.id, sha256: d.sha256, path: d.path, kind: d.kind, note: S.notes[d.id] || "" }); continue; }
      const pages = selectedPages(d);
      if (!pages.length) continue;
      documents.push({ id: d.id, sha256: d.sha256, path: d.path, kind: d.kind, kind_corrected: kindOf(d), note: S.notes[d.id] || "",
        pages: pages.map((p) => ({ page: p.n, role: p.role })) });
    }
    const out = { version: 1, seed: D.seed, gallery: D.key, exported: new Date().toISOString(), documents, dropped,
      need_more: kinds.filter((k) => S.needMore[k]) };
    const blob = new Blob([JSON.stringify(out, null, 1)], { type: "application/json" });
    const a = el("a", { href: URL.createObjectURL(blob), download: "selection.json" });
    document.body.append(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }
  function resetAll() {
    if (!confirm("Forget every change made in this review?")) return;
    localStorage.removeItem(KEY);
    location.reload();
  }
  // Exposed for a headless check of the export.
  window.corpusSelection = () => { const r = []; for (const d of D.docs) { const p = selectedPages(d); if (p.length) r.push([d.id, kindOf(d), p.map((x) => x.n)]); } return r; };

  refresh();
  applyFilter();
})();
