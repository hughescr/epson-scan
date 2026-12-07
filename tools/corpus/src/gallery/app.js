"use strict";
// Review page for the proposed OCR corpus sample. Everything is local: the data is inline above,
// the images are beside this file, the state is kept in localStorage, "Export selection" downloads
// selection.json and "Import selection" loads one back.
//
// The state is only what the reviewer changed (the proposal is the default) and is keyed by document
// id and page number, so a gallery regenerated from a newer sample reads it again as long as it
// keeps the same storage key (`D.key`) and the same ids.
(function () {
  const D = JSON.parse(document.getElementById("data").textContent);
  const KEY = "corpus-gallery-" + D.key;
  const byId = new Map(D.docs.map((d) => [d.id, d]));
  const bySha = new Map(D.docs.map((d) => [d.sha256, d]));
  const MIN_DOCS = 3;
  const NONE = "none";
  const GRADES = D.grades || [];
  const GRADE_LABEL = { handwritten_page: "handwritten", filled_form: "filled form", annotated: "annotated", none: "not handwriting" };
  const HW_STEP = 60;
  for (const d of D.docs) d._hw = new Map((d.hw || []).map((h) => [h.n, h]));

  const emptyState = () => ({ v: 2, pages: {}, dropped: {}, added: {}, kindFix: {}, notes: {}, needMore: {}, hwFix: {} });
  let S = emptyState();
  function load() {
    S = emptyState();
    try {
      const saved = JSON.parse(localStorage.getItem(KEY) || "null");
      if (saved && typeof saved === "object") S = Object.assign(S, saved);
    } catch (e) { /* a fresh review */ }
  }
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
  const allPages = (d) => d.picks.map((p) => p.n).concat(d.strip.map(([n]) => n));
  // Pages a picture exists for: every page read of a proposed document, the picked ones otherwise.
  const pagesWithImage = (d) => new Set(d.proposed ? allPages(d) : d.picks.map((p) => p.n));
  const selectedPages = (d) => {
    if (!isIn(d)) return [];
    const all = d.picks.map((p) => ({ n: p.n, role: p.role }))
      .concat(d.strip.map(([n, roles]) => ({ n, role: roles[0] || "other" })));
    return all.filter((p) => pageOn(d, p.n)).sort((a, b) => a.n - b.n);
  };

  // ---- handwriting grades: proposed, and the reviewer's ("=" confirms the proposed one) ----
  const hwProposed = (d, n) => { const h = d._hw.get(n); return h ? h.g : NONE; };
  const hwScore = (d, n) => { const h = d._hw.get(n); return h ? h.s : 0; };
  const hwFixOf = (d, n) => (S.hwFix[d.id] || {})[n];
  const hwGrade = (d, n) => { const f = hwFixOf(d, n); return f && f !== "=" ? f : hwProposed(d, n); };
  const hwCorrected = (d, n) => { const f = hwFixOf(d, n); return f === undefined ? "" : (f === "=" ? hwProposed(d, n) : f); };
  function setHwFix(d, n, v) {
    if (v && v === hwProposed(d, n)) v = "=";
    if (!v) {
      const m = S.hwFix[d.id];
      if (m) { delete m[n]; if (!Object.keys(m).length) delete S.hwFix[d.id]; }
    } else {
      (S.hwFix[d.id] = S.hwFix[d.id] || {})[n] = v;
    }
    save();
    for (const f of hwViews.get(d.id + ":" + n) || []) f();
    refreshCounters();
  }
  const hwViews = new Map();
  const onHw = (d, n, f) => {
    const k = d.id + ":" + n;
    if (!hwViews.has(k)) hwViews.set(k, new Set());
    hwViews.get(k).add(f);
  };

  // ---- the page ----
  const bar = document.getElementById("bar");
  const main = document.getElementById("main");
  const short = document.getElementById("short");
  const hwBox = document.getElementById("hw");
  let cards = [];
  let fKind, fSrc, fRole, fHw, counters, hwHide, hwShown = HW_STEP;

  const opt = (v, label) => el("option", { value: v, text: label || v });

  function boot() {
    load();
    cards = [];
    hwViews.clear();
    hwShown = HW_STEP;
    main.replaceChildren();
    buildBar();
    for (const k of D.kinds) {
      const docs = D.docs.filter((d) => d.proposed && d.kind === k);
      if (!docs.length) continue;
      const need = el("input", { type: "checkbox", onchange: (e) => { S.needMore[k] = e.target.checked; save(); } });
      need.checked = !!S.needMore[k];
      const sec = el("section", { class: "kind", "data-kind": k },
        el("h2", {}, k, el("label", {}, need, " need more of these")));
      for (const d of docs) sec.append(card(d, false));
      main.append(sec);
    }
    refresh();
    applyFilter();
  }

  function buildBar() {
    const captures = [...new Set(D.docs.map((d) => d.capture))].sort();
    const roles = ["cover", "first_text", "signature", "numbers", "handwriting", "body", "first_page", "toc", "blank", "other"];
    const keep = (s) => (s ? s.value : "");
    const prev = [keep(fKind), keep(fSrc), keep(fRole), keep(fHw)];
    fKind = el("select", { onchange: applyFilter }, opt("", "all kinds"), ...D.kinds.map((k) => opt(k)));
    fSrc = el("select", { onchange: applyFilter }, opt("", "all sources"), ...captures.map((k) => opt(k)));
    fRole = el("select", { onchange: applyFilter }, opt("", "all roles"), ...roles.map((k) => opt(k)));
    fHw = el("select", { onchange: applyFilter }, opt("", "any page"), opt("any", "any handwriting"),
      ...GRADES.map((g) => opt(g, GRADE_LABEL[g] || g)), opt(NONE, "not handwriting"));
    [fKind, fSrc, fRole, fHw].forEach((s, i) => { s.value = prev[i]; if (s.value !== prev[i]) s.value = ""; });
    counters = el("div", { class: "counters" });
    const file = el("input", { type: "file", accept: ".json,application/json", hidden: true, onchange: onImportFile });
    bar.replaceChildren(
      el("div", { class: "row" },
        el("h1", { text: "OCR corpus sample" }),
        el("label", { text: "Kind " }, fKind), el("label", { text: "Source " }, fSrc), el("label", { text: "Role " }, fRole),
        el("label", { text: "Handwriting " }, fHw),
        el("button", { class: "primary", onclick: exportSelection, text: "Export selection" }),
        el("button", { onclick: () => file.click(), text: "Import selection" }), file,
        el("button", { onclick: resetAll, text: "Reset review" }),
        el("span", { class: "keys", text: "j/k next/previous document, h/l previous/next page, x toggle page, d drop document, 1/2/3/0 handwriting grade of the page (handwritten/form/annotated/none), = confirm it, u unreview, Esc close zoom" })),
      counters);
  }

  // ---- one page tile ----
  function hwControls(d, n, fig) {
    const p = hwProposed(d, n);
    const sel = el("select", { class: "hwsel", title: "handwriting grade of this page", onchange: (e) => setHwFix(d, n, e.target.value) },
      opt("", "hw: " + (p === NONE ? "none" : GRADE_LABEL[p]) + " (proposed)"),
      opt("=", "hw: confirm proposed"),
      ...GRADES.map((g) => opt(g, "hw: " + (GRADE_LABEL[g] || g))),
      opt(NONE, "hw: not handwriting"));
    const badge = el("span", { class: "hwb hidden" });
    const upd = () => {
      const g = hwGrade(d, n), f = hwFixOf(d, n), prop = hwProposed(d, n);
      fig.dataset.hw = g;
      const show = g !== NONE || prop !== NONE;
      badge.className = "hwb hw-" + g + (show ? "" : " hidden") + (f && f !== "=" ? " fixed" : "");
      badge.textContent = (g === NONE ? "not handwriting" : (GRADE_LABEL[g] || g)) +
        (prop !== NONE && (!f || f === "=") ? " " + hwScore(d, n).toFixed(2) : "") + (f === "=" ? " ✓" : (f ? " ✎" : ""));
      const h = d._hw.get(n);
      badge.title = h ? "proposed " + prop + " " + h.s.toFixed(2) + ": " + h.e : "no handwriting evidence for this page";
      sel.value = f === undefined ? "" : f;
    };
    onHw(d, n, upd);
    upd();
    fig._setHw = (v) => setHwFix(d, n, v);
    return [badge, sel];
  }

  function figure(d, n, size, label, why, extra, small) {
    const cb = el("input", { type: "checkbox" });
    const fig = el("figure", { class: "pg" + ((small === undefined ? size === "s" : small) ? " small" : ""), "data-n": n });
    const sync = () => { fig.classList.toggle("on", pageOn(d, n)); cb.checked = pageOn(d, n); };
    cb.addEventListener("change", () => { S.pages[d.id] = S.pages[d.id] || {}; S.pages[d.id][n] = cb.checked; save(); sync(); refresh(); });
    fig._toggle = () => { cb.checked = !cb.checked; cb.dispatchEvent(new Event("change")); };
    const im = el("img", { src: img(d.id, n, size), loading: "lazy", alt: "page " + n, title: why || "" });
    im.addEventListener("click", () => zoom(img(d.id, n, "z"), d.name + ", page " + n + (label ? " (" + label + ")" : "")));
    const [badge, sel] = hwControls(d, n, fig);
    fig.append(im, el("figcaption", {}, cb, el("span", { text: "p" + n }), el("span", { class: "role", text: label || "" }), badge));
    if (extra) fig.append(extra);
    fig.append(sel);
    if (why && size !== "s") fig.append(el("span", { class: "why", text: why }));
    sync();
    return fig;
  }

  function card(d, candidate) {
    const c = el("div", { class: "doc", "data-id": d.id });
    c._doc = d;
    const kindSel = el("select", { onchange: (e) => { if (e.target.value === d.kind) delete S.kindFix[d.id]; else S.kindFix[d.id] = e.target.value; save(); refresh(); } },
      ...D.kinds.map((k) => opt(k, k === d.kind ? k + " (proposed)" : k)));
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

  // ---- handwriting candidates, best score first, to confirm or reject ----
  function matches(g) {
    const f = fHw ? fHw.value : "";
    return !f || (f === "any" ? g !== NONE : g === f);
  }
  function renderHw() {
    const cands = [];
    for (const d of D.docs) {
      const imgs = pagesWithImage(d);
      for (const [n, h] of d._hw) if (h.g !== NONE && imgs.has(n) && matches(hwGrade(d, n))) cands.push({ d, n, h });
    }
    cands.sort((a, b) => b.h.s - a.h.s || (a.d.id < b.d.id ? -1 : a.d.id > b.d.id ? 1 : 0) || a.n - b.n);
    const reviewed = (c) => hwFixOf(c.d, c.n) !== undefined;
    const shownList = cands.filter((c) => !(hwHide && hwHide.checked && reviewed(c)));
    const hide = el("input", { type: "checkbox", onchange: () => { hwShown = HW_STEP; renderHw(); } });
    hide.checked = !!(hwHide && hwHide.checked);
    hwHide = hide;
    const grid = el("div", { class: "pages hwgrid" });
    for (const c of shownList.slice(0, hwShown)) {
      const extra = c.d.proposed ? null : (() => {
        const add = el("input", { type: "checkbox", onchange: (e) => { S.added[c.d.id] = e.target.checked; save(); refresh(); } });
        add.checked = !!S.added[c.d.id];
        return el("label", { class: "addhw", title: "put this document in the selection" }, add, " add document");
      })();
      // A proposed document's picked pages have a thumbnail, its other pages and a candidate's pages a small picture.
      const size = c.d.proposed && c.d.picks.some((p) => p.n === c.n) ? "t" : "s";
      const fig = figure(c.d, c.n, size, c.d.kind, c.h.e, extra, true);
      fig.append(el("span", { class: "meta", title: c.d.path, text: c.d.name }));
      grid.append(fig);
    }
    const more = shownList.length > hwShown
      ? el("button", { onclick: () => { hwShown += HW_STEP; renderHw(); }, text: "show " + Math.min(HW_STEP, shownList.length - hwShown) + " more" })
      : null;
    const done = cands.filter(reviewed).length;
    hwBox.replaceChildren(
      el("h2", { text: "Handwriting candidates" }),
      el("p", { class: "meta", text: cands.length + " pages graded as handwriting" + (fHw && fHw.value ? " (filter: " + fHw.options[fHw.selectedIndex].text + ")" : "") +
        ", best score first; " + done + " reviewed. Confirm a page, change its grade or mark it not handwriting with the control under it." }),
      el("label", { class: "hwhide" }, hide, " hide reviewed"),
      grid, ...(more ? [more] : []));
  }

  // ---- kinds short of documents, with candidates ----
  function renderShort() {
    short.replaceChildren(el("h2", { text: "Kinds with fewer than " + MIN_DOCS + " documents selected" }));
    const counts = tally();
    let any = false;
    for (const k of D.kinds) {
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

  function refreshCounters() {
    const t = tally();
    let docs = 0, pages = 0;
    const spans = [];
    for (const k of D.kinds) {
      const v = t[k] || { docs: 0, pages: 0 };
      docs += v.docs; pages += v.pages;
      spans.push(el("span", { class: v.docs < MIN_DOCS ? "low" : "", text: k + " " + v.docs + "/" + v.pages }));
    }
    const hw = {};
    let reviewed = 0;
    for (const d of D.docs) {
      for (const p of selectedPages(d)) { const g = hwGrade(d, p.n); hw[g] = (hw[g] || 0) + 1; }
      reviewed += Object.keys(S.hwFix[d.id] || {}).length;
    }
    const hwSpan = el("span", { class: "hwcount", text: "handwriting in selection: " + GRADES.map((g) => (GRADE_LABEL[g] || g) + " " + (hw[g] || 0)).join(", ") + "; grades reviewed " + reviewed });
    counters.replaceChildren(el("strong", { text: "selected " + docs + " documents, " + pages + " pages" }), hwSpan, ...spans);
  }

  function refresh() {
    refreshCounters();
    renderShort();
    renderHw();
  }

  // ---- filters ----
  function applyFilter() {
    const hf = fHw.value;
    for (const c of cards) {
      const d = c._doc;
      const hwOk = !hf || allPages(d).some((n) => matches(hwGrade(d, n)));
      const ok = (!fKind.value || kindOf(d) === fKind.value) && (!fSrc.value || d.capture === fSrc.value) &&
        (!fRole.value || d.picks.some((p) => p.role === fRole.value) || d.strip.some(([, rs]) => rs.includes(fRole.value))) && hwOk;
      c.classList.toggle("hidden", !ok);
      for (const f of c.querySelectorAll("figure.pg")) f.classList.toggle("dim", !!hf && !matches(f.dataset.hw || NONE));
    }
    for (const sec of main.querySelectorAll("section.kind")) {
      sec.classList.toggle("hidden", !sec.querySelector(".doc:not(.hidden)"));
    }
    hwShown = HW_STEP;
    renderHw();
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
  const HW_KEYS = { "1": GRADES[0], "2": GRADES[1], "3": GRADES[2], "0": NONE, "=": "=", "u": "" };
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
    else if (e.key in HW_KEYS && HW_KEYS[e.key] !== undefined) { const f = figs()[pcur]; if (f && f._setHw) f._setHw(HW_KEYS[e.key]); }
    else return;
    e.preventDefault();
  });

  // ---- export, import and reset ----
  function buildExport() {
    const documents = [], dropped = [], unselected = [], hwReview = [];
    for (const d of D.docs) {
      if (S.dropped[d.id]) { dropped.push({ id: d.id, sha256: d.sha256, path: d.path, kind: d.kind, note: S.notes[d.id] || "" }); continue; }
      const pages = selectedPages(d);
      if (!pages.length) { if (d.proposed) unselected.push({ id: d.id, sha256: d.sha256 }); continue; }
      documents.push({ id: d.id, sha256: d.sha256, path: d.path, kind: d.kind, kind_corrected: kindOf(d), note: S.notes[d.id] || "",
        pages: pages.map((p) => ({ page: p.n, role: p.role, hw: hwProposed(d, p.n), hw_corrected: hwCorrected(d, p.n), hw_score: Math.round(hwScore(d, p.n) * 1000) / 1000 })) });
    }
    for (const d of D.docs) {
      const sel = new Set(selectedPages(d).map((p) => p.n));
      for (const n of Object.keys(S.hwFix[d.id] || {}).map(Number).sort((a, b) => a - b)) {
        hwReview.push({ id: d.id, sha256: d.sha256, path: d.path, page: n, proposed: hwProposed(d, n), corrected: hwCorrected(d, n), selected: sel.has(n) });
      }
    }
    return { version: 2, seed: D.seed, gallery: D.key, exported: new Date().toISOString(), documents, dropped, unselected,
      need_more: D.kinds.filter((k) => S.needMore[k]), hw_review: hwReview };
  }
  function exportSelection() {
    const blob = new Blob([JSON.stringify(buildExport(), null, 1)], { type: "application/json" });
    const a = el("a", { href: URL.createObjectURL(blob), download: "selection.json" });
    document.body.append(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }

  // The review a selection.json holds replaces the one in this browser. A proposed document the file
  // does not mention keeps its proposed pages (a file lists only documents with pages selected, and
  // the ones dropped or left empty); ids this gallery does not have are counted and skipped.
  function importSelection(obj) {
    const next = emptyState();
    const stats = { documents: 0, dropped: 0, unselected: 0, unknown: 0, hw: 0, pages: 0 };
    const find = (r) => (r && (byId.get(r.id) || bySha.get(r.sha256))) || null;
    const setHw = (d, n, v) => {
      if (!v || !allPages(d).includes(n)) return;
      (next.hwFix[d.id] = next.hwFix[d.id] || {})[n] = v === hwProposed(d, n) ? "=" : v;
      stats.hw += 1;
    };
    const listed = new Map();
    for (const r of Array.isArray(obj.documents) ? obj.documents : []) {
      const d = find(r);
      if (!d) { stats.unknown += 1; continue; }
      listed.set(d.id, r);
    }
    for (const r of Array.isArray(obj.dropped) ? obj.dropped : []) {
      const d = find(r);
      if (!d) { stats.unknown += 1; continue; }
      next.dropped[d.id] = true;
      if (r.note) next.notes[d.id] = r.note;
      stats.dropped += 1;
    }
    for (const r of Array.isArray(obj.unselected) ? obj.unselected : []) {
      const d = find(r);
      if (!d) { stats.unknown += 1; continue; }
      next.pages[d.id] = {};
      for (const n of allPages(d)) next.pages[d.id][n] = false;
      stats.unselected += 1;
    }
    for (const [id, r] of listed) {
      const d = byId.get(id);
      const on = new Set((r.pages || []).map((p) => p.page));
      next.pages[d.id] = {};
      for (const n of allPages(d)) next.pages[d.id][n] = on.has(n);
      stats.pages += [...on].filter((n) => allPages(d).includes(n)).length;
      if (!d.proposed) next.added[d.id] = true;
      if (r.kind_corrected && r.kind_corrected !== d.kind && D.kinds.includes(r.kind_corrected)) next.kindFix[d.id] = r.kind_corrected;
      if (r.note) next.notes[d.id] = r.note;
      for (const p of r.pages || []) setHw(d, p.page, p.hw_corrected);
      stats.documents += 1;
    }
    for (const r of Array.isArray(obj.hw_review) ? obj.hw_review : []) {
      const d = find(r);
      if (!d) { stats.unknown += 1; continue; }
      setHw(d, r.page, r.corrected);
    }
    for (const k of Array.isArray(obj.need_more) ? obj.need_more : []) if (D.kinds.includes(k)) next.needMore[k] = true;
    S = next;
    save();
    boot();
    return stats;
  }
  function onImportFile(e) {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";
    if (!f) return;
    f.text().then((t) => {
      let obj;
      try { obj = JSON.parse(t); } catch (err) { alert("That file is not JSON."); return; }
      if (!obj || !Array.isArray(obj.documents)) { alert("That file is not a selection.json."); return; }
      if (Object.keys(S.pages).length + Object.keys(S.dropped).length + Object.keys(S.hwFix).length + Object.keys(S.added).length &&
        !confirm("Replace the review in this browser with the one in that file?")) return;
      const st = importSelection(obj);
      alert("Imported: " + st.documents + " documents with pages, " + st.dropped + " dropped, " + st.unselected + " left empty, " + st.hw +
        " handwriting grades; " + st.unknown + " entries are not in this gallery and were skipped.");
    });
  }
  function resetAll() {
    if (!confirm("Forget every change made in this review?")) return;
    localStorage.removeItem(KEY);
    boot();
  }

  // Exposed for a headless check of the export, the import and the saved state.
  window.corpusSelection = () => {
    const r = [];
    for (const d of D.docs) { const p = selectedPages(d); if (p.length) r.push([d.id, kindOf(d), p.map((x) => x.n)]); }
    return r;
  };
  window.corpus = { boot, state: () => S, key: KEY, export: buildExport, import: importSelection, hw: hwGrade, setHw: (id, n, v) => setHwFix(byId.get(id), n, v) };

  boot();
})();
