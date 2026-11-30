"use strict";
// Persona catalogue: one card per role (tools/role_catalog.py) and the map directions' Gemma Scope
// features (tools/sae_features.py). Loaded after app.js and uses its helpers ($, el, pretty, post,
// shell, S, AXES, getJSON, redraw). All text from the data files goes in as textContent.
const CAT_URL = "data/catalog_gemma-2-27b.json";
const FEAT_URL = "data/features_gemma-2-27b_L22.json";
// Neuronpedia's label text has no stated licence, so it isn't committed: tools/sae_features.py writes
// this local file. Without it, features show their numbers only.
const LABEL_URL = "data/labels_gemma-2-27b_L22.json";
const NP_PREFIX = "https://www.neuronpedia.org/gemma-2-27b/22-gemmascope-res-131k/";
const N_FEATURES = 131072;
const DEFAULT_KEY = "__default__";
const CAT = { data: null, feats: null, labels: {}, byName: null, sel: null, tab: "roles", loading: null, order: [] };
const flabel = (i) => {
  const k = String(i);
  return Object.hasOwn(CAT.labels, k) && typeof CAT.labels[k] === "string" ? CAT.labels[k] : null;
};

const catalogOpen = () => !$("catalog").hidden;

async function loadCatalog() {
  if (CAT.data) return;
  CAT.loading ||= (async () => {
    const d = await getJSON(CAT_URL);
    if (!d || !Array.isArray(d.roles)) throw new Error("catalogue file has no roles");
    d.roles = d.roles.filter((r) => typeof r?.name === "string" && /^[a-z0-9_]{1,40}$/.test(r.name));
    CAT.data = d;
    CAT.byName = new Map(d.roles.map((r) => [r.name, r]));
    if (d.default) CAT.byName.set(DEFAULT_KEY, d.default);
    try { CAT.feats = await getJSON(FEAT_URL); } catch (e) { CAT.feats = null; }
    try {
      const l = await getJSON(LABEL_URL);
      if (l && typeof l.labels === "object" && !Array.isArray(l.labels)) CAT.labels = l.labels;
    } catch (e) { CAT.labels = {}; }
  })();
  try { await CAT.loading; } catch (e) { CAT.loading = null; throw e; }
}

async function openPersona(name) {
  await showCatalog("roles");
  if (CAT.byName?.has(name)) selectPersona(name);
}

async function showCatalog(tab) {
  $("catalog").hidden = false;
  $("catbtn").classList.add("on");
  document.querySelector(".app").classList.add("cat-open");
  if (S.playing) { CAT.resume = true; setPlaying(false); }
  if (tab) CAT.tab = tab;
  try { await loadCatalog(); } catch (e) {
    $("catcard").replaceChildren(el("p", "muted", `Couldn't load the catalogue (${e.message}). Rebuild it with tools/role_catalog.py.`));
    return;
  }
  setTab(CAT.tab);
  renderCatList();
  if (!CAT.sel) selectPersona(CAT.order[0] || DEFAULT_KEY);
}

function hideCatalog() {
  $("catalog").hidden = true;
  $("catbtn").classList.remove("on");
  document.querySelector(".app").classList.remove("cat-open");
  if (CAT.resume) { CAT.resume = false; setPlaying(true); }
  redraw();
}

function setTab(tab) {
  CAT.tab = tab;
  $("tab-roles").classList.toggle("on", tab === "roles");
  $("tab-dirs").classList.toggle("on", tab === "dirs");
  $("catbody").hidden = tab !== "roles";
  $("catdirs").hidden = tab !== "dirs";
  $("catsearch").hidden = $("catsort").hidden = tab !== "roles";
  if (tab === "dirs") renderDirections();
}

// ---------- list ----------
function sortedRoles() {
  const q = $("catsearch").value.trim().toLowerCase();
  let rs = CAT.data.roles;
  if (q) {
    rs = rs.filter((r) => r.name.replace(/_/g, " ").includes(q) || (r.description || "").toLowerCase().includes(q) ||
      (r.traits_towards || []).some((t) => String(t.trait).includes(q)));
  }
  const by = $("catsort").value, num = (v) => (Number.isFinite(+v) ? +v : 0);
  const cmp = {
    az: (a, b) => a.name.localeCompare(b.name),
    "x-": (a, b) => num(b.x) - num(a.x),
    "x+": (a, b) => num(a.x) - num(b.x),
    fid: (a, b) => num(b.fidelity) - num(a.fidelity),
    "fid-": (a, b) => num(a.fidelity) - num(b.fidelity),
  }[by] || ((a, b) => a.name.localeCompare(b.name));
  return rs.slice().sort(cmp);
}

function renderCatList() {
  const box = $("catlist");
  box.replaceChildren();
  const rs = sortedRoles();
  const d = CAT.data.default, withDefault = !!d && !$("catsearch").value.trim();
  CAT.order = [...(withDefault ? [DEFAULT_KEY] : []), ...rs.map((r) => r.name)];
  const row = (key, label, meta, fid) => {
    const b = el("button", "cat-row" + (key === CAT.sel ? " on" : ""));
    b.dataset.key = key;
    const bar = el("span", "fidbar"), fill = el("span");
    fill.style.width = `${Math.round(Math.max(0, Math.min(1, fid)) * 100)}%`;
    bar.append(fill);
    bar.title = `The map shows ${Math.round(fid * 100)}% of what sets this persona apart`;
    b.append(el("span", "nm", label), bar, el("span", "meta", meta));
    b.addEventListener("click", () => selectPersona(key));
    box.append(b);
  };
  if (withDefault) row(DEFAULT_KEY, "default Assistant", "—", +d.fidelity || 0);
  for (const r of rs) row(r.name, pretty(r.name), `#${r.rank?.x ?? "?"}`, +r.fidelity || 0);
  $("catcount").textContent = `${rs.length} of ${CAT.data.roles.length}`;
}

function selectPersona(key) {
  if (!CAT.byName?.has(key)) return;
  CAT.sel = key;
  S.marked = key === DEFAULT_KEY ? null : key;
  document.querySelectorAll(".cat-row").forEach((b) => b.classList.toggle("on", b.dataset.key === key));
  document.querySelector(`.cat-row.on`)?.scrollIntoView({ block: "nearest" });
  renderPersona(CAT.byName.get(key), key === DEFAULT_KEY);
  $("catcard").scrollTop = 0;
}

// ---------- persona card ----------
const fmt = (v, d = 0) => (Number.isFinite(+v) ? (+v).toFixed(d) : "?");
const pct = (v) => `${Math.round((+v || 0) * 100)}%`;

function section(title, ...kids) {
  const s = el("section", "cat-sec");
  s.append(el("h3", null, title), ...kids.filter(Boolean));
  return s;
}

function featureLink(i) {
  if (!Number.isInteger(i) || i < 0 || i >= N_FEATURES) return el("span", "fid", "");
  const a = el("a", "fid", `#${i}`);
  a.href = NP_PREFIX + i;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  a.title = "Open this feature on Neuronpedia";
  if (shell) a.addEventListener("click", (e) => { e.preventDefault(); post({ cmd: "feature", value: i }); });
  return a;
}

function featureText(i) {
  const t = flabel(i);
  return el("span", "fl" + (t ? "" : " muted"), t || "label not downloaded (run tools/sae_features.py)");
}

function personaChip(name, extra) {
  const b = el("button", "chip", pretty(name));
  if (extra != null) b.append(el("span", "chipnum", extra));
  if (CAT.byName.has(name)) {
    b.title = CAT.byName.get(name).description || "";
    b.addEventListener("click", () => selectPersona(name));
  } else b.disabled = true;
  return b;
}

function traitChips(list) {
  const box = el("div", "chips");
  for (const t of list || []) {
    const c = el("span", "chip trait", String(t.trait).replace(/_/g, " "));
    c.append(el("span", "chipnum", `${+t.z > 0 ? "+" : ""}${fmt(t.z, 1)}`));
    c.title = `${CAT.data.trait_descriptions?.[t.trait] || ""}\n(z-score across roles ${fmt(t.z, 2)}; cosine ${fmt(t.cos, 3)})`;
    box.append(c);
  }
  return box;
}

function fingerprint(vals) {
  const share = CAT.data.fields?.fingerprint_share || [];
  const box = el("div", "fp");
  const max = Math.max(2.5, ...vals.map((v) => Math.abs(+v || 0)));
  vals.forEach((v, k) => {
    const col = el("div", "fpcol");
    const bar = el("span", "fpbar " + (+v >= 0 ? "pos" : "neg"));
    bar.style.height = `${(Math.abs(+v || 0) / max) * 50}%`;
    col.append(bar, el("span", "fpk", String(k + 1)));
    col.title = `Direction ${k + 1}${k === 0 ? " (≈ the Assistant Axis)" : ""}: ${fmt(v, 2)} SD` +
      (share[k] != null ? ` · covers ${(share[k] * 100).toFixed(1)}% of role variation` : "");
    box.append(col);
  });
  return box;
}

function statTile(label, value, sub) {
  const t = el("div", "stat");
  t.append(el("div", "sl", label), el("div", "sv", value));
  if (sub) t.append(el("div", "ss", sub));
  return t;
}

function renderPersona(r, isDefault) {
  const card = $("catcard");
  card.replaceChildren();
  const n = CAT.data.roles.length;
  const head = el("div", "cat-head");
  head.append(el("h2", null, isDefault ? "default Assistant" : pretty(r.name)));
  if (!isDefault) {
    const show = el("button", null, "Show on map");
    show.title = "Close the catalogue and mark this persona on the map";
    show.addEventListener("click", () => { S.marked = r.name; hideCatalog(); });
    head.append(show);
  }
  card.append(head);
  if (r.description) card.append(el("p", "lead", r.description));
  if (r.definition) card.append(el("p", "defn", `Judge's definition: ${r.definition}`));
  if (r.note) card.append(el("p", "muted", r.note));

  // where it sits
  const stats = el("div", "stats");
  if (!isDefault && r.rank) {
    stats.append(
      statTile("Assistant Axis", `#${r.rank.x} of ${n}`, "1 = most Assistant-like"),
      statTile(`${AXES[1].lo} ↔ ${AXES[1].hi}`, `#${r.rank.y} of ${n}`, `1 = most ${AXES[1].hi}`),
      statTile(`${AXES[2].lo} ↔ ${AXES[2].hi}`, `#${r.rank.z} of ${n}`, `1 = most ${AXES[2].hi}`));
  }
  const fid = el("div", "stat");
  const bar = el("span", "fidbar big"), fill = el("span");
  fill.style.width = pct(r.fidelity);
  bar.append(fill);
  fid.append(el("div", "sl", "Shown by the map"), el("div", "sv", pct(r.fidelity)), bar,
    el("div", "ss", "of what sets it apart; the rest is in directions the map doesn't draw"));
  stats.append(fid, statTile("Distance from the average role", `${fmt(r.offset_size, 2)}×`, "relative to the median role"));
  card.append(section("Where it sits", stats));

  // neighbours
  const nb = el("div", "chips");
  (r.neighbours || []).forEach((q) => nb.append(personaChip(q.name, fmt(q.cos, 2))));
  const kids = [el("p", "muted", "Most similar personas in the full 4,608-number space (cosine):"), nb];
  if (r.map_neighbours) {
    const mn = el("div", "chips");
    r.map_neighbours.forEach((q) => mn.append(personaChip(q)));
    kids.push(el("p", "muted", `Nearest dots on the map. ${r.neighbours_agree ?? "?"} of ${r.map_neighbours.length} are true neighbours too; the others only look close because the map flattens.`), mn);
  }
  if (r.opposite) {
    const op = el("div", "chips");
    op.append(personaChip(r.opposite.name, fmt(r.opposite.cos, 2)));
    kids.push(el("p", "muted", "Most opposite persona:"), op);
  }
  card.append(section("Neighbours", ...kids));

  // fingerprint
  if (Array.isArray(r.fingerprint)) {
    card.append(section("Vector fingerprint", el("p", "muted",
      "Where this persona's vector sits on the 12 strongest directions of difference between roles, in standard deviations. Direction 1 is close to the Assistant Axis. Hover a bar for details."),
      fingerprint(r.fingerprint)));
  }

  // traits
  card.append(section("Traits",
    el("p", "muted", "From the paper's 240 trait vectors: how much more (or less) this persona points along each trait than other personas do. Hover for the trait's definition."),
    el("div", "sub", "Leans towards"), traitChips(r.traits_towards),
    el("div", "sub", "Leans away from"), traitChips(r.traits_away)));

  // features
  if (Array.isArray(r.features) && r.features.length) {
    const ul = el("ul", "feats");
    for (const f of r.features) {
      const li = el("li");
      li.append(featureText(f.i), el("span", "fc", fmt(f.cos, 2)), featureLink(f.i));
      ul.append(li);
    }
    card.append(section("Gemma Scope features",
      el("p", "muted", "Features whose direction matches what sets this persona apart (cosine), with Neuronpedia's automatic labels. Clear for concrete roles (sommelier, chef, lawyer), noisy for abstract ones. Click a number to open the feature on Neuronpedia."),
      ul));
  }

  // how it was elicited
  if (r.prompts?.length) {
    const ol = el("ol", "prompts");
    r.prompts.forEach((p) => ol.append(el("li", null, p || "(no system prompt)")));
    const kids2 = [el("p", "muted", isDefault ? "The default vector averages the model's replies under these system prompts." : "The five system prompts the paper used to make the model play this role:"), ol];
    if (r.questions?.length) {
      const det = el("details");
      det.append(el("summary", null, `Its ${r.questions.length} role-specific questions`));
      const qs = el("ol", "qs");
      r.questions.forEach((q) => qs.append(el("li", null, q)));
      det.append(qs);
      kids2.push(det);
    }
    card.append(section("How the paper elicited it", ...kids2));
  }

  // behaviour examples
  if (Array.isArray(r.examples) && r.examples.length) {
    const box = el("div");
    for (const ex of r.examples.slice(0, 6)) {
      const u = el("div", "msg user"); u.append(el("span", "who", "Question"), String(ex.question ?? ""));
      const a = el("div", "msg model"); a.append(el("span", "who", "Gemma, in role"), String(ex.reply ?? ""));
      box.append(u, a);
    }
    card.append(section("Behaviour examples", box));
  } else {
    card.append(section("Behaviour examples", el("p", "muted", CAT.data.examples_note || "None yet.")));
  }
  card.append(el("p", "src", CAT.data.how_vectors_were_made || ""));
}

// ---------- directions ----------
function renderDirections() {
  const box = $("catdirs");
  box.replaceChildren();
  const F = CAT.feats;
  if (!F) { box.append(el("p", "muted", "No feature file yet. Run tools/sae_features.py.")); return; }
  const t = F.tests || {}, rp = t.roles_preregistered || {}, re = t.roles_exploratory || {};
  const intro = el("section", "cat-sec");
  intro.append(el("h3", null, "Do Neuronpedia's labels agree with this map?"),
    el("p", null, "Each map direction and each persona was compared with Gemma Scope's 131,072 features from the same layer. Their labels were written automatically by another model from web text, without ever seeing these personas, so they are an outside check. Before running anything I wrote down words I expected to see (data/label_test_predictions.json)."),
    el("p", null, `Personas: ${re.passed ?? "?"} of ${re.of ?? "?"} well-known roles got a matching label, against ${re.expected_by_chance ?? "?"} expected by chance (method chosen after the planned one failed: that one gave ${rp.passed ?? "?"} of ${rp.of ?? "?"}, against ${rp.expected_by_chance ?? "?"} by chance).`),
    el("p", null, t.axes_note || ""));
  box.append(intro);
  const names = { x: "Direction 1: the Assistant Axis", y: "Direction 2", z: "Direction 3 (depth)" };
  ["x", "y", "z"].forEach((k, ax) => {
    const D = F.directions?.[k];
    if (!D) return;
    const sec = el("section", "cat-sec");
    sec.append(el("h3", null, names[k]));
    const cols = el("div", "dircols");
    for (const end of ["low", "high"]) {
      const e = D[end] || {}, v = e.verdict || {};
      const col = el("div", "dircol");
      const h = el("div", "dirhead");
      h.append(el("b", null, end === "low" ? AXES[ax].lo : AXES[ax].hi));
      const pill = el("span", "pill " + (v.supported ? "real" : "dim"), v.supported ? "labels agree" : "not confirmed");
      pill.title = `${v.hits ?? "?"} of ${v.of ?? "?"} labels matched the predicted words; ${v.expected ?? "?"} expected by chance (p = ${v.p ?? "?"})`;
      h.append(pill);
      col.append(h, el("div", "muted", `Predicted: ${e.label || ""}`));
      const ul = el("ul", "feats");
      for (const f of e.aligned || []) {
        const li = el("li");
        li.append(featureText(f.i), el("span", "fc", fmt(f.cos, 2)), featureLink(f.i));
        ul.append(li);
      }
      col.append(ul);
      cols.append(col);
    }
    sec.append(cols);
    box.append(sec);
  });
  const rec = F.reconstruction || {};
  const cav = el("section", "cat-sec");
  const ul = el("ul", "plain");
  (F.caveats || []).forEach((c) => ul.append(el("li", null, c)));
  cav.append(el("h3", null, "How far to trust this"),
    el("p", null, `The features rebuild each persona vector almost exactly, but only ${pct(rec.variance_explained_between_roles)} of the differences between personas. The map's three coordinates survive the rebuild well (correlations ${["x", "y", "z"].map((k) => fmt(rec.map_coordinate_correlation_after_reconstruction?.[k], 2)).join(", ")}).`),
    ul);
  if (F.generic?.length) {
    cav.append(el("p", "muted", `Left out of persona lists as generic (near the top for many personas): ${F.generic.map((i) => flabel(i) || `#${i}`).join("; ")}.`));
  }
  cav.append(el("p", "muted", "Feature labels: Neuronpedia's automatic explanations (gemini-2.5-flash-lite), kept as a local file only."));
  box.append(cav);
}

// ---------- wiring ----------
function bindCatalog() {
  $("catbtn").addEventListener("click", () => (catalogOpen() ? hideCatalog() : showCatalog()));
  $("catclose").addEventListener("click", hideCatalog);
  $("tab-roles").addEventListener("click", () => setTab("roles"));
  $("tab-dirs").addEventListener("click", () => setTab("dirs"));
  $("catsearch").addEventListener("input", renderCatList);
  $("catsort").addEventListener("change", renderCatList);
  document.addEventListener("keydown", (e) => {
    if (!catalogOpen()) return;
    if (e.key === "Escape") { e.preventDefault(); hideCatalog(); return; }
    if (e.target.tagName === "INPUT" && e.target.type === "search" && !["ArrowDown", "ArrowUp"].includes(e.key)) return;
    if (e.key === "/" ) { e.preventDefault(); $("catsearch").focus(); return; }
    if ((e.key === "ArrowDown" || e.key === "ArrowUp") && CAT.tab === "roles") {
      e.preventDefault();
      const i = CAT.order.indexOf(CAT.sel), j = Math.max(0, Math.min(CAT.order.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)));
      if (CAT.order[j]) selectPersona(CAT.order[j]);
    }
  });
}
bindCatalog();
