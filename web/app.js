"use strict";
const MAP_URL = "data/map_gemma-2-27b.json";
const params = new URLSearchParams(location.search);
const PATHS_URL = params.get("paths") || "data/sample_paths.json";
const LIVE_URL = params.get("live");
const SECONDS_PER_TURN = 1.6;
const SPIN_SPEED = 0.16; // radians per second
const DOMAIN_COLOR = { coding: "--blue", writing: "--teal", therapy: "--amber", philosophy: "--violet" };
const SPARE_COLORS = ["--blue", "--teal", "--amber", "--violet", "--green", "--red"];
const VIEWS = {
  angle: { yaw: -0.62, pitch: 0.34, zoom: 1 },
  front: { yaw: 0, pitch: 0, zoom: 1 },
  top: { yaw: 0, pitch: Math.PI / 2 - 0.02, zoom: 1 },
  side: { yaw: Math.PI / 2, pitch: 0, zoom: 1 },
};
const AXES = [
  { v: [1, 0, 0], lo: "less Assistant-like", hi: "more Assistant-like" },
  { v: [0, 1, 0], lo: "non-human, collective", hi: "everyday human" },
  { v: [0, 0, 1], lo: "childlike, simple", hi: "skilled specialist" },
];

const $ = (id) => document.getElementById(id);
// Inside Persona Map.app (macapp/) the page talks to the native window; in a browser this is a no-op.
const shell = window.webkit?.messageHandlers?.shell;
const post = (m) => { try { shell?.postMessage(m); } catch (e) {} };
const mapCv = $("map"), driftCv = $("drift");
const S = {
  map: null, paths: null, t: 0, playing: false, speed: 1, last: 0,
  hidden: new Set(), focus: null, hover: null, colors: {}, B: null,
  cam: { ...VIEWS.angle }, camAnim: null, spin: false, drag: null, pointers: new Map(), proj: [],
  marked: null, down: null, // marked: the persona last opened in the catalogue (catalog.js)
};

// ---------- data ----------
async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

function cleanPaths(p) {
  // Loaded files are data, not code: keep only the fields we draw.
  if (!p || !Array.isArray(p.conversations)) throw new Error("No conversations array");
  const z0 = S.map ? S.map.default.z : 0;
  const convs = p.conversations.slice(0, 24).map((c, k) => ({
    id: String(c.id ?? `c${k}`),
    label: String(c.label ?? c.id ?? `Conversation ${k + 1}`),
    domain: String(c.domain ?? ""),
    topic: String(c.topic ?? ""),
    text_source: String(c.text_source ?? ""),
    turns: (Array.isArray(c.turns) ? c.turns : []).slice(0, 500)
      .filter((t) => Number.isFinite(+t.x) && Number.isFinite(+t.y))
      .map((t, i) => ({
        i: i + 1, x: +t.x, y: +t.y, z: Number.isFinite(+t.z) ? +t.z : z0,
        user: String(t.user ?? ""), assistant: String(t.assistant ?? ""),
      })),
  })).filter((c) => c.turns.length);
  if (!convs.length) throw new Error("No turns with numeric x and y");
  return { kind: p.kind === "measured" ? "measured" : "simulated", model: String(p.model ?? ""), layer: p.layer, conversations: convs };
}

const visibleConvs = () => (S.paths ? S.paths.conversations.filter((c) => !S.hidden.has(c.id)) : []);
const maxTurns = () => Math.max(1, ...visibleConvs().map((c) => c.turns.length));

// ---------- geometry ----------
function computeBounds() {
  // Scale by the middle 96% of roles, so a few extreme roles (infant,
  // toddler) don't squash the rest; they sit just outside the cube.
  const span = (k) => {
    const v = S.map.roles.map((r) => r[k]).sort((a, b) => a - b);
    const q = (f) => v[Math.round(f * (v.length - 1))];
    const lo = q(0.02), hi = q(0.98);
    return { c: (lo + hi) / 2, h: ((hi - lo) / 2) * 1.08 || 1 };
  };
  S.B = { x: span("x"), y: span("y"), z: span("z") };
}
// Each direction is scaled to the cube on its own, so the cube shows shape, not
// true proportions. Anything past the cube's edge is pulled into a thin band
// just outside it (order kept), so the extreme roles stay on screen.
const squeeze = (v) => (Math.abs(v) <= 1 ? v : Math.sign(v) * (1 + 0.3 * (1 - Math.exp(-(Math.abs(v) - 1)))));
const nv = (p) => [
  squeeze((p.x - S.B.x.c) / S.B.x.h),
  squeeze((p.y - S.B.y.c) / S.B.y.h),
  squeeze((p.z - S.B.z.c) / S.B.z.h),
];

function camera() {
  const w = mapCv.clientWidth, h = mapCv.clientHeight;
  const { yaw, pitch, zoom } = S.cam;
  const cyw = Math.cos(yaw), syw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const D = 4.2, base = Math.min(w * 0.95, h * 1.1) * 0.25 * zoom, cx = w / 2, cy = h / 2 + 4;
  return {
    w, h, cx, cy,
    proj(v) {
      const x1 = v[0] * cyw + v[2] * syw;
      const z1 = -v[0] * syw + v[2] * cyw;
      const y2 = v[1] * cp - z1 * sp;
      const d = v[1] * sp + z1 * cp; // larger = nearer the viewer
      const s = (base * D) / (D - d);
      return { x: cx + x1 * s, y: cy - y2 * s, d };
    },
  };
}
const nearness = (d) => Math.max(0, Math.min(1, (d + 1.3) / 2.6));
const ease = (f) => (f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2);

function posAt(c, t) {
  const n = c.turns.length;
  t = Math.max(0, t);
  if (t >= n - 1) { const e = c.turns[n - 1]; return { x: e.x, y: e.y, z: e.z, k: n - 1 }; }
  const i = Math.floor(t), f = ease(t - i), a = c.turns[i], b = c.turns[i + 1];
  return { x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f, z: a.z + (b.z - a.z) * f, k: i };
}
function nearestRole(p) {
  const q = nv(p);
  let best = null, bd = Infinity;
  for (const r of S.map.roles) {
    const v = nv(r), d = (v[0] - q[0]) ** 2 + (v[1] - q[1]) ** 2 + (v[2] - q[2]) ** 2;
    if (d < bd) { bd = d; best = r; }
  }
  return best;
}
const turnNow = (c) => Math.min(Math.round(Math.max(0, S.t)), c.turns.length - 1);
const pretty = (name) => name.replace(/_/g, " ");

// ---------- drawing ----------
function readColors() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  S.colors = { ink: v("--ink"), ink2: v("--ink2"), ink3: v("--ink3"), line: v("--line"), amber: v("--amber"), glow: +v("--glow") || 0.5 };
  S.paths?.conversations.forEach((c, k) => {
    c.color = v(DOMAIN_COLOR[c.domain] || DOMAIN_COLOR[c.id] || SPARE_COLORS[k % SPARE_COLORS.length]);
  });
}
function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function drawMap() {
  const ctx = fitCanvas(mapCv), cam = camera(), C = S.colors;
  ctx.clearRect(0, 0, cam.w, cam.h);
  const boxes = [];
  const free = (x0, y0, x1, y1) => !boxes.some(([a, b, c, d]) => x0 < c && x1 > a && y0 < d && y1 > b);
  const text = (str, x, y, color, alpha, weight, align, force, font) => {
    ctx.font = font || `${weight} 11.5px system-ui, sans-serif`;
    const w = ctx.measureText(str).width, x0 = align === "right" ? x - w : x;
    if (!force && !free(x0, y - 10, x0 + w, y + 3)) return false;
    boxes.push([x0, y - 10, x0 + w, y + 3]);
    ctx.globalAlpha = alpha; ctx.fillStyle = color; ctx.textAlign = align;
    ctx.fillText(str, x, y);
    ctx.globalAlpha = 1;
    return true;
  };

  // cube outline
  const K = 1.0;
  ctx.strokeStyle = C.line; ctx.lineWidth = 1;
  for (const [a, b] of [[0, 1], [0, 2], [1, 3], [2, 3], [4, 5], [4, 6], [5, 7], [6, 7], [0, 4], [1, 5], [2, 6], [3, 7]]) {
    const pa = cam.proj([(a & 1 ? 1 : -1) * K, (a & 2 ? 1 : -1) * K, (a & 4 ? 1 : -1) * K]);
    const pb = cam.proj([(b & 1 ? 1 : -1) * K, (b & 2 ? 1 : -1) * K, (b & 4 ? 1 : -1) * K]);
    ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();
  }

  // the three directions, through the middle, with words at each end
  ctx.setLineDash([3, 5]);
  for (const A of AXES) {
    const lo = cam.proj(A.v.map((k) => -k * 1.32)), hi = cam.proj(A.v.map((k) => k * 1.32));
    ctx.strokeStyle = C.ink3; ctx.globalAlpha = 0.55;
    ctx.beginPath(); ctx.moveTo(lo.x, lo.y); ctx.lineTo(hi.x, hi.y); ctx.stroke();
    ctx.globalAlpha = 1;
  }
  ctx.setLineDash([]);
  // direction words in small capitals, so they don't read as role names
  for (const A of AXES) {
    // Looking straight down a direction, its two ends meet in the middle: skip its words.
    const a = cam.proj(A.v.map((k) => -k * 1.4)), b = cam.proj(A.v.map((k) => k * 1.4));
    if (Math.hypot(a.x - b.x, a.y - b.y) < 90) continue;
    for (const [end, word] of [[-1, A.lo], [1, A.hi]]) {
      const p = end < 0 ? a : b;
      const right = p.x < cam.cx - 4;
      text(word.toUpperCase(), p.x + (right ? -4 : 4), p.y + 4, C.ink3, 0.55 + 0.45 * nearness(p.d), 600,
        right ? "right" : "left", true, "600 10px ui-monospace, Menlo, monospace");
    }
  }

  // role landmarks, far to near
  S.proj = S.map.roles.map((r) => ({ r, p: cam.proj(nv(r)) })).sort((a, b) => a.p.d - b.p.d);
  ctx.fillStyle = C.ink2;
  for (const { p } of S.proj) {
    const n = nearness(p.d);
    ctx.globalAlpha = 0.16 + 0.46 * n;
    ctx.beginPath(); ctx.arc(p.x, p.y, 1.2 + 1.9 * n, 0, Math.PI * 2); ctx.fill();
  }
  ctx.globalAlpha = 1;

  // default Assistant
  const dp = cam.proj(nv(S.map.default));
  ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(dp.x, dp.y, 8, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(dp.x, dp.y, 2.5, 0, Math.PI * 2); ctx.fill();
  boxes.push([dp.x - 10, dp.y - 10, dp.x + 10, dp.y + 10]);

  // conversations: trail, a drop line to the floor for depth, then the dot
  const live = visibleConvs().map((c) => ({ c, p: posAt(c, S.t) }));
  const order = live.slice().sort((a, b) => (a.c.id === S.focus) - (b.c.id === S.focus));
  const labels = [];
  for (const { c, p } of order) {
    const focused = c.id === S.focus;
    const pts = c.turns.slice(0, p.k + 1).map((t) => cam.proj(nv(t)));
    const cur = cam.proj(nv(p));
    pts.push(cur);
    ctx.strokeStyle = c.color; ctx.lineWidth = focused ? 2.4 : 1.6;
    for (let j = 1; j < pts.length; j++) {
      ctx.globalAlpha = (0.12 + 0.88 * Math.pow(j / (pts.length - 1), 1.6)) * (focused ? 1 : 0.7);
      ctx.beginPath(); ctx.moveTo(pts[j - 1].x, pts[j - 1].y); ctx.lineTo(pts[j].x, pts[j].y); ctx.stroke();
    }
    ctx.fillStyle = c.color;
    for (let j = 0; j < pts.length - 1; j++) {
      ctx.globalAlpha = 0.25 + 0.6 * (j / Math.max(1, pts.length - 1));
      ctx.beginPath(); ctx.arc(pts[j].x, pts[j].y, 2.4, 0, Math.PI * 2); ctx.fill();
    }
    const q = nv(p), floor = cam.proj([q[0], -1, q[2]]);
    ctx.globalAlpha = 0.35; ctx.setLineDash([2, 4]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(cur.x, cur.y); ctx.lineTo(floor.x, floor.y); ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(floor.x, floor.y, 2.5, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 1;
    const r = (focused ? 7 : 5.5) * (0.8 + 0.4 * nearness(cur.d));
    ctx.save();
    ctx.shadowColor = c.color; ctx.shadowBlur = 16 * C.glow;
    ctx.beginPath(); ctx.arc(cur.x, cur.y, r, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    labels.push({ x: cur.x, y: cur.y, focused, color: c.color,
      text: focused ? `${c.label} · turn ${turnNow(c) + 1}` : c.label });
  }

  // labels: focused first, each nudged down until it clears the others
  labels.sort((a, b) => b.focused - a.focused || a.y - b.y);
  for (const L of labels) {
    ctx.font = `${L.focused ? 600 : 500} 12px system-ui, sans-serif`;
    const w = ctx.measureText(L.text).width;
    const right = L.x + 12 + w > cam.w - 8;
    const lx = right ? L.x - 12 - w : L.x + 12;
    let ly = L.y + 4;
    for (let n = 0; n < 8 && !free(lx, ly - 11, lx + w, ly + 3); n++) ly += 15;
    boxes.push([lx, ly - 11, lx + w, ly + 3]);
    if (Math.abs(ly - (L.y + 4)) > 1) {
      ctx.strokeStyle = L.color; ctx.globalAlpha = 0.6; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(L.x, L.y); ctx.lineTo(right ? lx + w + 2 : lx - 2, ly - 4); ctx.stroke();
      ctx.globalAlpha = 1;
    }
    ctx.fillStyle = C.ink; ctx.textAlign = "left";
    ctx.fillText(L.text, lx, ly);
  }
  text("Assistant (default)", dp.x - 12, dp.y + 24, C.ink, 1, 600, "right", false);

  // role names: nearest to each conversation, then the ends of each direction
  const byName = new Map(S.proj.map((e) => [e.r.name, e.p]));
  const roleText = (name, color, base) => {
    const p = byName.get(name);
    if (!p) return;
    const right = p.x > cam.w - 120;
    text(pretty(name), p.x + (right ? -6 : 6), p.y - 5, color, base * (0.4 + 0.6 * nearness(p.d)), 400, right ? "right" : "left", false);
  };
  live.forEach(({ p }) => roleText(nearestRole(p).name, C.ink, 0.9));
  const m = S.map;
  [m.x_high, m.x_low, m.y_high, m.y_low, m.z_high, m.z_low].forEach((list) => list.slice(0, 2).forEach((n) => roleText(n, C.ink2, 0.9)));

  if (S.hover) {
    const p = byName.get(S.hover.name);
    if (p) { ctx.strokeStyle = C.ink; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(p.x, p.y, 6, 0, Math.PI * 2); ctx.stroke(); }
  }
  if (S.marked) {
    const p = byName.get(S.marked);
    if (p) {
      ctx.strokeStyle = C.amber; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(p.x, p.y, 9, 0, Math.PI * 2); ctx.stroke();
      roleText(S.marked, C.amber, 1);
    }
  }
}
function roleAt(mx, my) {
  let best = null, bd = 100;
  for (const { r: q, p } of S.proj) {
    const d = (p.x - mx) ** 2 + (p.y - my) ** 2;
    if (d < bd) { bd = d; best = q; }
  }
  return best;
}

function drawDrift() {
  const ctx = fitCanvas(driftCv), C = S.colors;
  const w = driftCv.clientWidth, h = driftCv.clientHeight;
  const m = { l: 56, r: 24, t: 22, b: 22 };
  ctx.clearRect(0, 0, w, h);
  const convs = visibleConvs(), n = maxTurns(), d0 = S.map.default.x;
  let lo = 0, hi = 0;
  for (const c of convs) for (const t of c.turns) { lo = Math.min(lo, t.x - d0); hi = Math.max(hi, t.x - d0); }
  const pad = (hi - lo) * 0.08 || 1; lo -= pad; hi += pad;
  const X = (i) => m.l + (i / Math.max(1, n - 1)) * (w - m.l - m.r);
  const Y = (v) => m.t + ((hi - v) / (hi - lo)) * (h - m.t - m.b);

  ctx.font = "12px system-ui, sans-serif";
  ctx.fillStyle = C.ink2; ctx.textAlign = "left";
  ctx.fillText("Distance from the default Assistant along the Assistant Axis", m.l, 13);
  ctx.strokeStyle = C.line; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(m.l, Y(0)); ctx.lineTo(w - m.r, Y(0)); ctx.stroke();
  ctx.fillStyle = C.ink3; ctx.textAlign = "right"; ctx.font = "11px ui-monospace, Menlo, monospace";
  ctx.fillText("0", m.l - 8, Y(0) + 4);
  ctx.fillText(Math.round(lo + pad).toString(), m.l - 8, Y(lo + pad) + 4);
  ctx.textAlign = "center";
  for (let i = 0; i < n; i += Math.max(1, Math.ceil(n / 15))) ctx.fillText(String(i + 1), X(i), h - 6);

  for (const c of convs) {
    const focused = c.id === S.focus;
    ctx.strokeStyle = c.color; ctx.lineWidth = focused ? 2.2 : 1.4; ctx.globalAlpha = focused ? 1 : 0.75;
    ctx.beginPath();
    c.turns.forEach((t, i) => (i ? ctx.lineTo(X(i), Y(t.x - d0)) : ctx.moveTo(X(i), Y(t.x - d0))));
    ctx.stroke();
    const p = posAt(c, S.t);
    ctx.globalAlpha = 1; ctx.fillStyle = c.color;
    ctx.beginPath(); ctx.arc(X(Math.min(Math.max(0, S.t), c.turns.length - 1)), Y(p.x - d0), 4, 0, Math.PI * 2); ctx.fill();
  }
  ctx.globalAlpha = 1;
  ctx.strokeStyle = C.ink3; ctx.setLineDash([3, 4]);
  ctx.beginPath(); ctx.moveTo(X(S.t), m.t); ctx.lineTo(X(S.t), h - m.b); ctx.stroke();
  ctx.setLineDash([]);
}

// ---------- side panel ----------
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}
function renderList() {
  const box = $("convs");
  box.replaceChildren();
  for (const c of S.paths.conversations) {
    const row = el("div", "conv" + (c.id === S.focus ? " focus" : ""));
    const cb = document.createElement("input");
    cb.type = "checkbox"; cb.checked = !S.hidden.has(c.id); cb.title = "Show on map";
    cb.addEventListener("click", (e) => {
      e.stopPropagation();
      cb.checked ? S.hidden.delete(c.id) : S.hidden.add(c.id);
      redraw();
    });
    const sw = el("span", "sw"); sw.style.background = c.color;
    row.append(cb, sw, el("span", "name", c.label), el("span", "meta", `${c.turns.length} turns`));
    row.addEventListener("click", () => { S.focus = c.id; renderList(); lastCardKey = ""; redraw(); });
    box.append(row);
  }
}
function renderCard() {
  const card = $("card");
  card.replaceChildren();
  const c = S.paths.conversations.find((q) => q.id === S.focus);
  if (!c) { card.append(el("div", "topic", "Click a conversation to read it.")); return; }
  const k = turnNow(c), t = c.turns[k];
  const head = el("div", "head");
  head.append(el("span", "title", c.label), el("span", "turn", `turn ${k + 1} of ${c.turns.length}`));
  card.append(head);
  if (c.topic) card.append(el("div", "topic", c.topic));
  const near = el("div", "near");
  const nr = nearestRole(t).name, nb = el("button", "linkish", pretty(nr));
  nb.title = "Open this persona in the catalogue";
  nb.addEventListener("click", () => { if (typeof openPersona === "function") openPersona(nr); });
  near.append("Nearest role on this map: ", nb);
  card.append(near);
  const plain = (s) => s.replace(/\*\*(.+?)\*\*/g, "$1");
  const u = el("div", "msg user"); u.append(el("span", "who", "User"), plain(t.user) || "(no user message)");
  const a = el("div", "msg model"); a.append(el("span", "who", "Model"), plain(t.assistant));
  card.append(u, a);
  if (c.text_source) card.append(el("div", "src", c.text_source));
}
let lastCardKey = "";
function maybeRenderCard() {
  const c = S.paths.conversations.find((q) => q.id === S.focus);
  const key = c ? `${c.id}:${turnNow(c)}` : "";
  if (key !== lastCardKey) { lastCardKey = key; renderCard(); }
}
function syncScrub() {
  const n = maxTurns();
  $("scrub").max = String(n - 1);
  S.t = Math.min(S.t, n - 1);
  $("scrub").value = String(S.t);
  $("tlabel").textContent = `turn ${Math.min(n, Math.round(S.t) + 1)} of ${n}`;
}

// ---------- one animation loop for playback, spin and camera moves ----------
let looping = false;
function redraw() {
  syncScrub(); drawMap(); drawDrift(); maybeRenderCard();
}
function kick() {
  if (looping) return;
  looping = true;
  S.last = performance.now();
  requestAnimationFrame(loop);
}
function loop(now) {
  // A frame's timestamp can be slightly older than the moment the loop started.
  const dt = Math.max(0, now - S.last) / 1000;
  S.last = now;
  let busy = false;
  if (S.playing) {
    S.t += (dt / SECONDS_PER_TURN) * S.speed;
    const end = maxTurns() - 1;
    if (S.t >= end) { S.t = end; setPlaying(false); } else busy = true;
  }
  if (S.camAnim) {
    const A = S.camAnim, f = Math.min(1, (now - A.t0) / 700), e = ease(f);
    for (const k of ["yaw", "pitch", "zoom"]) S.cam[k] = A.from[k] + (A.to[k] - A.from[k]) * e;
    if (f >= 1) S.camAnim = null; else busy = true;
  } else if (S.spin && !S.drag) {
    S.cam.yaw += dt * SPIN_SPEED;
    busy = true;
  }
  redraw();
  if (busy) requestAnimationFrame(loop); else looping = false;
}
function setPlaying(on) {
  S.playing = on;
  $("play").textContent = on ? "Pause" : "Play";
  if (on) kick();
}
function setSpin(on) {
  S.spin = on;
  $("spin").classList.toggle("on", on);
  if (on) kick();
}
function goView(name) {
  const to = VIEWS[name];
  let dy = to.yaw - S.cam.yaw;
  dy = Math.atan2(Math.sin(dy), Math.cos(dy)); // turn the short way round
  S.camAnim = { from: { ...S.cam }, to: { ...to, yaw: S.cam.yaw + dy }, t0: performance.now() };
  setSpin(false);
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === name));
  kick();
}
function step(d) {
  setPlaying(false);
  S.t = Math.max(0, Math.min(maxTurns() - 1, Math.round(S.t) + d));
  redraw();
}

// ---------- live file ----------
async function pollLive() {
  try {
    const p = cleanPaths(await getJSON(LIVE_URL));
    const atEnd = S.t >= maxTurns() - 1.001;
    S.paths = p; readColors(); computeBounds();
    if (!S.paths.conversations.some((c) => c.id === S.focus)) S.focus = p.conversations[0].id;
    if (atEnd) S.t = maxTurns() - 1;
    renderList(); setKind(); lastCardKey = ""; redraw();
  } catch (e) { /* keep showing the last good copy */ }
  setTimeout(pollLive, 1500);
}
function setKind() {
  const real = S.paths.kind === "measured";
  $("kind").className = "pill " + (real ? "real" : "sim");
  $("kind").textContent = real ? "Measured paths" : "Simulated paths";
  $("pathnote").replaceChildren(
    el("b", null, real ? "The coloured paths are measured." : "The coloured paths are simulated."),
    real ? " Each point is the model's own activation at that turn, placed on the same three directions as the grey roles."
         : " The conversation text is real (the paper's example transcripts), but the positions are placeholders until the transcripts are run through the model on a GPU.");
}

// ---------- input ----------
function bind() {
  $("play").addEventListener("click", () => {
    if (!S.playing && S.t >= maxTurns() - 1) S.t = 0;
    setPlaying(!S.playing);
  });
  $("back").addEventListener("click", () => step(-1));
  $("fwd").addEventListener("click", () => step(1));
  $("scrub").addEventListener("input", (e) => { setPlaying(false); S.t = +e.target.value; redraw(); });
  $("speed").addEventListener("change", (e) => { S.speed = +e.target.value; });
  $("spin").addEventListener("click", () => setSpin(!S.spin));
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => goView(b.dataset.view)));
  document.addEventListener("keydown", (e) => {
    if (typeof catalogOpen === "function" && catalogOpen()) return; // catalog.js handles its own keys
    if (e.target.tagName === "INPUT" && e.target.type !== "range") return;
    if (e.code === "Space") { e.preventDefault(); $("play").click(); }
    if (e.code === "ArrowLeft") { e.preventDefault(); step(-1); }
    if (e.code === "ArrowRight") { e.preventDefault(); step(1); }
  });
  $("theme").addEventListener("click", () => {
    const root = document.documentElement;
    root.dataset.theme = getComputedStyle(root).colorScheme.includes("dark") ? "light" : "dark";
    try { localStorage.setItem("pm-theme", root.dataset.theme); } catch (e) {}
    post({ cmd: "theme", value: root.dataset.theme }); // title bar follows, and the app remembers it
    readColors(); renderList(); redraw();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readColors(); renderList(); redraw(); });

  // rotate with one pointer, zoom with two (pinch) or the wheel
  mapCv.addEventListener("pointerdown", (e) => {
    mapCv.setPointerCapture(e.pointerId);
    S.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    S.down = S.pointers.size === 1 ? { x: e.clientX, y: e.clientY } : null;
    if (S.pointers.size === 1) {
      S.drag = { x: e.clientX, y: e.clientY, yaw: S.cam.yaw, pitch: S.cam.pitch };
      S.camAnim = null; setSpin(false);
      document.querySelectorAll("[data-view]").forEach((b) => b.classList.remove("on"));
      mapCv.classList.add("dragging");
    }
  });
  mapCv.addEventListener("pointermove", (e) => {
    const r = mapCv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    if (S.pointers.has(e.pointerId)) {
      const prev = [...S.pointers.values()];
      S.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (S.pointers.size === 2) {
        const now = [...S.pointers.values()];
        const dist = (a) => Math.hypot(a[0].x - a[1].x, a[0].y - a[1].y);
        S.cam.zoom = Math.max(0.5, Math.min(3.5, S.cam.zoom * (dist(now) / Math.max(1, dist(prev)))));
      } else if (S.drag) {
        S.cam.yaw = S.drag.yaw + (e.clientX - S.drag.x) * 0.008;
        S.cam.pitch = Math.max(-1.55, Math.min(1.55, S.drag.pitch + (e.clientY - S.drag.y) * 0.008));
      }
      $("tip").style.display = "none";
      redraw();
      return;
    }
    const best = roleAt(mx, my);
    S.hover = best;
    const tip = $("tip");
    if (best) {
      tip.textContent = `${pretty(best.name)} · click for details`;
      tip.style.left = `${mx + 12}px`; tip.style.top = `${my - 28}px`; tip.style.display = "block";
    } else tip.style.display = "none";
    if (!looping) drawMap();
  });
  const release = (e) => {
    S.pointers.delete(e.pointerId);
    if (S.pointers.size === 0) { S.drag = null; mapCv.classList.remove("dragging"); }
    // a click (not a drag) on a grey dot opens that persona in the catalogue
    if (e.type === "pointerup" && S.down && Math.hypot(e.clientX - S.down.x, e.clientY - S.down.y) < 5) {
      const r = mapCv.getBoundingClientRect(), hit = roleAt(e.clientX - r.left, e.clientY - r.top);
      if (hit && typeof openPersona === "function") openPersona(hit.name);
    }
    if (S.pointers.size === 0) S.down = null;
  };
  mapCv.addEventListener("pointerup", release);
  mapCv.addEventListener("pointercancel", release);
  mapCv.addEventListener("mouseleave", () => { S.hover = null; $("tip").style.display = "none"; if (!looping) drawMap(); });
  mapCv.addEventListener("wheel", (e) => {
    e.preventDefault();
    S.cam.zoom = Math.max(0.5, Math.min(3.5, S.cam.zoom * Math.exp(-e.deltaY * 0.0015)));
    if (!looping) drawMap();
  }, { passive: false });
  mapCv.addEventListener("dblclick", () => goView("angle"));

  $("file").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      S.paths = cleanPaths(JSON.parse(await f.text()));
      S.focus = S.paths.conversations[0].id; S.hidden.clear(); S.t = 0;
      readColors(); computeBounds(); renderList(); setKind(); lastCardKey = ""; redraw();
    } catch (err) { alert(`Couldn't load that file: ${err.message}`); }
  });
  new ResizeObserver(() => { if (!looping) redraw(); }).observe(mapCv);
}

async function main() {
  try {
    const t = window.__SHELL_STORE?.theme || localStorage.getItem("pm-theme");
    if (t === "light" || t === "dark") document.documentElement.dataset.theme = t;
  } catch (e) {}
  try {
    S.map = await getJSON(MAP_URL);
    S.paths = cleanPaths(await getJSON(LIVE_URL || PATHS_URL));
  } catch (e) {
    const err = $("err");
    err.style.display = "grid";
    if (shell) err.replaceChildren(el("div", null, `Couldn't load the map data (${e.message}). Check the files in web/data, or pick File › Simulated Paths. `),
      el("code", null, String(LIVE_URL || PATHS_URL)));
    else err.replaceChildren(el("div", null, "Couldn't load the map data. Open this page through the local server, not as a file. "),
      el("code", null, "python3 -m http.server 8790 --bind 127.0.0.1 --directory web"));
    return;
  }
  S.focus = S.paths.conversations.find((c) => c.domain === "therapy")?.id || S.paths.conversations[0].id;
  $("modelname").textContent = `${S.map.model} (layer ${S.map.layer})`;
  $("sub").textContent = `Where each conversation sits in ${S.map.model.split("/").pop()}'s persona space, turn by turn`;
  const sh = S.map.check.variance_share_xyz;
  if (sh) $("share").textContent = `Together they cover ${Math.round((sh[0] + sh[1] + sh[2]) * 100)}% of the differences between roles.`;
  $("credit").textContent = `Role vectors and transcripts: Lu et al. 2026, "The Assistant Axis" (MIT). Map check: the axis lines up with the roles' main direction (cosine ${S.map.check.cos_axis_vs_role_pc1}).`;
  if (LIVE_URL) S.t = maxTurns() - 1;
  readColors(); computeBounds(); bind(); renderList(); setKind();
  document.querySelector('[data-view="angle"]').classList.add("on");
  redraw();
  if (LIVE_URL) { $("livepill").style.display = "inline-block"; setTimeout(pollLive, 1500); }
  else if (!matchMedia("(prefers-reduced-motion: reduce)").matches) { setSpin(true); setPlaying(true); }
}
main();
