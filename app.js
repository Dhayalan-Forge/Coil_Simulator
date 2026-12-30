{
const $ = id => document.getElementById(id), M = window.RowModel, KEY = "m05.cfg.v1";
const NUM = [...document.querySelectorAll("input[type=number]")].map(e => e.id);
const CHECK = ["bot", "core", "plate", "plate_saturation"];
const WOUND = Object.assign({}, M.DEFAULTS);
const PRESETS = {
  wound: WOUND,
  design: Object.assign({}, WOUND, {flange: 2, turns: 200}),
  neo: Object.assign({}, WOUND, {mag_n: 4, mag_wid: 30, mag_thk: 6, mag_gap: 8, mag_br: 1.3, mag_density: 7500})
};
const POS = "#ff9a3c", NEG = "#4f9dff", GREEN = "#00a862";
let cfg = Object.assign({}, M.DEFAULTS), auto = true;
try { const s = JSON.parse(localStorage.getItem(KEY)); if (s) { cfg = Object.assign(cfg, s.cfg); auto = s.auto !== false; } } catch (e) {}

const fmt = (v, d = 2) => { const t = (+v).toFixed(d); return /^-0\.?0*$/.test(t) ? t.slice(1) : t; };
const signed = v => (v > 0 ? "+" : v < 0 ? "−" : "") + fmt(Math.abs(v), 1);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const MAGMA = [[0,0,4],[40,11,84],[101,21,110],[159,42,99],[212,72,66],[245,125,21],[250,193,39],[252,253,191]];
const DIV = [[5,48,97],[33,102,172],[103,169,207],[209,229,240],[247,247,247],[253,219,199],[239,138,98],[178,24,43],[103,0,31]];
function ramp(stops, t) {
  t = Math.max(0, Math.min(1, t)); const x = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)), f = x - i, a = stops[i], b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
const lut = stops => { const a = new Uint8ClampedArray(3 * 512); for (let i = 0; i < 512; i++) a.set(ramp(stops, i / 511), 3 * i); return a; };
const LUT_M = lut(MAGMA), LUT_D = lut(DIV);
const gradient = stops => "linear-gradient(90deg," + stops.map(c => `rgb(${c.join(",")})`).join(",") + ")";
const card = (title, big, sub, cls) => `<div class="card ${cls || ""}"><div class="sub">${title}</div><div class="big">${big}</div><div class="sub">${sub}</div></div>`;

let P = null, path = null, motion = null, view = null, state = null, anim = null, token = 0, mutKey = "", mut = null;

// ---------- form ----------
function coilInputs() {
  $("coilInputs").innerHTML = Array.from({length: cfg.n_coils}, (_, i) => `<label>Coil ${i + 1} [A]<input type="number" id="cur${i + 1}" step="0.5"></label>`).join("");
}
function toForm() {
  NUM.forEach(k => $(k).value = cfg[k]); CHECK.forEach(k => $(k).checked = !!cfg[k]);
  $("mag_pattern").value = cfg.mag_pattern; $("mag_dirs").value = cfg.mag_dirs.join(", "); $("auto").checked = auto;
  coilInputs(); showCurrents();
}
function clampCfg() {
  const lim = (k, a, b, whole) => { let v = +cfg[k]; if (!isFinite(v)) v = M.DEFAULTS[k]; if (whole) v = Math.round(v); cfg[k] = Math.max(a, Math.min(b, v)); };
  lim("n_coils", 3, 16, true); lim("mag_n", 1, 12, true); lim("path_step", 1, 20); lim("mag_gap", 0.5, 100); lim("core_mu_r", 2, 1e5); lim("plane_gap", 0.5, 60);
  lim("path_from", 1, cfg.n_coils - 1, true); lim("path_to", cfg.path_from + 1, cfg.n_coils, true);
  lim("core_len", 1, 60); lim("pitch", 5, 200); lim("drive_current", 0, 30);
  cfg.currents = Array.from({length: cfg.n_coils}, (_, i) => +(cfg.currents || [])[i] || 0);
}
function fromForm() {
  NUM.forEach(k => { const v = parseFloat($(k).value); if (isFinite(v)) cfg[k] = v; });
  CHECK.forEach(k => cfg[k] = $(k).checked);
  cfg.mag_pattern = $("mag_pattern").value; cfg.mag_dirs = $("mag_dirs").value.split(/[\s,]+/).filter(Boolean); auto = $("auto").checked;
}
function save() {
  try { localStorage.setItem(KEY, JSON.stringify({cfg, auto})); } catch (e) {}
  if (document.activeElement !== $("cfgText")) { const o = {}; Object.keys(M.DEFAULTS).forEach(k => o[k] = cfg[k]); $("cfgText").value = JSON.stringify(o, null, 1); }
}
function showCurrents() {
  const c = state ? state.cur : cfg.currents;
  for (let i = 0; i < cfg.n_coils; i++) { const e = $("cur" + (i + 1)); if (!e) continue; e.disabled = auto; if (document.activeElement !== e) e.value = +(+c[i]).toFixed(2); }
}

// ---------- drawing tables: a frame is table look-ups only ----------
const DX = 1.5e-3, DR = 1e-3;
function buildView() {
  const half = P.xc[P.nc - 1] + Math.max(P.body_w / 2, 0) + 45e-3, zb = P.z_plate - 1e-9, zt = P.z_top + 74e-3, hy = 40e-3;
  const v = view = {half, zb, zt, hy, nx: Math.round(2 * half / DX) + 1, nz: Math.round((zt - zb) / DX) + 1, ny: Math.round(hy / DX) + 1};
  v.dx = 2 * half / (v.nx - 1); v.dz = (zt - zb) / (v.nz - 1); v.dy = hy / (v.ny - 1); v.zp = P.z_top + cfg.plane_gap * 1e-3;
  const rMax = half + P.xc[P.nc - 1] + hy; v.rows = [];
  for (let j = 0; j < v.nz; j++) v.rows.push(P.rowTable(zt - j * v.dz, rMax, DR));
  v.plane = P.rowTable(v.zp, rMax, DR);
  if (P.has_bot) {                                   // magnets on a grid that travels with the bot
    v.rel = 2 * half; v.nr = Math.ceil(2 * v.rel / v.dx) + 2; const acc = [0, 0, 0];
    const fill = (rows, at) => { const a = new Float32Array(3 * v.nr * rows); for (let j = 0; j < rows; j++) for (let i = 0; i < v.nr; i++) { const [y, z] = at(j); acc[0] = acc[1] = acc[2] = 0; P._addMagnets(0, -v.rel + i * v.dx, y, z, acc); a.set(acc, 3 * (j * v.nr + i)); } return a; };
    v.magSide = fill(v.nz, j => [1e-6, zt - j * v.dz]); v.magTop = fill(v.ny, j => [j * v.dy + 1e-6, v.zp]);
  }
}
// adds the bot magnets' field for bot position bx to (a, b, c) along one row
function magRow(tab, j, bx, i) {
  const q = (-view.half + i * view.dx - bx + view.rel) / view.dx, k = Math.max(0, Math.min(view.nr - 2, Math.floor(q))), f = q - k, o = 3 * (j * view.nr + k);
  magRow.x = tab[o] + f * (tab[o + 3] - tab[o]); magRow.y = tab[o + 1] + f * (tab[o + 4] - tab[o + 1]); magRow.z = tab[o + 2] + f * (tab[o + 5] - tab[o + 2]);
}
function sumRow(tab, x, y, out) {
  let bx = 0, by = 0, bz = 0;
  for (let c = 0; c < P.nc; c++) {
    const d = x - P.xc[c], rho = Math.hypot(d, y), q = rho / DR, k = Math.floor(q), f = q - k, a = tab[c];
    const br = a[2 * k] + f * (a[2 * k + 2] - a[2 * k]); bz += a[2 * k + 1] + f * (a[2 * k + 3] - a[2 * k + 1]);
    if (rho > 1e-9) { bx += br * d / rho; by += br * y / rho; }
  }
  out[0] = bx; out[1] = by; out[2] = bz;
}

function sizeCanvas(cv, ratio) {
  const dpr = Math.min(2, window.devicePixelRatio || 1), w = cv.clientWidth, h = w * ratio, W = Math.round(w * dpr), H = Math.round(h * dpr);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; cv.style.height = h + "px"; }
  return [W, H, dpr];
}
function arrow(ctx, x0, y0, x1, y1, hs) {
  const a = Math.atan2(y1 - y0, x1 - x0); ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
  ctx.lineTo(x1 - hs * Math.cos(a - 0.5), y1 - hs * Math.sin(a - 0.5)); ctx.moveTo(x1, y1); ctx.lineTo(x1 - hs * Math.cos(a + 0.5), y1 - hs * Math.sin(a + 0.5)); ctx.stroke();
}
const off = document.createElement("canvas");
function paint(ctx, img, x, y, w, h) { off.width = img.width; off.height = img.height; off.getContext("2d").putImageData(img, 0, 0); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, x, y, w, h); }
const colour = I => I > 0 ? POS : NEG;

function drawSide() {
  const v = view, below = 17e-3, cv = $("side"), span = v.zt - v.zb + below, [W, H, dpr] = sizeCanvas(cv, span / (2 * v.half)), ctx = cv.getContext("2d");
  const sc = W / (2 * v.half), sx = x => (x + v.half) * sc, sz = z => (v.zt - z) * sc, o = [0, 0, 0], bot = P.has_bot, bx = state.x;
  ctx.fillStyle = "#0b0716"; ctx.fillRect(0, 0, W, H);
  const img = new ImageData(v.nx, v.nz), arrows = [], hi = 0.3, lo = 1e-4;          // fixed scale 0.1 mT to 0.3 T, so frames compare
  for (let j = 0; j < v.nz; j++) {
    const tab = P.combine(v.rows[j], state.cur, state.mc);
    for (let i = 0; i < v.nx; i++) {
      sumRow(tab, -v.half + i * v.dx, 0, o);
      if (bot) { magRow(v.magSide, j, bx, i); o[0] += magRow.x; o[2] += magRow.z; }
      const m = Math.hypot(o[0], o[2]), q = Math.max(0, Math.min(511, Math.round(511 * Math.log(m / lo) / Math.log(hi / lo) * 0.86))) || 0;
      img.data.set([LUT_M[3 * q], LUT_M[3 * q + 1], LUT_M[3 * q + 2], 255], 4 * (j * v.nx + i));
      if (j % 6 === 3 && i % 6 === 3 && m > 2e-4) arrows.push([i, j, o[0] / m, o[2] / m]);
    }
  }
  paint(ctx, img, 0, 0, W, sz(v.zb));
  ctx.strokeStyle = "rgba(255,255,255,.5)"; ctx.lineWidth = dpr;
  for (const [i, j, ux, uz] of arrows) { const cx = i * v.dx * sc, cy = j * v.dz * sc, L = 2.6 * v.dx * sc; arrow(ctx, cx - ux * L, cy + uz * L, cx + ux * L, cy - uz * L, 3 * dpr); }
  // coils
  const small = P.pitch * sc / dpr < 60, font = (px, w) => { ctx.font = `${w || 600} ${px * dpr}px Inter, sans-serif`; };
  ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  P.xc.forEach((x, k) => {
    const I = state.cur[k], b = P.body_w / 2, zt = P.z_top, h = P.body_h;
    ctx.fillStyle = "#2b2f36"; ctx.fillRect(sx(x - b), sz(zt), 2 * b * sc, h * sc);
    ctx.fillStyle = I ? colour(I) : "#80563a";
    for (const s of [-1, 1]) ctx.fillRect(sx(s > 0 ? x + P.r_in : x - P.r_out), sz(P.win_h / 2), (P.r_out - P.r_in) * sc, P.win_h * sc);
    if (P.has_core) { const L = P.nd * P.dz_core; ctx.fillStyle = "#b4bac2"; ctx.fillRect(sx(x - P.core_r), sz(zt), 2 * P.core_r * sc, L * sc); }
    if (I) { ctx.strokeStyle = "#0b0b10"; ctx.lineWidth = 2 * dpr; const L = 6e-3 * Math.sign(I); arrow(ctx, sx(x), sz(-L), sx(x), sz(L), 6 * dpr); }
    ctx.strokeStyle = "rgba(255,255,255,.45)"; ctx.lineWidth = dpr; ctx.strokeRect(sx(x - b), sz(zt), 2 * b * sc, h * sc);
    ctx.fillStyle = I ? colour(I) : "#aab2bb"; font(small ? 11 : 13); ctx.fillText(small ? signed(I) || "0" : `${k + 1}: ${signed(I)} A`, sx(x), sz(v.zb - below) - 5 * dpr);
  });
  if (P.has_plate) { ctx.fillStyle = "#c3cad1"; ctx.fillRect(0, sz(P.z_plate), W, Math.max(2 * dpr, cfg.plate_t * 1e-3 * sc)); }
  const surf = P.z_top + Math.min(2e-3, cfg.mag_gap * 0.4e-3);
  ctx.fillStyle = "rgba(255,255,255,.55)"; ctx.fillRect(0, sz(surf), W, 1.5 * dpr);
  if (!bot) return;
  // bot: frame, casters and payload are illustrative; magnets are to scale
  const hw = P.row_len / 2, mt = P.mag_off[0][2] + P.mag_half[2], end = hw + 13e-3, th = 4e-3;
  ctx.fillStyle = "#dfe6ea"; ctx.fillRect(sx(bx - end - 4e-3), sz(mt + th), 2 * (end + 4e-3) * sc, th * sc);
  for (const s of [-1, 1]) {
    const cx = bx + s * end * 0.985, r = 5e-3, z0 = surf + r;
    ctx.fillStyle = "#9aa5ad"; ctx.fillRect(sx(cx - 3e-3), sz(mt), 6e-3 * sc, Math.max(0, (mt - z0) * sc));
    ctx.fillStyle = "#f4f7f8"; ctx.beginPath(); ctx.arc(sx(cx), sz(z0), r * sc, 0, 7); ctx.fill();
  }
  if (cfg.payload > 0) {
    const pw = 38e-3, ph = 19e-3; ctx.fillStyle = "#cfe9dc"; ctx.fillRect(sx(bx - pw), sz(mt + th + ph), 2 * pw * sc, ph * sc);
    ctx.fillStyle = "#04130b"; font(small ? 11 : 14); ctx.textBaseline = "middle"; ctx.fillText(`${+cfg.payload} kg payload`, sx(bx), sz(mt + th + ph / 2));
  }
  P.mag_off.forEach((m, k) => {
    const x = bx + m[0], h = P.mag_half, j = P.mag_j[k];
    ctx.fillStyle = "#4b5661"; ctx.strokeStyle = "#fff"; ctx.lineWidth = dpr;
    ctx.fillRect(sx(x - h[0]), sz(m[2] + h[2]), 2 * h[0] * sc, 2 * h[2] * sc); ctx.strokeRect(sx(x - h[0]), sz(m[2] + h[2]), 2 * h[0] * sc, 2 * h[2] * sc);
    const L = Math.min(h[0], h[2]) * 0.62 * sc, ux = Math.sign(j[0]), uz = Math.sign(j[2]); ctx.lineWidth = 2.5 * dpr;
    arrow(ctx, sx(x) - ux * L, sz(m[2]) + uz * L, sx(x) + ux * L, sz(m[2]) - uz * L, 7 * dpr);
  });
  ctx.textBaseline = "alphabetic";
  if (state.v > 0.005) { const y = sz(mt + 14e-3), x = sx(bx + end + 7e-3), L = (6 + 22 * Math.min(1, state.v / 0.6)) * 1e-3 * sc; ctx.strokeStyle = "#fff"; ctx.lineWidth = 3 * dpr; arrow(ctx, x, y, x + L, y, 9 * dpr); }
}

function drawTop() {
  const v = view, cv = $("map"), [W, H, dpr] = sizeCanvas(cv, v.hy / v.half), ctx = cv.getContext("2d"), sc = W / (2 * v.half);
  const sx = x => (x + v.half) * sc, sy = y => (v.hy - y) * sc, qty = $("qty").value, o = [0, 0, 0], tab = P.combine(v.plane, state.cur, state.mc);
  const hi = qty === "bz" ? 0.2 : 0.3, lin = 1e-3, lo = 1e-4, logD = Math.log10(1 + hi / lin), H2 = 2 * v.ny - 1, img = new ImageData(v.nx, H2), arrows = [];
  for (let j = 0; j < v.ny; j++) for (let i = 0; i < v.nx; i++) {
    sumRow(tab, -v.half + i * v.dx, j * v.dy, o);
    if (P.has_bot) { magRow(v.magTop, j, state.x, i); o[0] += magRow.x; o[1] += magRow.y; o[2] += magRow.z; }
    let q, L = LUT_M; const pl = Math.hypot(o[0], o[1]);
    if (qty === "bz") { q = 0.5 + 0.5 * Math.sign(o[2]) * Math.log10(1 + Math.abs(o[2]) / lin) / logD; L = LUT_D; } else q = Math.log(Math.max(lo, qty === "bmag" ? Math.hypot(pl, o[2]) : pl) / lo) / Math.log(hi / lo);
    q = 3 * Math.max(0, Math.min(511, Math.round(511 * q)));
    for (const r of [v.ny - 1 - j, v.ny - 1 + j]) img.data.set([L[q], L[q + 1], L[q + 2], 255], 4 * (r * v.nx + i));
    if (qty !== "bz" && j % 7 === 3 && i % 7 === 3 && pl > 1e-4) for (const s of [1, -1]) arrows.push([i * v.dx * sc, sy(s * j * v.dy), o[0] / pl, s * o[1] / pl]);
  }
  paint(ctx, img, 0, 0, W, H);
  ctx.strokeStyle = "rgba(255,255,255,.7)"; ctx.lineWidth = dpr; const L = 3 * v.dx * sc;
  for (const [x, y, ux, uy] of arrows) arrow(ctx, x - ux * L, y + uy * L, x + ux * L, y - uy * L, 3 * dpr);
  P.xc.forEach((x, k) => {
    const I = state.cur[k], b = P.body_w * sc;
    ctx.strokeStyle = "rgba(0,0,0,.7)"; ctx.lineWidth = 1.2 * dpr; ctx.strokeRect(sx(x) - b / 2, sy(0) - b / 2, b, b);
    ctx.strokeStyle = I ? colour(I) : "#80563a"; ctx.lineWidth = (I ? 4 : 1.5) * dpr; ctx.beginPath(); ctx.arc(sx(x), sy(0), P.r_out * sc - ctx.lineWidth / 2, 0, 7); ctx.stroke();
  });
  if (P.has_bot) {
    ctx.strokeStyle = GREEN; ctx.lineWidth = 2.5 * dpr;
    P.mag_off.forEach(m => ctx.strokeRect(sx(state.x + m[0] - P.mag_half[0]), sy(P.mag_half[1]), 2 * P.mag_half[0] * sc, 2 * P.mag_half[1] * sc));
  }
  if (drawTop.last !== qty) {
    drawTop.last = qty; $("bar").style.background = gradient(qty === "bz" ? DIV : MAGMA);
    const inv = f => (Math.pow(10, f * logD) - 1) * lin * 1e3;
    $("ticks").innerHTML = (qty === "bz" ? [-inv(1), -inv(.5), 0, inv(.5), inv(1)] : [0, .25, .5, .75, 1].map(f => lo * (hi / lo) ** f * 1e3)).map((t, i) => `<span>${fmt(t, Math.abs(t) < 10 ? 1 : 0)}${i === 4 ? " mT" : ""}</span>`).join("");
  }
}

// ---------- state of the row for a bot position ----------
function pathPos() { return P.pathSetup().x0; }
function setState(x, opt) {
  opt = opt || {}; const s = {x, v: opt.v || 0, t: opt.t, cur: P.currents, mc: P.m_core, fwd: 0, down: 0, need: 0};
  if (opt.idx !== undefined) { const i = opt.idx; Object.assign(s, {cur: path.coils[i], mc: path.mc[i], fwd: path.f_fwd[i], down: path.f_down[i], need: path.need[i]}); }
  else if (P.has_bot && auto) { const r = P.pathPoint(x, cfg.drive_current); Object.assign(s, {cur: r.coils, mc: r.mc, fwd: r.f_fwd, down: r.f_down, need: r.need}); }
  else {
    s.cur = auto ? new Array(P.nc).fill(0) : cfg.currents;
    if (P.has_bot) { const r = P.botForce(x, s.cur); Object.assign(s, {mc: r.mc, fwd: r.fwd, down: r.down, need: P.need(r.down)}); } else s.mc = P.solveCores(s.cur, null);
  }
  state = s; if (!opt.idx && opt.idx !== 0) { cfg.bot_x = Math.round(x * 1e4) / 10; cfg.currents = Array.from(s.cur); }
  drawSide(); drawTop(); drawLive();
  if (path) drawCharts();
  if (opt.idx === undefined) { drawCoilTable(); showCurrents(); save(); }
}
function drawLive() {
  const s = state, d = (s.x - pathPos()) * 1e3, on = s.cur.filter(Boolean).length;
  $("pos").value = d; $("posLabel").textContent = `Bot position: ${fmt(d, 0)} mm from coil ${cfg.path_from}`;
  const items = P.has_bot ? [["Push forward", `${fmt(s.fwd)} N`], ["Needed to move", `${fmt(s.need)} N`], ["Pull down", `${fmt(s.down, 1)} N`]] : [];
  if (s.t !== undefined) items.unshift(["Time", `${fmt(s.t, 2)} s`], ["Speed", `${fmt(s.v)} m/s`]);
  items.push(["Coils on", `${on} of ${P.nc}`], ["Coil heat", `${fmt(s.cur.reduce((a, c) => a + c * c, 0) * P.r20, 1)} W`]);
  $("live").innerHTML = items.map(([a, b]) => `<div>${a}<b>${b}</b></div>`).join("");
}
function drawCoilTable() {
  $("atcoils").innerHTML = `<thead><tr><th>Coil</th><th>Current [A]</th><th>Heat [W]</th><th>Bz above coil [mT]</th>${P.has_core ? "<th>Peak core field [T]</th>" : ""}</tr></thead><tbody>` + P.xc.map((x, k) => {
    const zp = view.zp, inside = P.has_bot && P.insideMagnet([state.x, 0], x, 0, zp), b = inside ? 0 : P.field(x, 0, zp, state.cur, state.mc, P.has_bot ? [state.x, 0] : null)[2];
    const core = P.has_core ? Math.max(...state.mc[k].map(Math.abs)) * M.MU0 : 0;
    return `<tr><td>${k + 1}</td><td>${signed(state.cur[k])}</td><td>${fmt(state.cur[k] ** 2 * P.r20, 1)}</td><td>${inside ? "inside magnet" : fmt(b * 1e3, 1)}</td>${P.has_core ? `<td>${fmt(core, 2)}${core > 1.3 ? " (near saturation)" : ""}</td>` : ""}</tr>`;
  }).join("") + "</tbody>";
}

// ---------- charts ----------
function niceStep(raw) { const p = 10 ** Math.floor(Math.log10(raw)), f = raw / p; return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; }
function lineChart(cv, series, opts) {
  const [W, H, dpr] = sizeCanvas(cv, Math.max(opts.ratio, opts.minH / Math.max(1, cv.clientWidth))), ctx = cv.getContext("2d");
  const ink = getComputedStyle(document.body).color, mute = getComputedStyle($("status")).color, xMax = opts.xMax;
  ctx.clearRect(0, 0, W, H);
  const pL = 44 * dpr, pR = 12 * dpr, pT = 30 * dpr, pB = 28 * dpr, all = series.flatMap(s => s.y);
  let y0 = Math.min(0, ...all), y1 = Math.max(0.1, ...all); const pad = (y1 - y0) * 0.1; y0 -= y0 < 0 ? pad : 0; y1 += pad;
  const X = x => pL + (W - pL - pR) * x / xMax, Y = y => pT + (H - pT - pB) * (y1 - y) / (y1 - y0), st = niceStep((y1 - y0) / 5);
  ctx.font = `${12 * dpr}px Inter, sans-serif`; ctx.lineWidth = dpr; ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillStyle = mute; ctx.strokeStyle = "rgba(128,128,128,.25)";
  for (let v = Math.ceil(y0 / st) * st; v <= y1; v += st) { ctx.beginPath(); ctx.moveTo(pL, Y(v)); ctx.lineTo(W - pR, Y(v)); ctx.stroke(); ctx.fillText(fmt(v, st < 1 ? 1 : 0), pL - 6 * dpr, Y(v)); }
  ctx.textBaseline = "top";
  opts.marks.forEach((m, i) => { ctx.beginPath(); ctx.moveTo(X(m.x), pT); ctx.lineTo(X(m.x), H - pB); ctx.stroke(); ctx.textAlign = i === opts.marks.length - 1 ? "right" : i ? "center" : "left"; ctx.fillText(W / dpr < 520 ? m.label.replace("coil ", "") : m.label, X(m.x), H - pB + 6 * dpr); });
  ctx.strokeStyle = ink; ctx.beginPath(); ctx.moveTo(pL, Y(0)); ctx.lineTo(W - pR, Y(0)); ctx.stroke();
  let lx = pL; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.font = `600 ${12 * dpr}px Inter, sans-serif`;
  series.forEach(s => {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.w * dpr; ctx.setLineDash((s.dash || []).map(v => v * dpr));
    ctx.beginPath(); s.y.forEach((y, i) => i ? ctx.lineTo(X(opts.x[i]), Y(y)) : ctx.moveTo(X(opts.x[i]), Y(y))); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(lx, 14 * dpr); ctx.lineTo(lx + 18 * dpr, 14 * dpr); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = ink; ctx.fillText(s.label, lx + 23 * dpr, 14 * dpr); lx += ctx.measureText(s.label).width + 38 * dpr;
  });
  if (opts.cursor >= 0 && opts.cursor <= xMax) { ctx.strokeStyle = GREEN; ctx.lineWidth = 2 * dpr; ctx.beginPath(); ctx.moveTo(X(opts.cursor), pT); ctx.lineTo(X(opts.cursor), H - pB); ctx.stroke(); }
  cv._toX = px => (px * dpr - pL) / (W - pL - pR) * xMax;
}
function drawCharts() {
  if (!path || path.s.length < 2) return;
  const x = path.s.map(v => v * 1e3), xMax = P.pathSetup().len * 1e3, cursor = (state.x - pathPos()) * 1e3;
  const marks = []; for (let k = cfg.path_from; k <= cfg.path_to; k++) marks.push({x: (k - cfg.path_from) * cfg.pitch, label: `coil ${k}`});
  const warn = getComputedStyle(document.documentElement).colorScheme.includes("dark") && matchMedia("(prefers-color-scheme:dark)").matches || document.documentElement.dataset.theme === "dark" ? "#ff8a80" : "#b42318";
  lineChart($("pathChart"), [
    {y: path.cog_fwd, color: "#8a8f96", w: 1.5, dash: [2, 3], label: "Coils off [N]"}, {y: path.need, color: warn, w: 2, dash: [6, 4], label: "Needed [N]"}, {y: path.f_fwd, color: GREEN, w: 3, label: "Push [N]"}
  ], {x, xMax, marks, cursor, ratio: 0.3, minH: 230});
  lineChart($("downChart"), [{y: path.cog_down, color: "#8a8f96", w: 1.5, dash: [2, 3], label: "Pull down, coils off [N]"}, {y: path.f_down, color: "#4f81bd", w: 2.5, label: "Driven [N]"}], {x, xMax, marks, cursor, ratio: 0.18, minH: 180});
}
function drawPathCards() {
  const f = path.f_fwd, mn = Math.min(...f), at = path.s[f.indexOf(mn)] * 1e3; let mg = Infinity; f.forEach((v, i) => mg = Math.min(mg, v / path.need[i]));
  $("pathCards").innerHTML = [
    motion.reached ? card(`Coil ${cfg.path_from} to coil ${cfg.path_to}`, `${fmt(motion.t[motion.t.length - 1])} s`, `released from rest, top speed ${fmt(Math.max(...motion.v))} m/s`, "good")
      : card("Motion", motion.t.length > 1 ? `Stalls at ${fmt(motion.s[motion.s.length - 1] * 1e3, 0)} mm` : "Does not start", "the push there is below rolling friction", "bad"),
    card("Weakest push", `${fmt(mn)} N`, `${fmt(at, 0)} mm from coil ${cfg.path_from}`, mg >= 1 ? "good" : "bad"),
    card("Smallest margin", `${fmt(mg, 1)}x`, "push divided by the push needed there", mg >= 1 ? "good" : "bad"),
    card("Moved mass", `${fmt(P.moved_mass)} kg`, `bot ${+cfg.bot_mass} kg, payload ${+cfg.payload} kg, magnets ${fmt(P.bot_mass_kg * 1e3, 0)} g`),
    card("Peak coil heat", `${fmt(Math.max(...path.power), 0)} W`, `all coils that are on, at ${+cfg.drive_current} A`)
  ].join("");
}
function drawDerived() {
  const rows = [["Winding outer diameter", `${fmt(2e3 * P.r_out, 1)} mm`], ["Wire length", `${fmt(P.wire_len, 1)} m`], ["Resistance at 20 °C", `${fmt(P.r20, 3)} Ω`],
    ["Inductance (no iron)", `${fmt(P.l_wheeler * 1e3, 3)} mH`], ["Voltage at drive current", `${fmt(P.r20 * cfg.drive_current)} V`]];
  const w = [];
  if (!P.fits) w.push(`These turns need a ${fmt(2e3 * P.r_out, 1)} mm winding, wider than the ${+cfg.body_w} mm body.`);
  if (cfg.pitch < cfg.body_w) w.push("The pitch is smaller than the coil body: the coils overlap.");
  if (P.has_core && cfg.core_d > cfg.bore_d) w.push("The core is wider than the bore.");
  if (P.has_core && cfg.core_len > cfg.body_h) w.push("Core length is capped at the body height.");
  $("derived").innerHTML = rows.map(r => `<div><span>${r[0]}</span><b>${r[1]}</b></div>`).join("") + w.map(t => `<p class="warn" style="margin:8px 0 0">${t}</p>`).join("");
  $("plateNote").textContent = !P.has_plate ? "No plate: open air below the coils." : P.plate_sat_note ? P.plate_sat_note[0].toUpperCase() + P.plate_sat_note.slice(1) + "." : "The plate is not saturated by one coil at the drive current.";
}
function drawMutual() {
  const key = P.unitKey + cfg.pitch + cfg.turns; if (key !== mutKey) { mut = [P.mutual(1), P.mutual(2)]; mutKey = key; }
  $("cards").innerHTML = card("Coupling to the next coil", `${fmt(mut[0] * 1e6, 1)} µH`, `mutual inductance, ${+cfg.pitch} mm apart, cores and plate included`) +
    card("Coupling two coils away", `${fmt(mut[1] * 1e6, 1)} µH`, `mutual inductance, ${2 * cfg.pitch} mm apart`) +
    card("Voltage induced next door", `${fmt(Math.abs(mut[0]) * 1e6, 1)} mV`, "when one coil changes by 1 A in 1 ms");
}

// ---------- run: model, path study, then motion ----------
const later = () => new Promise(r => setTimeout(r, 0));
async function run(play) {
  const me = ++token; stop(); fromForm(); clampCfg();
  if (document.querySelectorAll("#coilInputs input").length !== cfg.n_coils) coilInputs();
  $("status").classList.remove("warn"); $("status").textContent = "Computing the field and the push along the row…"; $("prog").style.width = "4%"; $("progBox").style.visibility = "visible"; $("play").disabled = true; await later();
  try {
    P = new M.Platform(cfg); path = motion = null; drawTop.last = null; await later(); if (me !== token) return;
    buildView(); await later(); if (me !== token) return;
    const g = P.pathSetup(); $("pos").max = g.len * 1e3;
    let x = cfg.bot_x * 1e-3; if (play || !(Math.abs(x) <= view.half)) x = g.x0;
    setState(x); drawDerived(); drawMutual();
    if (!P.has_bot) { $("pathCards").innerHTML = ""; for (const id of ["pathChart", "downChart"]) { const c = $(id); c.getContext("2d").clearRect(0, 0, c.width, c.height); } $("progBox").style.visibility = "hidden"; $("status").textContent = "The bot is off the row. The views show the coils alone."; return; }
    const res = {s: []};
    for (let k = 0, t0 = performance.now(); k < g.s.length; k++) {
      const r = P.pathPoint(g.x0 + g.s[k], cfg.drive_current); res.s.push(g.s[k]); for (const n in r) (res[n] = res[n] || []).push(r[n]);
      if (performance.now() - t0 > 40) { $("prog").style.width = 100 * k / g.s.length + "%"; await later(); if (me !== token) return; t0 = performance.now(); }
    }
    if (res.s.length < 2) throw new Error("The step is longer than the travel.");
    path = res; motion = P.motion(path); $("progBox").style.visibility = "hidden"; $("play").disabled = false; drawPathCards(); drawCharts(); idle();
    if (play && !matchMedia("(prefers-reduced-motion: reduce)").matches) start();
  } catch (e) { if (me === token) { $("status").classList.add("warn"); $("status").textContent = "Could not compute: " + e.message; } }
}
function idle() { $("status").textContent = "Orange coils push with positive current, blue with negative. Arrows show the field direction, and the arrow on each magnet points to its N face."; }
function start() {
  if (!motion) return;
  if (motion.t.length < 2) { $("status").textContent = `The bot cannot start: the push over coil ${cfg.path_from} is ${fmt(path.f_fwd[0])} N and it needs ${fmt(path.need[0])} N.`; return; }
  const speed = +$("speed").value, tEnd = motion.t[motion.t.length - 1], t0 = performance.now(), me = anim = {}, x0 = pathPos(), h = path.s[1];
  $("auto").checked = auto = true; $("play").textContent = "Stop"; idle();
  const frame = () => {
    if (anim !== me) return;
    const t = Math.min(tEnd, (performance.now() - t0) / 1000 * speed), k = Math.min(motion.t.length - 1, Math.round(t / 1e-3)), s = motion.s[k];
    setState(x0 + s, {idx: Math.min(path.s.length - 1, Math.round(s / h)), t, v: motion.v[k]}); follow();
    if (t < tEnd) { requestAnimationFrame(frame); return; }
    if ($("loop").checked) { setTimeout(() => { if (anim === me) start(); }, 900); return; }
    stop(); $("status").textContent = motion.reached ? `Reached coil ${cfg.path_to} in ${fmt(tEnd)} s of real time.` : `Stalled ${fmt(s * 1e3, 0)} mm from coil ${cfg.path_from}: the push there is below rolling friction.`;
  };
  requestAnimationFrame(frame);
}
function stop() {
  if (!anim) return; anim = null; $("play").textContent = "Play motion";
  const s = state; cfg.bot_x = Math.round(s.x * 1e4) / 10; cfg.currents = Array.from(s.cur); drawCoilTable(); showCurrents(); save();
}
function follow() { const e = $("stage"); if (e.scrollWidth > e.clientWidth + 2) e.scrollLeft = (state.x + view.half) / (2 * view.half) * e.scrollWidth - e.clientWidth / 2; }
function moveTo(x) { if (!P || !view) return; stop(); setState(Math.max(-view.half, Math.min(view.half, Math.round(x * 1e3) / 1e3))); }

// ---------- events ----------
let timer = null; const schedule = () => { clearTimeout(timer); timer = setTimeout(() => run(true), 500); };
document.querySelectorAll(".inputs input, .inputs select, #plane_gap").forEach(e => e.addEventListener("input", schedule));
document.querySelectorAll("[data-preset]").forEach(b => b.addEventListener("click", () => { cfg = Object.assign({}, PRESETS[b.dataset.preset]); auto = true; state = null; toForm(); run(true); $("stage").scrollIntoView({block: "center"}); }));
$("play").addEventListener("click", () => { if (anim) stop(); else start(); });
$("speed").addEventListener("change", () => { if (anim) start(); });
$("pos").addEventListener("input", () => { if (P && view) { moveTo(pathPos() + $("pos").value * 1e-3); follow(); } });
$("qty").addEventListener("change", () => { if (state) drawTop(); });
$("auto").addEventListener("change", () => { auto = $("auto").checked; if (P && view) moveTo(state.x); });
$("coilInputs").addEventListener("input", () => { if (auto || !state) return; cfg.currents = cfg.currents.map((c, i) => { const v = parseFloat($("cur" + (i + 1)).value); return isFinite(v) ? v : 0; }); moveTo(state.x); });
for (const id of ["side", "map"]) {
  const at = ev => { const r = $(id).getBoundingClientRect(), k = 2 * view.half / r.width; return [-view.half + (ev.clientX - r.left) * k, (ev.clientY - r.top) * k]; };
  $(id).addEventListener("pointermove", ev => {
    if (!state || !view || anim) return;
    const [x, d] = at(ev), y = id === "map" ? view.hy - d : 0, z = id === "map" ? view.zp : view.zt - d, where = `${fmt(x * 1e3, 0)} mm along, ${id === "map" ? fmt(y * 1e3, 0) + " mm across" : fmt((z - P.z_top) * 1e3, 0) + " mm above the coils"}`;
    if (z < P.z_plate) return;
    if (P.insideMagnet([state.x, 0], x, y, z)) { $("readout").textContent = `${where}: inside a magnet.`; return; }
    const inCoil = z < P.z_top && P.xc.some(c => Math.hypot(x - c, y) < P.r_out); if (inCoil) { $("readout").textContent = `${where}: inside a coil.`; return; }
    const b = P.field(x, y, z, state.cur, state.mc, P.has_bot ? [state.x, 0] : null).map(q => q * 1e3);
    $("readout").textContent = `${where}: ${fmt(Math.hypot(...b), 1)} mT in total, ${fmt(b[2], 1)} mT vertical, ${fmt(b[0], 1)} mT along the row.`;
  });
  $(id).addEventListener("click", ev => { if (view && P.has_bot) moveTo(at(ev)[0]); });
}
$("pathChart").addEventListener("pointermove", ev => {
  if (!path || !$("pathChart")._toX) return;
  const x = $("pathChart")._toX(ev.clientX - $("pathChart").getBoundingClientRect().left) * 1e-3, i = Math.max(0, Math.min(path.s.length - 1, Math.round(x / path.s[1])));
  $("pathReadout").textContent = `${fmt(path.s[i] * 1e3, 0)} mm: push ${fmt(path.f_fwd[i])} N, needed ${fmt(path.need[i])} N, pull down ${fmt(path.f_down[i], 1)} N. Coils on: ` + (path.coils[i].map((c, j) => c ? `${j + 1} (${signed(c)} A)` : "").filter(Boolean).join(", ") || "none") + ".";
});
$("pathChart").addEventListener("click", ev => { if (path) { const g = P.pathSetup(); moveTo(g.x0 + Math.max(0, Math.min(g.len, $("pathChart")._toX(ev.clientX - $("pathChart").getBoundingClientRect().left) * 1e-3))); } });
$("loadCfg").addEventListener("click", () => {
  try {
    const c = JSON.parse($("cfgText").value); if (!c || typeof c !== "object" || Array.isArray(c)) throw new Error("this is not a JSON object");
    if (c.mag_dirs && !Array.isArray(c.mag_dirs)) throw new Error("mag_dirs must be a list");
    const keep = {}; Object.keys(M.DEFAULTS).forEach(k => { if (k in c) keep[k] = c[k]; });
    if (keep.mag_pattern && keep.mag_pattern !== "custom" && !M.PATTERNS[keep.mag_pattern]) throw new Error("unknown mag_pattern");
    cfg = Object.assign({}, M.DEFAULTS, keep); clampCfg(); state = null; toForm(); run(true); $("cfgMsg").textContent = "Loaded.";
  } catch (e) { $("cfgMsg").textContent = "Not loaded: " + e.message; }
});
async function copy(text, msg) { try { await navigator.clipboard.writeText(text); $(msg).textContent = "Copied."; } catch (e) { $(msg).textContent = "Copy was blocked. Select the text and copy it by hand."; } }
$("copyCfg").addEventListener("click", () => copy($("cfgText").value, "cfgMsg"));
$("copyPy").addEventListener("click", () => copy($("pyCode").textContent, "pyMsg"));
fetch("line_field.py.txt").then(r => r.ok ? r.text() : Promise.reject(r.status)).then(t => $("pyCode").textContent = t).catch(() => $("pyCode").textContent = "The script could not be loaded here. It is line_field.py.txt in the same folder.");
let rt = null; const ro = new ResizeObserver(() => { clearTimeout(rt); rt = setTimeout(() => { if (state && view && !anim) { drawSide(); drawTop(); drawCharts(); } }, 120); }); ro.observe($("stage"));
clampCfg(); toForm(); run(true);
}
