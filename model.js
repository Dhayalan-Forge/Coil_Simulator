/* Milestone 0.5 model: a straight row of coils (default 10) and a bot carrying a row of block magnets along it.
   Same physics and config keys as line_field.py. Lengths in the config are mm, currents A, Br T; everything inside is SI.
   Coils sit at x = (k - (n-1)/2) * pitch, y = 0. The bot travels along +x on the centre line. */
(function (root) {
  const MU0 = 4e-7 * Math.PI, RHO_CU = 1.72e-8, MS = 1.5 / MU0;
  const DEFAULTS = {
    n_coils: 10, body_w: 30, body_h: 20, flange: 3, bore_d: 10, wire_d: 0.8, enamel: 0.05, turns: 165, pitch: 32,
    currents: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0], core: true, core_d: 10, core_len: 20, core_mu_r: 1000,
    n_r: 6, n_z: 6,
    bot: true, bot_axis: "x", bot_x: -80, bot_y: 0, mag_gap: 5, mag_n: 5, mag_len: 30, mag_wid: 20, mag_thk: 30,
    mag_space: 0, mag_br: 0.39, mag_density: 4900, mag_pattern: "halbach_down", mag_dirs: ["down", "back", "up", "fwd", "down"],
    mag_cells: [4, 4, 2], drive_current: 3, path_step: 2, path_from: 3, path_to: 8,
    plate: true, plate_t: 0.5, plate_mu_r: 500, plate_gap: 0, plate_saturation: true, plate_bsat: 1.5,
    bot_mass: 1, payload: 2, mu_roll: 0.05, plane_gap: 2.5
  };
  const PATTERNS = {
    halbach_down: ["down", "back", "up", "fwd"],
    halbach_up: ["down", "fwd", "up", "back"],
    alternating: ["down", "up", "down", "up"],
    all_down: ["down", "down", "down", "down"]
  };

  function ellKE(m) {
    let a = 1, b = Math.sqrt(1 - m), c = Math.sqrt(m), sum = 0.5 * m, p = 0.5;
    for (let n = 0; n < 30 && Math.abs(c) > 1e-16; n++) {
      const an = 0.5 * (a + b); c = 0.5 * (a - b); b = Math.sqrt(a * b); a = an;
      p *= 2; sum += p * c * c;
    }
    const K = Math.PI / (2 * a);
    return [K, K * (1 - sum)];
  }

  function loopB(rho, z, a, I, out) {
    rho = Math.abs(rho);
    if (rho < 1e-7) {
      const den = a * a + z * z;
      out[0] = 0; out[1] = MU0 * I * a * a / (2 * den * Math.sqrt(den)); return out;
    }
    const al = rho / a, be = z / a, q = (1 + al) * (1 + al) + be * be;
    let k2 = 4 * al / q; if (k2 > 1 - 1e-15) k2 = 1 - 1e-15;
    const [K, E] = ellKE(k2);
    const d2 = Math.max(q - 4 * al, 1e-24);
    const pref = MU0 * I / (2 * Math.PI * a * Math.sqrt(q));
    out[1] = pref * (K + (1 - al * al - be * be) / d2 * E);
    out[0] = pref * (z / rho) * (-K + (1 + al * al + be * be) / d2 * E);
    return out;
  }

  // block magnetised along +z (half sizes a,b,c), polarisation j [T]; adds B into acc at index order (ix,iy,iz)
  function cuboidZ(x, y, z, a, b, c, j, acc, ix, iy, iz) {
    let bx = 0, by = 0, bz = 0;
    for (let n = 0; n < 2; n++) for (let m = 0; m < 2; m++) for (let k = 0; k < 2; k++) {
      const s = ((n + m + k) & 1) ? -1 : 1;
      const X = x - (n ? a : -a), Y = y - (m ? b : -b), Z = z - (k ? c : -c);
      const R = Math.sqrt(X * X + Y * Y + Z * Z);
      bz -= s * Math.atan2(X * Y, Z * R);
      bx += s * Math.log(Math.max(Y + R, 1e-300));
      by += s * Math.log(Math.max(X + R, 1e-300));
    }
    const f = j / (4 * Math.PI);
    acc[ix] += f * bx; acc[iy] += f * by; acc[iz] += f * bz;
  }
  function cuboidB(x, y, z, cx, cy, cz, h, jv, acc) {
    const X = x - cx, Y = y - cy, Z = z - cz;
    if (jv[2]) cuboidZ(X, Y, Z, h[0], h[1], h[2], jv[2], acc, 0, 1, 2);
    if (jv[0]) cuboidZ(Y, Z, X, h[1], h[2], h[0], jv[0], acc, 1, 2, 0);
    if (jv[1]) cuboidZ(Z, X, Y, h[2], h[0], h[1], jv[1], acc, 2, 0, 1);
  }


  // Cholesky factor of a symmetric positive definite matrix (row-major Float64Array, lower triangle)
  function cholesky(A, n) {
    const L = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = A[i * n + j]; const ri = i * n, rj = j * n;
      for (let k = 0; k < j; k++) s -= L[ri + k] * L[rj + k];
      L[ri + j] = i === j ? Math.sqrt(s) : s / L[rj + j];
    }
    return L;
  }
  function cholSolve(L, n, b) {
    const y = Float64Array.from(b);
    for (let i = 0; i < n; i++) { let s = y[i]; const r = i * n; for (let k = 0; k < i; k++) s -= L[r + k] * y[k]; y[i] = s / L[r + i]; }
    for (let i = n - 1; i >= 0; i--) { const v = y[i] /= L[i * n + i]; const r = i * n; for (let k = 0; k < i; k++) y[k] -= L[r + k] * v; }
    return y;
  }

  // forces per ampere etc. depend only on the bot-to-coil distance, so they are cached between Platform objects
  let unitCache = {key: "", map: new Map()};
  const tmp = [0, 0];

  function Platform(cfgIn) {
    const c = Object.assign({}, DEFAULTS, cfgIn || {}), mm = 1e-3;
    this.cfg = c;
    const nc = this.nc = c.n_coils | 0;
    if (nc < 3) throw new Error("The row needs at least 3 coils.");
    const P = this.pitch = c.pitch * mm;
    this.xc = Array.from({length: nc}, (_, k) => (k - (nc - 1) / 2) * P);
    this.currents = Array.from({length: nc}, (_, k) => Number((c.currents || [])[k]) || 0);
    this.body_w = c.body_w * mm; this.body_h = c.body_h * mm; this.flange = c.flange * mm;
    this.win_h = this.body_h - 2 * this.flange;
    if (!(this.win_h > 0)) throw new Error("Body height must be larger than two flanges.");
    this.r_in = 0.5 * c.bore_d * mm;
    const wp = (c.wire_d + c.enamel) * mm;
    this.n = Number(c.turns);
    this.r_out = this.r_in + this.n * wp * wp / this.win_h;
    this.fits = this.r_out <= 0.5 * this.body_w;
    this.z_top = 0.5 * this.win_h + this.flange;
    const aCu = Math.PI * (c.wire_d * mm) ** 2 / 4;
    this.wire_len = this.n * Math.PI * (this.r_in + this.r_out);
    this.r20 = RHO_CU * this.wire_len / aCu;
    this.m_cu = this.wire_len * aCu * 8960;
    const inch = 0.0254, aw = 0.5 * (this.r_in + this.r_out) / inch, bw = this.win_h / inch, cw = (this.r_out - this.r_in) / inch;
    this.l_wheeler = 0.8 * (aw * this.n) ** 2 / (6 * aw + 9 * bw + 10 * cw) * 1e-6;

    this.has_plate = !!c.plate;
    this.z_plate = -0.5 * this.body_h - c.plate_gap * mm;
    this.plate_R = this.plate_R_lin = 0;
    if (this.has_plate) {
      const mu = c.plate_mu_r, t = c.plate_t * mm, k = 1 / Math.max(this.r_out, 1e-4);
      this.plate_R_lin = (mu * mu - 1) * Math.sinh(k * t) / ((mu * mu + 1) * Math.sinh(k * t) + 2 * mu * Math.cosh(k * t));
    }
    const nr = c.n_r | 0, nz = c.n_z | 0, dr = (this.r_out - this.r_in) / nr, dz = this.win_h / nz;
    this.loop_r = []; this.loop_z = [];
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
      this.loop_r.push(this.r_in + dr * (i + 0.5)); this.loop_z.push(-0.5 * this.win_h + dz * (j + 0.5));
    }
    this.turns_per_loop = this.n / this.loop_r.length;

    this.has_core = !!c.core; this.core_z = []; this.nd = 0;
    if (this.has_core) {
      this.core_r = 0.5 * c.core_d * mm;
      const L = Math.min(c.core_len * mm, this.body_h), nd = this.nd = Math.max(1, Math.round(L / 1e-3));
      this.dz_core = L / nd;
      for (let k = 0; k < nd; k++) this.core_z.push(this.z_top - L + this.dz_core * (k + 0.5));
      this.chi = c.core_mu_r - 1;
      this._coreMatrix();
    }
    this._setPlateR(this.plate_R_lin);
    this.has_bot = !!c.bot;
    this.plate_sat_note = "";
    if (this.has_plate && c.plate_saturation) this._saturatePlate();
    this.bot_pos = null; this.bot_mass_kg = 0;
    if (this.has_bot) { this._setupBot(); this.bot_pos = [c.bot_x * mm, 0]; }
    this.moved_mass = c.bot_mass + c.payload + this.bot_mass_kg;
    this.m_core = this.solveCores(this.currents, this.bot_pos);
  }
  const proto = Platform.prototype;

  // ----- field of one coil or one core disc at horizontal distance rho: adds [B_rho, B_z] -----
  proto._coilRZ = function (rho, z, I, R, out) {
    const il = I * this.turns_per_loop; let r = 0, b = 0;
    for (let k = 0; k < this.loop_r.length; k++) {
      loopB(rho, z - this.loop_z[k], this.loop_r[k], il, tmp); r += tmp[0]; b += tmp[1];
      if (R) { loopB(rho, z - (2 * this.z_plate - this.loop_z[k]), this.loop_r[k], R * il, tmp); r += tmp[0]; b += tmp[1]; }
    }
    out[0] = r; out[1] = b; return out;
  };
  proto._discRZ = function (l, rho, z, mag, R, out) {
    const i = mag * this.dz_core;
    loopB(rho, z - this.core_z[l], this.core_r, i, tmp); let r = tmp[0], b = tmp[1];
    if (R) { loopB(rho, z - (2 * this.z_plate - this.core_z[l]), this.core_r, R * i, tmp); r += tmp[0]; b += tmp[1]; }
    out[0] = r; out[1] = b; return out;
  };

  // couplings depend only on how many pitches apart two coils are
  proto._coreMatrix = function () {
    const nd = this.nd, nc = this.nc, o = [0, 0];
    this.gReal = []; this.gImg = []; this.bReal = []; this.bImg = [];
    for (let d = 0; d < nc; d++) {
      const rho = d * this.pitch, g = new Float64Array(nd * nd), gi = new Float64Array(nd * nd), b = new Float64Array(nd), bi = new Float64Array(nd);
      for (let k = 0; k < nd; k++) {
        for (let l = 0; l < nd; l++) {
          g[k * nd + l] = loopB(rho, this.core_z[k] - this.core_z[l], this.core_r, this.dz_core, tmp)[1];
          if (this.has_plate) gi[k * nd + l] = loopB(rho, this.core_z[k] - (2 * this.z_plate - this.core_z[l]), this.core_r, this.dz_core, tmp)[1];
        }
        b[k] = this._coilRZ(rho, this.core_z[k], 1, 0, o)[1];
        if (this.has_plate) bi[k] = this._coilRZ(rho, this.core_z[k], 1, 1, o)[1] - b[k];
      }
      this.gReal.push(g); this.gImg.push(gi); this.bReal.push(b); this.bImg.push(bi);
    }
  };
  proto._setPlateR = function (R) {
    const r = this.plate_R = this.has_plate ? R : 0;
    if (!this.has_core) return;
    const nd = this.nd, nc = this.nc, N = nc * nd, G = this.G = new Float64Array(N * N);
    for (let a = 0; a < nc; a++) for (let b = 0; b < nc; b++) {
      const g = this.gReal[Math.abs(a - b)], gi = this.gImg[Math.abs(a - b)];
      for (let k = 0; k < nd; k++) for (let l = 0; l < nd; l++) G[(a * nd + k) * N + b * nd + l] = (g[k * nd + l] + r * gi[k * nd + l]) / MU0;
    }
    this.bUnit = this.bReal.map((v, d) => v.map((x, k) => x + r * this.bImg[d][k]));
  };
  // thin plate saturates near the cores: cut the image strength until the plate flux density under a coil at the
  // reference current is at most plate_bsat
  proto._saturatePlate = function () {
    const c = this.cfg, iRef = Math.max(c.bot ? Math.abs(c.drive_current) : 0, ...this.currents.map(Math.abs), 1e-6);
    const mid = this.nc >> 1, cur = new Array(this.nc).fill(0); cur[mid] = iRef;
    let r = this.plate_R_lin, b = 0;
    for (let it = 0; it < 12; it++) {
      this._setPlateR(r);
      b = this.plateFluxDensity(cur, this.solveCores(cur, null), null, mid);
      const target = b > c.plate_bsat ? this.plate_R_lin * Math.min(1, c.plate_bsat / Math.max(b, 1e-12)) : this.plate_R_lin;
      if (b <= c.plate_bsat * 1.01 && r >= target - 1e-3) break;
      r = 0.5 * r + 0.5 * Math.min(target, r * c.plate_bsat / b);
    }
    this._setPlateR(r);
    if (r < this.plate_R_lin - 1e-3) this.plate_sat_note = `plate saturates at ${iRef.toFixed(1)} A: image strength cut from ${this.plate_R_lin.toFixed(2)} to ${r.toFixed(2)}`;
  };
  // flux entering the plate inside radius r under coil i spreads out through the cross-section 2 pi r t
  proto.plateFluxDensity = function (currents, mcore, botPos, i) {
    if (!this.has_plate) return 0;
    const nRho = 8, nPhi = 12, z = this.z_plate + 1e-4, t = this.cfg.plate_t * 1e-3;
    let flux = 0, rPrev = 0, best = 0;
    for (const rad of [this.has_core ? this.core_r : this.r_in, this.r_out]) {
      for (let ir = 0; ir < nRho; ir++) {
        const r = rPrev + (rad - rPrev) * (ir + 0.5) / nRho;
        for (let ip = 0; ip < nPhi; ip++) {
          const ph = (ip + 0.5) * 2 * Math.PI / nPhi;
          flux += this.field(this.xc[i] + r * Math.cos(ph), r * Math.sin(ph), z, currents, mcore, botPos)[2] * r * ((rad - rPrev) / nRho) * (2 * Math.PI / nPhi);
        }
      }
      best = Math.max(best, Math.abs(flux) / (2 * Math.PI * rad * t)); rPrev = rad;
    }
    return best;
  };

  /* Core magnetisation: m = MS tanh(chi H / MS), H = (B_ext + G m)/mu0 - m, all discs together.
     Written as H(m) = (MS/chi) atanh(m/MS) it has a symmetric positive definite Jacobian, so Newton converges safely.
     `warm` = {m, L} from a nearby state reuses its factorisation. */
  proto._solve = function (bext, warm) {
    const N = bext.length, G = this.G, chi = this.chi, u = new Float64Array(N), q = new Float64Array(N), be = new Float64Array(N);
    for (let i = 0; i < N; i++) be[i] = bext[i] / (MU0 * MS);
    if (warm) u.set(warm.u);
    const residual = () => {
      let worst = 0;
      for (let i = 0; i < N; i++) { let s = be[i] - u[i] - Math.atanh(u[i]) / chi; const r = i * N; for (let j = 0; j < N; j++) s += G[r + j] * u[j]; q[i] = s; worst = Math.max(worst, Math.abs(s)); }
      return worst;
    };
    let L = warm ? warm.L : null, err = residual(), chord = 0;
    for (let it = 0; it < 60 && err > 1e-10; it++) {
      if (!L || chord > 12) {
        const A = new Float64Array(N * N);
        for (let i = 0; i < N * N; i++) A[i] = -G[i];
        for (let i = 0; i < N; i++) A[i * N + i] += 1 + 1 / (chi * (1 - u[i] * u[i]));
        L = cholesky(A, N); chord = 0;
      }
      const d = cholSolve(L, N, q); let step = 1;
      for (let i = 0; i < N; i++) { const lim = d[i] > 0 ? (1 - u[i]) / d[i] : d[i] < 0 ? (-1 - u[i]) / d[i] : Infinity; step = Math.min(step, 0.9 * lim); }
      for (let i = 0; i < N; i++) u[i] += step * d[i];
      const e2 = residual();
      if (e2 > 0.3 * err || step < 1) L = null;
      err = e2; chord++;
    }
    return {u, L};
  };
  proto._bext = function (currents, bAxis) {
    const nd = this.nd, nc = this.nc, b = new Float64Array(nc * nd);
    for (let j = 0; j < nc; j++) if (currents[j]) for (let c = 0; c < nc; c++) { const v = this.bUnit[Math.abs(c - j)]; for (let k = 0; k < nd; k++) b[c * nd + k] += currents[j] * v[k]; }
    if (bAxis) for (let i = 0; i < b.length; i++) b[i] += bAxis[i];
    return b;
  };
  proto._toM = function (sol) { return Array.from({length: this.nc}, (_, c) => Array.from(sol.u.subarray(c * this.nd, (c + 1) * this.nd), v => v * MS)); };
  proto.solveCores = function (currents, botPos) {
    if (!this.has_core) return null;
    return this._toM(this._solve(this._bext(currents, botPos && this.has_bot ? this.magnetAxisField(botPos) : null)));
  };

  // ----- bot -----
  proto._setupBot = function () {
    const c = this.cfg, mm = 1e-3, n = c.mag_n | 0;
    const dirs = c.mag_pattern === "custom" ? c.mag_dirs.slice() : Array.from({length: n}, (_, k) => PATTERNS[c.mag_pattern][k % 4]);
    if (dirs.length < n) throw new Error("Custom directions: enter one direction per block.");
    const L = c.mag_len * mm, W = c.mag_wid * mm, T = c.mag_thk * mm, S = c.mag_space * mm;
    const unit = {up: [0, 0, 1], down: [0, 0, -1], fwd: [1, 0, 0], back: [-1, 0, 0]};
    const zc = this.z_top + c.mag_gap * mm + 0.5 * T;
    this.mag_half = [L / 2, W / 2, T / 2];
    this.mag_off = []; this.mag_j = []; this.mag_dirs = dirs.slice(0, n);
    for (let k = 0; k < n; k++) {
      this.mag_off.push([(k - (n - 1) / 2) * (L + S), 0, zc]);
      const u = unit[dirs[k]]; if (!u) throw new Error("Unknown direction " + dirs[k] + ". Use up, down, fwd or back.");
      this.mag_j.push(u.map(v => v * c.mag_br));
    }
    this.row_len = n * L + (n - 1) * S;
    const g = c.mag_cells.map((nn, i) => Array.from({length: nn}, (_, q) => this.mag_half[i] * (2 * (q + 0.5) / nn - 1)));
    this.cloud = [];
    for (const x of g[0]) for (const y of g[1]) for (const z of g[2]) if (y >= -1e-12) this.cloud.push([x, y, z, y > 1e-12 ? 2 : 1]); // left-right symmetric
    this.cell_v = 8 * this.mag_half[0] * this.mag_half[1] * this.mag_half[2] / (c.mag_cells[0] * c.mag_cells[1] * c.mag_cells[2]);
    this.bot_mass_kg = c.mag_density * 8 * this.mag_half[0] * this.mag_half[1] * this.mag_half[2] * n;
    this.unitKey = JSON.stringify([this.plate_R, this.z_plate, this.loop_r, this.loop_z, this.n, this.has_core, this.core_r, this.core_z, this.mag_half, this.mag_off, this.mag_j, c.mag_cells]);
  };
  proto._addMagnets = function (px, x, y, z, acc, real, image) {
    for (let k = 0; k < this.mag_off.length; k++) {
      const o = this.mag_off[k], j = this.mag_j[k], R = this.plate_R;
      if (real !== false) cuboidB(x, y, z, px + o[0], 0, o[2], this.mag_half, j, acc);
      if (image !== false && R) cuboidB(x, y, z, px + o[0], 0, 2 * this.z_plate - o[2], this.mag_half, [-j[0] * R, -j[1] * R, j[2] * R], acc);
    }
  };
  proto.insideMagnet = function (pos, x, y, z, margin) {
    margin = margin === undefined ? 0.5e-3 : margin;
    if (!this.has_bot || !pos) return false;
    for (const o of this.mag_off)
      if (Math.abs(x - pos[0] - o[0]) < this.mag_half[0] + margin && Math.abs(y) < this.mag_half[1] + margin && Math.abs(z - o[2]) < this.mag_half[2] + margin) return true;
    return false;
  };
  // everything between the bot and ONE coil at distance dx = bot x - coil x: force [Fx, Fz] per ampere, per unit
  // magnetisation of each core disc, and the magnets' axial field on that core
  proto._unit = function (dx) {
    if (unitCache.key !== this.unitKey) unitCache = {key: this.unitKey, map: new Map()};
    const key = Math.round(dx * 1e7), hit = unitCache.map.get(key); if (hit) return hit;
    const d = 0.25e-3, nd = this.nd, R = this.plate_R, o = [0, 0];
    const u = {fc: [0, 0], fd: new Float64Array(2 * nd), b: new Float64Array(nd)};
    for (let k = 0; k < this.mag_off.length; k++) {
      const off = this.mag_off[k], mx = this.mag_j[k][0] / MU0 * this.cell_v, my = this.mag_j[k][1] / MU0 * this.cell_v, mz = this.mag_j[k][2] / MU0 * this.cell_v;
      for (const q of this.cloud) {
        const x = dx + off[0] + q[0], y = q[1], z = off[2] + q[2];
        for (let ax = 0; ax < 2; ax++) for (const s of [1, -1]) {
          const X = x + (ax ? 0 : s * d), Z = z + (ax ? s * d : 0), rho = Math.hypot(X, y), w = s * q[3] / (2 * d);
          const mr = rho > 1e-12 ? (mx * X + my * y) / rho : 0;
          this._coilRZ(rho, Z, 1, R, o); u.fc[ax] += w * (mr * o[0] + mz * o[1]);
          for (let l = 0; l < nd; l++) { this._discRZ(l, rho, Z, 1, R, o); u.fd[2 * l + ax] += w * (mr * o[0] + mz * o[1]); }
        }
      }
    }
    const acc = [0, 0, 0];
    for (let l = 0; l < nd; l++) { acc[0] = acc[1] = acc[2] = 0; this._addMagnets(dx, 0, 0, this.core_z[l], acc); u.b[l] = acc[2]; }
    unitCache.map.set(key, u); return u;
  };
  proto._imageForce = function () {          // pull of the magnets' own image in the plate (same everywhere on the row)
    if (!this.has_plate) return 0;
    if (this._fImg !== undefined) return this._fImg;
    const d = 0.25e-3, a = [0, 0, 0], b = [0, 0, 0]; let f = 0;
    for (let k = 0; k < this.mag_off.length; k++) for (const q of this.cloud) {
      const o = this.mag_off[k]; a.fill(0); b.fill(0);
      this._addMagnets(0, o[0] + q[0], q[1], o[2] + q[2] + d, a, false, true); this._addMagnets(0, o[0] + q[0], q[1], o[2] + q[2] - d, b, false, true);
      // the y component cancels between the two halves only for blocks without y magnetisation, which is all of them here
      for (let i = 0; i < 3; i++) f += q[3] * this.mag_j[k][i] / MU0 * this.cell_v * (a[i] - b[i]) / (2 * d);
    }
    return this._fImg = f;
  };
  proto.magnetAxisField = function (pos) {
    if (!this.has_core) return null;
    const nd = this.nd, out = new Float64Array(this.nc * nd);
    this.xc.forEach((x, c) => out.set(this._unit(pos[0] - x).b, c * nd));
    return out;
  };
  // force [forward, up] on the bot at x for given currents; units and warm start can be shared between calls
  proto.botForce = function (x, currents, ctx) {
    ctx = ctx || {}; const nd = this.nd;
    const us = ctx.us || (ctx.us = this.xc.map(c => this._unit(x - c)));
    let f0 = 0, f1 = this._imageForce(), mc = null, sol = null;
    for (let j = 0; j < this.nc; j++) { f0 += currents[j] * us[j].fc[0]; f1 += currents[j] * us[j].fc[1]; }
    if (this.has_core) {
      if (!ctx.b) { ctx.b = new Float64Array(this.nc * nd); us.forEach((u, c) => ctx.b.set(u.b, c * nd)); }
      sol = this._solve(this._bext(currents, ctx.b), ctx.warm);
      for (let c = 0; c < this.nc; c++) for (let l = 0; l < nd; l++) { const m = sol.u[c * nd + l] * MS; f0 += m * us[c].fd[2 * l]; f1 += m * us[c].fd[2 * l + 1]; }
      mc = this._toM(sol);
    }
    return {fwd: f0, down: -f1, mc, sol};
  };
  // one bot position: switch on every coil that helps (gain above 2 % of the best) with the sign that pushes forward
  proto.pathPoint = function (x, iDrive) {
    const nc = this.nc, ctx = {}, zero = new Array(nc).fill(0), r0 = this.botForce(x, zero, ctx);
    if (r0.sol && r0.sol.L) ctx.warm = r0.sol;
    const gains = zero.map((_, j) => { const cur = zero.slice(); cur[j] = iDrive; return this.botForce(x, cur, ctx).fwd - r0.fwd; });
    const gmax = Math.max(...gains.map(Math.abs));
    const cur = gains.map(g => Math.abs(g) > 0.02 * gmax ? Math.sign(g) * iDrive : 0), r = this.botForce(x, cur, ctx);
    return {f_fwd: r.fwd, f_down: r.down, cog_fwd: r0.fwd, cog_down: r0.down, coils: cur, mc: r.mc,
            power: cur.reduce((a, v) => a + v * v, 0) * this.r20, need: this.need(r.down)};
  };
  proto.need = function (down) { return this.cfg.mu_roll * Math.max(this.moved_mass * 9.81 + down, 0); };
  proto.pathSetup = function (stepMm) {
    const c = this.cfg, step = (stepMm || c.path_step) * 1e-3, a = Math.max(1, Math.min(this.nc, c.path_from | 0)) - 1, b = Math.max(1, Math.min(this.nc, c.path_to | 0)) - 1;
    if (b <= a) throw new Error("The stop coil must come after the start coil.");
    const len = this.xc[b] - this.xc[a], n = Math.floor(len / step + 1e-6);
    return {x0: this.xc[a], len, s: Array.from({length: n + 1}, (_, k) => k * step)};
  };
  proto.pathStudy = function (iDrive, stepMm) {
    const {x0, s} = this.pathSetup(stepMm), res = {s: []};
    for (const si of s) { const r = this.pathPoint(x0 + si, iDrive === undefined ? this.cfg.drive_current : iDrive); res.s.push(si); for (const k in r) (res[k] = res[k] || []).push(r[k]); }
    return res;
  };
  // bot released at rest: m a = F_fwd - mu (m g + F_down); it stays put while F_fwd is below friction
  proto.motion = function (path, dt, tMax) {
    dt = dt || 1e-3; tMax = tMax || 10;
    const m = this.moved_mass, sEnd = path.s[path.s.length - 1], h = path.s[1] - path.s[0];
    const at = (x, ys) => { const q = Math.min(ys.length - 1, x / h), i = Math.min(ys.length - 2, Math.floor(q)); return ys[i] + (q - i) * (ys[i + 1] - ys[i]); };
    let t = 0, s = 0, v = 0, stalled = false; const out = {t: [0], s: [0], v: [0]};
    while (t < tMax && s < sEnd) {
      const f = at(s, path.f_fwd), fric = this.need(at(s, path.f_down));
      if (v <= 1e-9 && f <= fric) { stalled = true; break; }
      v = Math.max(v + (f - fric) / m * dt, 0); s += v * dt; t += dt;
      out.t.push(t); out.s.push(Math.min(s, sEnd)); out.v.push(v);
    }
    out.stalled = stalled; out.reached = s >= sEnd; return out;
  };

  // ----- field at a point -----
  proto.field = function (x, y, z, currents, mcore, botPos) {
    currents = currents || this.currents; mcore = mcore === undefined ? this.m_core : mcore; botPos = botPos === undefined ? this.bot_pos : botPos;
    const acc = [0, 0, 0], o = [0, 0];
    for (let j = 0; j < this.nc; j++) {
      const dx = x - this.xc[j], rho = Math.hypot(dx, y), ct = rho > 1e-12 ? dx / rho : 0, st = rho > 1e-12 ? y / rho : 0;
      if (currents[j]) { this._coilRZ(rho, z, currents[j], this.plate_R, o); acc[0] += o[0] * ct; acc[1] += o[0] * st; acc[2] += o[1]; }
      if (mcore) for (let l = 0; l < this.nd; l++) if (mcore[j][l]) { this._discRZ(l, rho, z, mcore[j][l], this.plate_R, o); acc[0] += o[0] * ct; acc[1] += o[0] * st; acc[2] += o[1]; }
    }
    if (botPos && this.has_bot) this._addMagnets(botPos[0], x, y, z, acc);
    return acc;
  };

  /* Fast drawing. One height z: the field of a coil and of each core disc against distance (all coils are alike), and
     the magnets' field on a grid that moves with the bot. A frame is then only table look-ups. */
  proto.rowTable = function (z, rhoMax, dr) {
    const n = Math.ceil(rhoMax / dr) + 2, nd = this.nd, t = {z, dr, n, c: new Float64Array(2 * n), d: new Float64Array(2 * n * nd)}, o = [0, 0];
    for (let i = 0; i < n; i++) {
      this._coilRZ(i * dr, z, 1, this.plate_R, o); t.c[2 * i] = o[0]; t.c[2 * i + 1] = o[1];
      for (let l = 0; l < nd; l++) { this._discRZ(l, i * dr, z, 1, this.plate_R, o); t.d[2 * (l * n + i)] = o[0]; t.d[2 * (l * n + i) + 1] = o[1]; }
    }
    return t;
  };
  proto.combine = function (t, currents, mcore) {      // per coil: field against distance for this state
    return this.xc.map((_, j) => {
      const a = new Float64Array(2 * t.n), I = currents[j];
      if (I) for (let i = 0; i < a.length; i++) a[i] = I * t.c[i];
      if (mcore) for (let l = 0; l < this.nd; l++) { const m = mcore[j][l], off = 2 * l * t.n; if (m) for (let i = 0; i < a.length; i++) a[i] += m * t.d[off + i]; }
      return a;
    });
  };
  // mutual inductance [H] between two coils k pitches apart, cores and plate included
  proto.mutual = function (k) {
    const a = Math.max(0, (this.nc - 1 - k) >> 1), i = a + k, cur = new Array(this.nc).fill(0); cur[a] = 1;
    const mc = this.solveCores(cur, null), nR = 6, nPhi = 12; let total = 0;
    for (let q = 0; q < this.loop_r.length; q++) {
      const rad = this.loop_r[q], edges = this.has_core && this.core_r < rad ? [0, this.core_r, rad] : [0, rad];
      for (let s = 0; s + 1 < edges.length; s++) for (let ir = 0; ir < nR; ir++) {
        const w0 = (edges[s + 1] - edges[s]) / nR, r = edges[s] + w0 * (ir + 0.5);
        for (let ip = 0; ip < nPhi / 2; ip++) { const ph = (ip + 0.5) * 2 * Math.PI / nPhi; total += 2 * this.field(this.xc[i] + r * Math.cos(ph), r * Math.sin(ph), this.loop_z[q], cur, mc, null)[2] * r * w0 * (2 * Math.PI / nPhi); }
      }
    }
    return total * this.turns_per_loop;
  };

  root.RowModel = { Platform, loopB, ellKE, cuboidB, DEFAULTS, PATTERNS, MU0 };
  if (typeof module !== "undefined") module.exports = root.RowModel;
})(typeof window !== "undefined" ? window : globalThis);
