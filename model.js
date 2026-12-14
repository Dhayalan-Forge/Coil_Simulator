/* 5-coil plus platform with a magnet-array bot: the same physics and the same config keys as plus_field.py.
   Lengths in the config are mm, currents in A, Br in T; everything inside is SI. */
(function (root) {
  const MU0 = 4e-7 * Math.PI, RHO_CU = 1.72e-8, MS = 1.5 / MU0;
  const DEFAULTS = {
    body_w: 50, body_h: 20, flange: 2, bore_d: 10, wire_d: 0.8, enamel: 0.05, turns: 350, pitch: 100,
    currents: [0, 0, 2, 0, 0], core: true, core_d: 10, core_len: 20, core_mu_r: 1000,
    plane_gap: 3.5, section: "column", map_half: 150, map_n: 121, n_r: 6, n_z: 6,
    bot: true, bot_axis: "y", bot_x: 0, bot_y: 50, mag_gap: 7, mag_n: 4, mag_len: 25, mag_wid: 25, mag_thk: 10,
    mag_space: 0, mag_br: 0.39, mag_pattern: "halbach_down", mag_dirs: ["down", "back", "up", "fwd"],
    drive_current: 3, path_step: 4, mag_cells: [4, 4, 2]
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

  function solveLinear(A, b) {
    const n = b.length, M = A.map((r, i) => [...r, b[i]]);
    for (let k = 0; k < n; k++) {
      let p = k; for (let i = k + 1; i < n; i++) if (Math.abs(M[i][k]) > Math.abs(M[p][k])) p = i;
      [M[k], M[p]] = [M[p], M[k]];
      for (let i = k + 1; i < n; i++) {
        const f = M[i][k] / M[k][k]; if (!f) continue;
        for (let j = k; j <= n; j++) M[i][j] -= f * M[k][j];
      }
    }
    const x = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) { let s = M[i][n]; for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / M[i][i]; }
    return x;
  }
  function luFactor(A) {
    const n = A.length, LU = A.map(r => r.slice()), piv = [...Array(n).keys()];
    for (let k = 0; k < n; k++) {
      let p = k; for (let i = k + 1; i < n; i++) if (Math.abs(LU[i][k]) > Math.abs(LU[p][k])) p = i;
      [LU[k], LU[p]] = [LU[p], LU[k]]; [piv[k], piv[p]] = [piv[p], piv[k]];
      for (let i = k + 1; i < n; i++) {
        const f = (LU[i][k] /= LU[k][k]); if (!f) continue;
        const ri = LU[i], rk = LU[k]; for (let j = k + 1; j < n; j++) ri[j] -= f * rk[j];
      }
    }
    return {LU, piv};
  }
  function luSolve({LU, piv}, b) {
    const n = b.length, y = piv.map(i => b[i]);
    for (let i = 0; i < n; i++) { let s = y[i]; const r = LU[i]; for (let j = 0; j < i; j++) s -= r[j] * y[j]; y[i] = s; }
    for (let i = n - 1; i >= 0; i--) { let s = y[i]; const r = LU[i]; for (let j = i + 1; j < n; j++) s -= r[j] * y[j]; y[i] = s / r[i]; }
    return y;
  }

  function Platform(cfgIn) {
    const c = Object.assign({}, DEFAULTS, cfgIn || {}), mm = 1e-3;
    this.cfg = c;
    const P = this.pitch = c.pitch * mm;
    this.centres = [[0, P], [-P, 0], [0, 0], [P, 0], [0, -P]];
    this.currents = c.currents.map(Number);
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

    const nr = c.n_r | 0, nz = c.n_z | 0, dr = (this.r_out - this.r_in) / nr, dz = this.win_h / nz;
    this.loop_r = []; this.loop_z = [];
    for (let i = 0; i < nr; i++) for (let j = 0; j < nz; j++) {
      this.loop_r.push(this.r_in + dr * (i + 0.5)); this.loop_z.push(-0.5 * this.win_h + dz * (j + 0.5));
    }
    this.turns_per_loop = this.n / this.loop_r.length;

    this.has_core = !!c.core;
    this.core_z = [];
    if (this.has_core) {
      this.core_r = 0.5 * c.core_d * mm;
      const L = Math.min(c.core_len * mm, this.body_h), nd = Math.max(1, Math.round(L / 1e-3));
      this.dz_core = L / nd;
      for (let k = 0; k < nd; k++) this.core_z.push(this.z_top - L + this.dz_core * (k + 0.5));
      this.chi = c.core_mu_r - 1;
      this._coreMatrix();
      this.bc_unit = [];
      const acc = [0, 0, 0];
      for (let j = 0; j < 5; j++) {
        const row = [];
        for (let cc = 0; cc < 5; cc++) for (let k = 0; k < nd; k++) {
          acc[0] = acc[1] = acc[2] = 0;
          this._addCoil(j, 1, this.centres[cc][0], this.centres[cc][1], this.core_z[k], acc);
          row.push(acc[2]);
        }
        this.bc_unit.push(row);
      }
    }
    this.has_bot = !!c.bot;
    this.bot_pos = null;
    if (this.has_bot) { this._setupBot(); this.bot_pos = [c.bot_x * mm, c.bot_y * mm]; }
    this.m_core = this.solveCores(this.currents, this.bot_pos);
  }

  const tmp = [0, 0];
  Platform.prototype._addCoil = function (j, I, x, y, z, acc) {
    const dx = x - this.centres[j][0], dy = y - this.centres[j][1], rho = Math.hypot(dx, dy);
    const ct = rho > 1e-12 ? dx / rho : 0, st = rho > 1e-12 ? dy / rho : 0, il = I * this.turns_per_loop;
    for (let k = 0; k < this.loop_r.length; k++) {
      loopB(rho, z - this.loop_z[k], this.loop_r[k], il, tmp);
      acc[0] += tmp[0] * ct; acc[1] += tmp[0] * st; acc[2] += tmp[1];
    }
  };
  Platform.prototype._addDisc = function (m, l, mag, x, y, z, acc) {
    const dx = x - this.centres[m][0], dy = y - this.centres[m][1], rho = Math.hypot(dx, dy);
    const ct = rho > 1e-12 ? dx / rho : 0, st = rho > 1e-12 ? dy / rho : 0;
    loopB(rho, z - this.core_z[l], this.core_r, mag * this.dz_core, tmp);
    acc[0] += tmp[0] * ct; acc[1] += tmp[0] * st; acc[2] += tmp[1];
  };
  Platform.prototype._addCore = function (m, mag, x, y, z, acc) {
    for (let l = 0; l < this.core_z.length; l++) if (mag[l]) this._addDisc(m, l, mag[l], x, y, z, acc);
  };

  Platform.prototype._coreMatrix = function () {
    const nd = this.core_z.length, G = [];
    for (let c = 0; c < 5; c++) for (let k = 0; k < nd; k++) {
      const row = new Array(5 * nd);
      for (let m = 0; m < 5; m++) {
        const d = Math.hypot(this.centres[c][0] - this.centres[m][0], this.centres[c][1] - this.centres[m][1]);
        for (let l = 0; l < nd; l++) row[m * nd + l] = loopB(d, this.core_z[k] - this.core_z[l], this.core_r, this.dz_core, tmp)[1];
      }
      G.push(row);
    }
    this.G = G;
    this.lu = luFactor(G.map((row, i) => row.map((g, j) => (i === j ? 1 + this.chi : 0) - this.chi * g / MU0)));
  };

  Platform.prototype.solveCores = function (currents, botPos, bMagAxis) {
    if (!this.has_core) return null;
    const nd = this.core_z.length, N = 5 * nd, bext = new Array(N).fill(0);
    for (let j = 0; j < 5; j++) if (currents[j]) { const r = this.bc_unit[j]; for (let i = 0; i < N; i++) bext[i] += currents[j] * r[i]; }
    if (!bMagAxis && botPos && this.has_bot) bMagAxis = this.magnetAxisField(botPos);
    if (bMagAxis) for (let i = 0; i < N; i++) bext[i] += bMagAxis[i];
    let m = luSolve(this.lu, bext.map(b => this.chi * b / MU0));
    const hOf = (mv) => { const h = new Array(N); for (let i = 0; i < N; i++) { let gm = 0; const r = this.G[i]; for (let j = 0; j < N; j++) gm += r[j] * mv[j]; h[i] = (bext[i] + gm) / MU0 - mv[i]; } return h; };
    let h = hOf(m);
    if (Math.max(...h.map(v => this.chi * Math.abs(v) / MS)) > 0.05) {
      let chiEff = new Array(N).fill(this.chi);
      for (let it = 0; it < 80; it++) {
        let maxChange = 0;
        chiEff = chiEff.map((ce, i) => {
          const cs = Math.abs(h[i]) > 1e-6 ? MS * Math.tanh(this.chi * h[i] / MS) / h[i] : this.chi;
          const v = 0.5 * ce + 0.5 * cs; maxChange = Math.max(maxChange, Math.abs(v - ce) / ce); return v;
        });
        const A = this.G.map((row, i) => row.map((g, j) => (i === j ? 1 + chiEff[i] : 0) - chiEff[i] * g / MU0));
        m = solveLinear(A, bext.map((b, i) => chiEff[i] * b / MU0));
        h = hOf(m);
        if (maxChange < 1e-7) break;
      }
    }
    const out = []; for (let c = 0; c < 5; c++) out.push(m.slice(c * nd, (c + 1) * nd));
    return out;
  };

  // ----- bot -----
  Platform.prototype._setupBot = function () {
    const c = this.cfg, mm = 1e-3, n = c.mag_n | 0;
    const dirs = c.mag_pattern === "custom" ? c.mag_dirs.slice() : Array.from({length: n}, (_, k) => PATTERNS[c.mag_pattern][k % 4]);
    if (dirs.length < n) throw new Error("mag_dirs needs one direction per block");
    const L = c.mag_len * mm, W = c.mag_wid * mm, T = c.mag_thk * mm, S = c.mag_space * mm, alongY = c.bot_axis === "y";
    const fwd = alongY ? [0, -1, 0] : [1, 0, 0];
    const unit = {up: [0, 0, 1], down: [0, 0, -1], fwd, back: fwd.map(v => -v)};
    const zc = this.z_top + c.mag_gap * mm + 0.5 * T;
    this.mag_half = alongY ? [W / 2, L / 2, T / 2] : [L / 2, W / 2, T / 2];
    this.mag_off = []; this.mag_j = []; this.mag_dirs = dirs.slice(0, n);
    for (let k = 0; k < n; k++) {
      const s = (k - (n - 1) / 2) * (L + S);
      this.mag_off.push([fwd[0] * s, fwd[1] * s, zc]);
      const u = unit[dirs[k]]; if (!u) throw new Error("unknown direction " + dirs[k]);
      this.mag_j.push(u.map(v => v * c.mag_br));
    }
    const [na, nc, nt] = c.mag_cells, counts = alongY ? [nc, na, nt] : [na, nc, nt];
    const g = counts.map((nn, i) => Array.from({length: nn}, (_, q) => this.mag_half[i] * (2 * (q + 0.5) / nn - 1)));
    this.cloud = [];
    for (const x of g[0]) for (const y of g[1]) for (const z of g[2]) this.cloud.push([x, y, z]);
    this.cell_v = 8 * this.mag_half[0] * this.mag_half[1] * this.mag_half[2] / this.cloud.length;
    this.bot_mass_kg = 4900 * 8 * this.mag_half[0] * this.mag_half[1] * this.mag_half[2] * n;
  };
  Platform.prototype._addMagnets = function (pos, x, y, z, acc) {
    for (let k = 0; k < this.mag_off.length; k++) {
      const o = this.mag_off[k];
      cuboidB(x, y, z, pos[0] + o[0], pos[1] + o[1], o[2], this.mag_half, this.mag_j[k], acc);
    }
  };
  Platform.prototype.insideMagnet = function (pos, x, y, z, margin) {
    margin = margin === undefined ? 0.5e-3 : margin;
    if (!this.has_bot || !pos) return false;
    for (const o of this.mag_off)
      if (Math.abs(x - pos[0] - o[0]) < this.mag_half[0] + margin && Math.abs(y - pos[1] - o[1]) < this.mag_half[1] + margin &&
          Math.abs(z - o[2]) < this.mag_half[2] + margin) return true;
    return false;
  };
  Platform.prototype.magnetAxisField = function (pos) {
    if (!this.has_core) return null;
    const out = [], acc = [0, 0, 0];
    for (let cc = 0; cc < 5; cc++) for (const z of this.core_z) {
      acc[0] = acc[1] = acc[2] = 0; this._addMagnets(pos, this.centres[cc][0], this.centres[cc][1], z, acc); out.push(acc[2]);
    }
    return out;
  };
  // force per 1 A in each coil, per unit magnetisation of each core disc, and the magnets' field on the core axes
  Platform.prototype.botUnitData = function (pos, d) {
    d = d || 0.25e-3;
    const pts = [], mom = [];
    for (let k = 0; k < this.mag_off.length; k++) {
      const o = this.mag_off[k], mj = this.mag_j[k].map(v => v / MU0 * this.cell_v);
      for (const q of this.cloud) { pts.push([pos[0] + o[0] + q[0], pos[1] + o[1] + q[1], o[2] + q[2]]); mom.push(mj); }
    }
    const acc = [0, 0, 0], b1 = [0, 0, 0];
    const forceFrom = (add) => {
      const f = [0, 0, 0];
      for (let ax = 0; ax < 3; ax++) {
        let s = 0;
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i], mo = mom[i];
          acc[0] = acc[1] = acc[2] = 0;
          add(p[0] + (ax === 0 ? d : 0), p[1] + (ax === 1 ? d : 0), p[2] + (ax === 2 ? d : 0), acc);
          b1[0] = acc[0]; b1[1] = acc[1]; b1[2] = acc[2];
          acc[0] = acc[1] = acc[2] = 0;
          add(p[0] - (ax === 0 ? d : 0), p[1] - (ax === 1 ? d : 0), p[2] - (ax === 2 ? d : 0), acc);
          s += mo[0] * (b1[0] - acc[0]) + mo[1] * (b1[1] - acc[1]) + mo[2] * (b1[2] - acc[2]);
        }
        f[ax] = s / (2 * d);
      }
      return f;
    };
    const fCoil = [0, 1, 2, 3, 4].map(j => forceFrom((x, y, z, a) => this._addCoil(j, 1, x, y, z, a)));
    let fDisc = null, bAxis = null;
    if (this.has_core) {
      fDisc = [];
      for (let m = 0; m < 5; m++) for (let l = 0; l < this.core_z.length; l++) fDisc.push(forceFrom((x, y, z, a) => this._addDisc(m, l, 1, x, y, z, a)));
      bAxis = this.magnetAxisField(pos);
    }
    return {fCoil, fDisc, bAxis};
  };
  Platform.prototype.botForce = function (u, currents) {
    const f = [0, 0, 0];
    for (let j = 0; j < 5; j++) for (let a = 0; a < 3; a++) f[a] += currents[j] * u.fCoil[j][a];
    let mc = null;
    if (this.has_core) {
      mc = this.solveCores(currents, null, u.bAxis);
      const flat = mc.flat();
      for (let i = 0; i < flat.length; i++) for (let a = 0; a < 3; a++) f[a] += flat[i] * u.fDisc[i][a];
    }
    return {f, mc};
  };
  // one position of the path study: forward unit vector, drive current -> forces and the coil currents used
  Platform.prototype.pathPoint = function (pos, fwd, iDrive) {
    const dot = (f) => f[0] * fwd[0] + f[1] * fwd[1];
    const u = this.botUnitData(pos), f0 = this.botForce(u, [0, 0, 0, 0, 0]).f;
    const gains = [0, 1, 2, 3, 4].map(j => { const cur = [0, 0, 0, 0, 0]; cur[j] = iDrive; const fj = this.botForce(u, cur).f; return dot([fj[0] - f0[0], fj[1] - f0[1]]); });
    const gmax = Math.max(...gains.map(Math.abs));
    const cur = gains.map(g => Math.abs(g) > 0.02 * gmax ? Math.sign(g) * iDrive : 0);
    const f = this.botForce(u, cur).f;
    let jb = 0; gains.forEach((g, j) => { if (Math.abs(g) > Math.abs(gains[jb])) jb = j; });
    const cur1 = [0, 0, 0, 0, 0]; cur1[jb] = Math.sign(gains[jb]) * iDrive;
    return {f_fwd: dot(f), f_side: fwd[0] * f[1] - fwd[1] * f[0], f_down: -f[2], cog_fwd: dot(f0), cog_down: -f0[2],
            coils: cur, power: cur.reduce((a, v) => a + v * v, 0) * this.r20, f_fwd_best1: dot(this.botForce(u, cur1).f)};
  };
  Platform.prototype.pathSetup = function (stepMm) {
    const c = this.cfg, step = (stepMm || c.path_step) * 1e-3, alongY = c.bot_axis === "y";
    const fwd = alongY ? [0, -1] : [1, 0], start = alongY ? [0, this.pitch] : [-this.pitch, 0];
    const n = Math.floor(2 * this.pitch / step + 1e-6);
    return {fwd, start, s: Array.from({length: n + 1}, (_, k) => k * step)};
  };
  Platform.prototype.pathStudy = function (iDrive, stepMm) {
    iDrive = iDrive === undefined ? this.cfg.drive_current : iDrive;
    const {fwd, start, s} = this.pathSetup(stepMm);
    const res = {s: [], f_fwd: [], f_side: [], f_down: [], cog_fwd: [], cog_down: [], coils: [], power: [], f_fwd_best1: []};
    for (const si of s) {
      const r = this.pathPoint([start[0] + fwd[0] * si, start[1] + fwd[1] * si], fwd, iDrive);
      res.s.push(si); for (const k in r) res[k].push(r[k]);
    }
    return res;
  };

  Platform.prototype.field = function (x, y, z, currents, mcore, botPos) {
    currents = currents || this.currents; mcore = mcore === undefined ? this.m_core : mcore;
    botPos = botPos === undefined ? this.bot_pos : botPos;
    const acc = [0, 0, 0];
    for (let j = 0; j < 5; j++) if (currents[j]) this._addCoil(j, currents[j], x, y, z, acc);
    if (mcore) for (let m = 0; m < 5; m++) this._addCore(m, mcore[m], x, y, z, acc);
    if (botPos && this.has_bot) this._addMagnets(botPos, x, y, z, acc);
    return acc;
  };

  Platform.prototype.fluxThrough = function (i, currents, mcore, nRho, nPhi) {
    nRho = nRho || 8; nPhi = nPhi || 12;
    let total = 0;
    for (let k = 0; k < this.loop_r.length; k++) {
      const a = this.loop_r[k], zl = this.loop_z[k];
      const edges = this.has_core && this.core_r < a ? [0, this.core_r, a] : [0, a];
      for (let s = 0; s + 1 < edges.length; s++) {
        const r0 = edges[s], r1 = edges[s + 1], w = (r1 - r0) / nRho * (2 * Math.PI / nPhi);
        for (let ir = 0; ir < nRho; ir++) {
          const r = r0 + (r1 - r0) * (ir + 0.5) / nRho;
          for (let ip = 0; ip < nPhi; ip++) {
            const ph = (ip + 0.5) * 2 * Math.PI / nPhi;
            total += this.field(this.centres[i][0] + r * Math.cos(ph), this.centres[i][1] + r * Math.sin(ph), zl, currents, mcore, null)[2] * r * w;
          }
        }
      }
    }
    return total * this.turns_per_loop;
  };

  Platform.prototype.mutuals = function () {
    const out = {};
    for (const [name, j, i] of [["neighbour", 2, 3], ["corner", 0, 1], ["opposite", 1, 3]]) {
      const cur = [0, 0, 0, 0, 0]; cur[j] = 1;
      out[name] = this.fluxThrough(i, cur, this.solveCores(cur, null));
    }
    return out;
  };

  root.PlusModel = { Platform, loopB, ellKE, cuboidB, DEFAULTS, PATTERNS, MU0 };
  if (typeof module !== "undefined") module.exports = root.PlusModel;
})(typeof window !== "undefined" ? window : globalThis);
