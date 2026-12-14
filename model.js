/* 5-coil plus platform field model: the same physics and the same config keys as plus_field.py.
   Lengths in the config are mm, currents in A; everything inside is SI. */
(function (root) {
  const MU0 = 4e-7 * Math.PI, RHO_CU = 1.72e-8, MS = 1.5 / MU0;
  const DEFAULTS = {
    body_w: 50, body_h: 20, flange: 2, bore_d: 10, wire_d: 0.8, enamel: 0.05, turns: 350, pitch: 100,
    currents: [0, 0, 2, 0, 0], core: true, core_d: 10, core_len: 20, core_mu_r: 1000,
    plane_gap: 7, section: "row", map_half: 150, map_n: 121, n_r: 6, n_z: 6
  };

  // Complete elliptic integrals K(m), E(m) by the arithmetic-geometric mean, m = k^2.
  function ellKE(m) {
    let a = 1, b = Math.sqrt(1 - m), c = Math.sqrt(m), sum = 0.5 * m, p = 0.5;
    for (let n = 0; n < 30 && Math.abs(c) > 1e-16; n++) {
      const an = 0.5 * (a + b); c = 0.5 * (a - b); b = Math.sqrt(a * b); a = an;
      p *= 2; sum += p * c * c;
    }
    const K = Math.PI / (2 * a);
    return [K, K * (1 - sum)];
  }

  // (Br, Bz) [T] of a loop of radius a at z = 0 carrying current I, at (rho, z). Writes into out.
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

  function solveLinear(A, b) {               // Gaussian elimination with partial pivoting (A is n x n, row arrays)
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
    }
    this.m_core = this.solveCores(this.currents);
  }

  const tmp = [0, 0];
  // add the field of coil j (current I) or of core m (magnetisation array) at (x,y,z) into acc
  Platform.prototype._addCoil = function (j, I, x, y, z, acc) {
    const dx = x - this.centres[j][0], dy = y - this.centres[j][1], rho = Math.hypot(dx, dy);
    const ct = rho > 1e-12 ? dx / rho : 0, st = rho > 1e-12 ? dy / rho : 0, il = I * this.turns_per_loop;
    for (let k = 0; k < this.loop_r.length; k++) {
      loopB(rho, z - this.loop_z[k], this.loop_r[k], il, tmp);
      acc[0] += tmp[0] * ct; acc[1] += tmp[0] * st; acc[2] += tmp[1];
    }
  };
  Platform.prototype._addCore = function (m, mag, x, y, z, acc) {
    const dx = x - this.centres[m][0], dy = y - this.centres[m][1], rho = Math.hypot(dx, dy);
    const ct = rho > 1e-12 ? dx / rho : 0, st = rho > 1e-12 ? dy / rho : 0;
    for (let k = 0; k < this.core_z.length; k++) {
      if (!mag[k]) continue;
      loopB(rho, z - this.core_z[k], this.core_r, mag[k] * this.dz_core, tmp);
      acc[0] += tmp[0] * ct; acc[1] += tmp[0] * st; acc[2] += tmp[1];
    }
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
  };

  // magnetisation [A/m] of every core disc, all five cores solved together, tanh saturation at 1.5 T
  Platform.prototype.solveCores = function (currents) {
    if (!this.has_core) return null;
    const nd = this.core_z.length, N = 5 * nd, bext = new Array(N).fill(0), acc = [0, 0, 0];
    for (let c = 0; c < 5; c++) for (let k = 0; k < nd; k++) {
      acc[0] = acc[1] = acc[2] = 0;
      for (let j = 0; j < 5; j++) if (currents[j]) this._addCoil(j, currents[j], this.centres[c][0], this.centres[c][1], this.core_z[k], acc);
      bext[c * nd + k] = acc[2];
    }
    let chiEff = new Array(N).fill(this.chi), m = new Array(N).fill(0);
    for (let it = 0; it < 60; it++) {
      const A = this.G.map((row, i) => row.map((g, j) => (i === j ? 1 + chiEff[i] : 0) - chiEff[i] * g / MU0));
      m = solveLinear(A, bext.map((b, i) => chiEff[i] * b / MU0));
      let maxChange = 0;
      chiEff = chiEff.map((ce, i) => {
        let gm = 0; const row = this.G[i]; for (let j = 0; j < N; j++) gm += row[j] * m[j];
        const h = (bext[i] + gm) / MU0 - m[i];
        const cs = Math.abs(h) > 1e-6 ? MS * Math.tanh(this.chi * h / MS) / h : this.chi;
        const nv = 0.5 * ce + 0.5 * cs; maxChange = Math.max(maxChange, Math.abs(nv - ce) / ce); return nv;
      });
      if (maxChange < 1e-9) break;
    }
    const out = []; for (let c = 0; c < 5; c++) out.push(m.slice(c * nd, (c + 1) * nd));
    return out;
  };

  Platform.prototype.field = function (x, y, z, currents, mcore) {
    currents = currents || this.currents; mcore = mcore === undefined ? this.m_core : mcore;
    const acc = [0, 0, 0];
    for (let j = 0; j < 5; j++) if (currents[j]) this._addCoil(j, currents[j], x, y, z, acc);
    if (mcore) for (let m = 0; m < 5; m++) this._addCore(m, mcore[m], x, y, z, acc);
    return acc;
  };

  // flux linkage of coil i from the given sources (use for mutual terms only)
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
            total += this.field(this.centres[i][0] + r * Math.cos(ph), this.centres[i][1] + r * Math.sin(ph), zl, currents, mcore)[2] * r * w;
          }
        }
      }
    }
    return total * this.turns_per_loop;
  };

  // mutual inductance [H] of the three distinct pairs: neighbour (3-4), arm-to-arm corner (1-2), opposite arms (2-4)
  Platform.prototype.mutuals = function () {
    const out = {};
    for (const [name, j, i] of [["neighbour", 2, 3], ["corner", 0, 1], ["opposite", 1, 3]]) {
      const cur = [0, 0, 0, 0, 0]; cur[j] = 1;
      out[name] = this.fluxThrough(i, cur, this.solveCores(cur));
    }
    return out;
  };

  root.PlusModel = { Platform, loopB, ellKE, DEFAULTS, MU0 };
  if (typeof module !== "undefined") module.exports = root.PlusModel;
})(typeof window !== "undefined" ? window : globalThis);
