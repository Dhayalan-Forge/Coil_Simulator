"""Magnetic field and bot force on a 5-coil plus platform (any coil size and turn count, optional iron cores),
with a bot carrying a row of block magnets (default: 4 ferrite blocks in a Halbach array).

Layout (coil numbers as in the brief's Milestone 1 plus pattern, pitch P between centres):
            1            1 = (0, +P)
        2   3   4        2 = (-P, 0), 3 = (0, 0), 4 = (+P, 0)
            5            5 = (0, -P)

Model (same physics as process.py / core_study.py, extended to 5 coils and a magnet array):
  * Each coil is a round winding (r_in = bore/2 to r_out) of N turns, modelled as a grid of circular loops;
    each loop uses the exact elliptic-integral formula (checked here against Biot-Savart).
  * r_out follows from the turn count: a square stack of wires of pitch (wire + enamel) filling the window
    (body height minus two flanges). A warning is printed if r_out exceeds the body.
  * Optional soft-iron core in each bore: a stack of 1 mm discs, each equivalent to a surface-current loop.
    All 5 cores are solved together; each core is magnetised by every coil, every other core and the bot
    magnets (axial field only), linear permeability with tanh saturation at 1.5 T. +-25 % until an FEM check.
  * Bot magnets: uniformly magnetised blocks. Their field uses the exact closed form for a cuboid (checked
    against magpylib when it is installed). The force on the bot is the sum over a cloud of small dipoles in
    each block of grad(m . B), with B from the coils and the cores (which carries the cogging, since the cores
    are magnetised by the magnets too). Torque is not computed.
  * Optional steel plate under the coils (default 0.5 mm, mu_r 500): image method. Every source (coil loops, core
    discs, magnet blocks) gets a mirror image below the plate's top face, scaled by the reflection coefficient of a thin
    permeable sheet, R = (mu^2-1) sinh(kt) / ((mu^2+1) sinh(kt) + 2 mu cosh(kt)), taken at k = 1 / r_out. The plate is
    infinite and linear; the script estimates the flux density in it near each coil and warns when it would saturate.
  * Motion: from the path forces, the bot (moved mass, rolling friction on weight + magnetic down pull) is integrated
    in time from rest at the start coil, to show whether and how fast it reaches the end coil.
  * Path study: the bot moves along the line 1-3-5 (array along y) or 2-3-4 (array along x). At each
    position every coil whose current would help is switched on at the drive current with the polarity that
    pushes the bot forward; the force is then solved again with all of them on (so core saturation counts).

Run:
    python plus_field.py                     uses the defaults below
    python plus_field.py my_config.json      any keys from DEFAULTS, others keep their default
    add --no-show to only save plus_field.png, plus_field_path.png and plus_field_results.json
The website uses the same model and the same JSON keys: "Copy config" there gives a file this script reads.
"""
import json
import sys

import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * np.pi
RHO_CU = 1.72e-8          # copper resistivity at 20 C [ohm m]
MS = 1.5 / MU0            # iron saturation magnetisation [A/m]

# All lengths in mm, currents in A, Br in T (converted to SI inside).
DEFAULTS = {
    "body_w": 50.0,        # square coil body width [mm]
    "body_h": 20.0,        # overall coil body height including flanges [mm]
    "flange": 2.0,         # flange thickness, top and bottom [mm]
    "bore_d": 10.0,        # centre post / bore diameter = winding inner diameter [mm]
    "wire_d": 0.80,        # bare copper diameter [mm]
    "enamel": 0.05,        # enamel build added to the diameter [mm]
    "turns": 350,          # turns per coil
    "pitch": 100.0,        # centre-to-centre distance [mm]
    "currents": [0.0, 0.0, 2.0, 0.0, 0.0],   # coil 1..5 current [A], sign = direction (+ = field up)
    "core": True,          # soft-iron core in every bore
    "core_d": 10.0,        # core diameter [mm]
    "core_len": 20.0,      # core length [mm] (top flush with the body top)
    "core_mu_r": 1000.0,   # relative permeability
    "plane_gap": 3.5,      # map plane height above the body top [mm]
    "section": "column",   # "row" = x-z section through 2-3-4, "column" = y-z section through 1-3-5
    "map_half": 150.0,     # half width of the map [mm]
    "map_n": 121,          # map points per side
    "n_r": 6,              # loops across the winding radius
    "n_z": 6,              # loops along the winding height
    # --- bot magnets ---
    "bot": True,           # include the bot
    "bot_axis": "y",       # array runs along y (moves on the 1-3-5 line) or x (2-3-4 line)
    "bot_x": 0.0,          # bot centre [mm]
    "bot_y": 50.0,
    "mag_gap": 7.0,        # air gap from the coil body top to the magnet bottom faces [mm]
    "mag_n": 4,            # number of blocks in the row
    "mag_len": 25.0,       # block length along the array [mm]
    "mag_wid": 25.0,       # block width across the array [mm]
    "mag_thk": 10.0,       # block thickness [mm]
    "mag_space": 0.0,      # gap between neighbouring blocks [mm]
    "mag_br": 0.39,        # remanence [T]: ferrite Y30 about 0.38-0.40, N42 about 1.3
    "mag_pattern": "halbach_down",   # halbach_down, halbach_up, alternating, all_down, custom
    "mag_dirs": ["down", "back", "up", "fwd"],   # used when mag_pattern = custom: up, down, fwd, back
    "drive_current": 3.0,  # current used for the path study [A]
    "path_step": 4.0,      # path study step [mm]
    "mag_cells": [4, 4, 2],  # dipoles per block along, across, through (force accuracy vs speed)
    # --- steel plate under the coils ---
    "plate": True,         # steel plate under the coil bodies
    "plate_t": 0.5,        # plate thickness [mm]
    "plate_mu_r": 500.0,   # relative permeability of the plate (mild steel sheet roughly 200-2000)
    "plate_gap": 0.0,      # gap between the coil body bottom and the plate top [mm]
    "plate_saturation": True,  # cut the plate's image strength where the thin plate would saturate
    "plate_bsat": 1.5,     # plate saturation flux density [T]
    # --- motion ---
    "moved_mass": 2.0,     # bot + payload [kg]
    "mu_roll": 0.05,       # rolling friction coefficient
}

PATTERNS = {               # directions from the start of the array (the end toward coil 1, or coil 2) onward
    "halbach_down": ["down", "back", "up", "fwd"],   # strong side down, toward the coils (checked numerically)
    "halbach_up": ["down", "fwd", "up", "back"],
    "alternating": ["down", "up", "down", "up"],
    "all_down": ["down", "down", "down", "down"],
}


# ---------------------------------------------------------------------------
# Field sources
# ---------------------------------------------------------------------------
def loop_b(rho, z, a, current):
    """(Br, Bz) [T] of a circular loop of radius a [m] at z = 0, at cylindrical (rho, z) [m]."""
    rho, z = np.broadcast_arrays(np.abs(np.asarray(rho, float)), np.asarray(z, float))
    near = rho < 1e-7
    rs = np.where(near, 1.0, rho)
    al, be = rs / a, z / a
    q = (1 + al) ** 2 + be ** 2
    k2 = np.clip(4 * al / q, 0, 1 - 1e-15)
    kk, ee = ellipk(k2), ellipe(k2)
    d2 = np.maximum(q - 4 * al, 1e-24)
    pref = MU0 * current / (2 * np.pi * a * np.sqrt(q))
    bz = pref * (kk + (1 - al ** 2 - be ** 2) / d2 * ee)
    br = pref * (z / rs) * (-kk + (1 + al ** 2 + be ** 2) / d2 * ee)
    den = a ** 2 + z ** 2
    bz_ax = MU0 * current * a ** 2 / (2 * den ** 1.5)
    return np.where(near, 0.0, br), np.where(near, bz_ax, bz)


def cuboid_bz_mag(x, y, z, a, b, c, j):
    """B [T] (outside the block) of a cuboid with half sizes a, b, c along x, y, z, centred at the origin,
    magnetised along +z with polarisation j = mu0*M [T]. Closed form from the magnetic surface charges."""
    bx = np.zeros(np.broadcast(x, y, z).shape); by = np.zeros_like(bx); bz = np.zeros_like(bx)
    for n, xn in enumerate((-a, a)):
        for m, ym in enumerate((-b, b)):
            for k, zk in enumerate((-c, c)):
                s = (-1) ** (n + m + k)
                X, Y, Z = x - xn, y - ym, z - zk
                R = np.sqrt(X * X + Y * Y + Z * Z)
                bz -= s * np.arctan2(X * Y, Z * R)
                bx += s * np.log(np.maximum(Y + R, 1e-300))
                by += s * np.log(np.maximum(X + R, 1e-300))
    f = j / (4 * np.pi)
    return f * bx, f * by, f * bz


def cuboid_b(x, y, z, centre, half, jvec):
    """B [T] of a block at centre (3) with half sizes (3) and polarisation vector jvec [T] (any direction)."""
    X, Y, Z = x - centre[0], y - centre[1], z - centre[2]
    hx, hy, hz = half
    bx = np.zeros(np.broadcast(X, Y, Z).shape); by = np.zeros_like(bx); bz = np.zeros_like(bx)
    if jvec[2]:
        u, v, w = cuboid_bz_mag(X, Y, Z, hx, hy, hz, jvec[2]); bx += u; by += v; bz += w
    if jvec[0]:        # cyclic relabel (y, z, x) -> (x', y', z'): magnetisation along x becomes z'
        u, v, w = cuboid_bz_mag(Y, Z, X, hy, hz, hx, jvec[0]); by += u; bz += v; bx += w
    if jvec[1]:        # (z, x, y) -> (x', y', z')
        u, v, w = cuboid_bz_mag(Z, X, Y, hz, hx, hy, jvec[1]); bz += u; bx += v; by += w
    return bx, by, bz


# ---------------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------------
def self_checks():
    worst = 0.0
    for rho, z, a in [(0.005, 0.010, 0.02), (0.03, 0.015, 0.02), (0.019, 0.003, 0.02), (0.1, 0.01, 0.015)]:
        n = 4000
        ph = (np.arange(n) + 0.5) * 2 * np.pi / n
        dph = 2 * np.pi / n
        sx, sy = a * np.cos(ph), a * np.sin(ph)
        dlx, dly = -a * np.sin(ph) * dph, a * np.cos(ph) * dph
        rx, ry, rz = rho - sx, -sy, z
        r3 = (rx ** 2 + ry ** 2 + rz ** 2) ** 1.5
        br_n = MU0 / (4 * np.pi) * np.sum(dly * rz / r3)
        bz_n = MU0 / (4 * np.pi) * np.sum((dlx * ry - dly * rx) / r3)
        br, bz = loop_b(rho, z, a, 1.0)
        s = max(abs(br_n), abs(bz_n))
        worst = max(worst, abs(br - br_n) / s, abs(bz - bz_n) / s)
    print(f"[{'PASS' if worst < 1e-6 else 'FAIL'}] coil loop formula vs Biot-Savart, worst relative error {worst:.1e}")
    if worst >= 1e-6:
        raise RuntimeError("loop formula check failed")

    half = (0.0125, 0.010, 0.005)
    pts = np.array([[0.003, 0.004, -0.012], [0.03, -0.01, 0.002], [-0.02, 0.015, 0.02], [0.001, 0.0, -0.006]])
    for jvec in ((0, 0, 0.39), (0.39, 0, 0), (0, -0.39, 0)):
        try:
            import magpylib as magpy
            mine = np.array(cuboid_b(pts[:, 0], pts[:, 1], pts[:, 2], (0, 0, 0), half, jvec)).T
            ref = magpy.magnet.Cuboid(polarization=jvec, dimension=[2 * h for h in half]).getB(pts)
            name, tol = "magpylib", 1e-6
        except ImportError:   # far-field dipole check instead
            far = np.array([[0.3, 0.2, -0.25]])
            mine = np.array(cuboid_b(far[:, 0], far[:, 1], far[:, 2], (0, 0, 0), half, jvec)).T
            m = np.array(jvec) / MU0 * 8 * np.prod(half)
            r = far[0]; rn = np.linalg.norm(r)
            ref = MU0 / (4 * np.pi) * (3 * r * np.dot(m, r) / rn ** 5 - m / rn ** 3)[None, :]
            name, tol = "far-field dipole", 2e-2
        err = np.max(np.abs(mine - ref)) / np.max(np.abs(ref))
        ok = err < tol
        print(f"[{'PASS' if ok else 'FAIL'}] block magnet field (J along {'xyz'[np.nonzero(jvec)[0][0]]}) vs {name}: {err:.1e}")
        if not ok:
            raise RuntimeError("cuboid field check failed")


# ---------------------------------------------------------------------------
# Platform
# ---------------------------------------------------------------------------
class Platform:
    def __init__(self, cfg):
        c = {**DEFAULTS, **cfg}
        self.cfg = c
        mm = 1e-3
        self.pitch = c["pitch"] * mm
        P = self.pitch
        self.centres = np.array([(0, P), (-P, 0), (0, 0), (P, 0), (0, -P)], float)
        self.currents = np.asarray(c["currents"], float)
        if self.currents.size != 5:
            raise ValueError("currents needs 5 values (coils 1..5)")

        # winding
        self.body_w, self.body_h, self.flange = c["body_w"] * mm, c["body_h"] * mm, c["flange"] * mm
        self.win_h = self.body_h - 2 * self.flange
        if self.win_h <= 0:
            raise ValueError("body height must be larger than two flanges")
        self.r_in = 0.5 * c["bore_d"] * mm
        wp = (c["wire_d"] + c["enamel"]) * mm
        self.n = float(c["turns"])
        self.r_out = self.r_in + self.n * wp ** 2 / self.win_h
        self.fits = self.r_out <= 0.5 * self.body_w
        self.z_top = 0.5 * self.win_h + self.flange          # body top, z = 0 is the winding mid-plane
        a_cu = np.pi * (c["wire_d"] * mm) ** 2 / 4
        self.wire_len = self.n * np.pi * (self.r_in + self.r_out)
        self.r20 = RHO_CU * self.wire_len / a_cu
        self.l_wheeler = self._wheeler()

        # steel plate: mirror plane at its top face, image strength R
        self.has_plate = bool(c["plate"])
        self.z_plate = -0.5 * self.body_h - c["plate_gap"] * mm
        self.plate_R = self.plate_R_lin = 0.0
        if self.has_plate:
            mu, t, k = c["plate_mu_r"], c["plate_t"] * mm, 1.0 / max(self.r_out, 1e-4)
            self.plate_R_lin = (mu ** 2 - 1) * np.sinh(k * t) / ((mu ** 2 + 1) * np.sinh(k * t) + 2 * mu * np.cosh(k * t))

        nr, nz = int(c["n_r"]), int(c["n_z"])
        dr, dz = (self.r_out - self.r_in) / nr, self.win_h / nz
        rr = self.r_in + dr * (np.arange(nr) + 0.5)
        zz = -0.5 * self.win_h + dz * (np.arange(nz) + 0.5)
        self.loop_r, self.loop_z = [g.ravel() for g in np.meshgrid(rr, zz, indexing="ij")]
        self.turns_per_loop = self.n / self.loop_r.size

        # cores
        self.has_core = bool(c["core"])
        self.core_z = np.zeros(0)
        if self.has_core:
            self.core_r = 0.5 * c["core_d"] * mm
            L = min(c["core_len"] * mm, self.body_h)
            nd = max(1, int(round(L / 1e-3)))
            self.dz_core = L / nd
            self.core_z = self.z_top - L + self.dz_core * (np.arange(nd) + 0.5)
            self.chi = c["core_mu_r"] - 1.0
            self._core_matrix()
            # coil field on every core disc per 1 A in each coil: real coils, and their plate images per unit R
            self.bc_real, self.bc_img = np.zeros((5, 5 * nd)), np.zeros((5, 5 * nd))
            for cc in range(5):
                xs, ys = np.full(nd, self.centres[cc, 0]), np.full(nd, self.centres[cc, 1])
                for j in range(5):
                    self.plate_R = 0.0
                    self.bc_real[j, cc * nd:(cc + 1) * nd] = self.coil_field(j, xs, ys, self.core_z, 1.0)[2]
                    if self.has_plate:
                        self.plate_R = 1.0
                        self.bc_img[j, cc * nd:(cc + 1) * nd] = self.coil_field(j, xs, ys, self.core_z, 1.0)[2] - self.bc_real[j, cc * nd:(cc + 1) * nd]
        self._set_plate_R(self.plate_R_lin)
        self.plate_sat_note = ""
        if self.has_plate and c["plate_saturation"]:
            self._saturate_plate()

        # bot
        self.has_bot = bool(c["bot"])
        self.bot_pos = None
        if self.has_bot:
            self._setup_bot()
            self.bot_pos = np.array([c["bot_x"], c["bot_y"]]) * mm
        self.m_core = self.solve_cores(self.currents, self.bot_pos)

    def _wheeler(self):
        inch = 0.0254
        a = 0.5 * (self.r_in + self.r_out) / inch
        b, cdep = self.win_h / inch, (self.r_out - self.r_in) / inch
        return 0.8 * (a * self.n) ** 2 / (6 * a + 9 * b + 10 * cdep) * 1e-6

    # --- coils and cores ---
    def coil_field(self, j, x, y, z, current):
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        dx, dy = x - self.centres[j, 0], y - self.centres[j, 1]
        rho = np.hypot(dx, dy)
        cos_t = np.where(rho > 1e-12, dx / np.maximum(rho, 1e-12), 0)
        sin_t = np.where(rho > 1e-12, dy / np.maximum(rho, 1e-12), 0)
        bx = np.zeros_like(rho); by = np.zeros_like(rho); bz = np.zeros_like(rho)
        i_loop = current * self.turns_per_loop
        for a, zl in zip(self.loop_r, self.loop_z):
            br, bzz = loop_b(rho, z - zl, a, i_loop)
            if self.has_plate:          # image loop below the plate face, same current sense
                br2, bz2 = loop_b(rho, z - (2 * self.z_plate - zl), a, self.plate_R * i_loop)
                br, bzz = br + br2, bzz + bz2
            bx += br * cos_t; by += br * sin_t; bz += bzz
        return bx, by, bz

    def disc_field(self, m, l, x, y, z, mag):
        """Field of disc l of core m carrying magnetisation mag [A/m]."""
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        dx, dy = x - self.centres[m, 0], y - self.centres[m, 1]
        rho = np.hypot(dx, dy)
        cos_t = np.where(rho > 1e-12, dx / np.maximum(rho, 1e-12), 0)
        sin_t = np.where(rho > 1e-12, dy / np.maximum(rho, 1e-12), 0)
        br, bz = loop_b(rho, z - self.core_z[l], self.core_r, mag * self.dz_core)
        if self.has_plate:
            br2, bz2 = loop_b(rho, z - (2 * self.z_plate - self.core_z[l]), self.core_r, self.plate_R * mag * self.dz_core)
            br, bz = br + br2, bz + bz2
        return br * cos_t, br * sin_t, bz

    def _core_matrix(self):
        """G[(c,k),(m,l)] = Bz at disc k on core c's axis from disc l of core m carrying M = 1 A/m."""
        nd = self.core_z.size
        G, Gi = np.zeros((5 * nd, 5 * nd)), np.zeros((5 * nd, 5 * nd))
        for c in range(5):
            for m in range(5):
                d = np.hypot(*(self.centres[c] - self.centres[m]))
                for k in range(nd):
                    G[c * nd + k, m * nd:(m + 1) * nd] = loop_b(d, self.core_z[k] - self.core_z, self.core_r, self.dz_core)[1]
                    if self.has_plate:
                        Gi[c * nd + k, m * nd:(m + 1) * nd] = loop_b(d, self.core_z[k] - (2 * self.z_plate - self.core_z), self.core_r, self.dz_core)[1]
        self.G_real, self.G_img = G, Gi

    def _set_plate_R(self, R):
        """Image strength of the plate; rebuilds the core matrices that depend on it."""
        self.plate_R = R if self.has_plate else 0.0
        if self.has_core:
            self.G = self.G_real + self.plate_R * self.G_img
            self.A_lin = np.diag(np.full(self.G.shape[0], 1 + self.chi)) - self.chi * self.G / MU0
            self.bc_unit = self.bc_real + self.plate_R * self.bc_img

    def _saturate_plate(self):
        """A thin plate saturates near the cores. Reduce the image strength until the estimated plate flux density
        at the reference current (the drive current, or the largest entered current, in one coil) is at most plate_bsat.
        One R is then used for every state of this run: a conservative, first-order correction."""
        c = self.cfg
        i_ref = max(abs(c["drive_current"]) if c["bot"] else 0.0, float(np.max(np.abs(self.currents))), 1e-6)
        cur = np.zeros(5); cur[2] = i_ref
        r = self.plate_R_lin
        for _ in range(12):
            self._set_plate_R(r)
            b = self.plate_flux_density(cur, self.solve_cores(cur))[2]
            target = self.plate_R_lin * min(1.0, c["plate_bsat"] / max(b, 1e-12)) if b > c["plate_bsat"] else self.plate_R_lin
            if b <= c["plate_bsat"] * 1.01 and r >= target - 1e-3:
                break
            r = 0.5 * r + 0.5 * min(target, r * c["plate_bsat"] / b)
        self._set_plate_R(r)
        self.plate_b_ref, self.plate_i_ref = b, i_ref
        if r < self.plate_R_lin - 1e-3:
            self.plate_sat_note = (f"plate saturates at {i_ref:.1f} A: image strength cut from {self.plate_R_lin:.2f} to {r:.2f}")

    def solve_cores(self, currents, bot_pos=None, b_mag_axis=None):
        """Magnetisation [A/m] of every core disc (shape 5 x n_disc), all cores solved together."""
        if not self.has_core:
            return None
        b_ext = np.asarray(currents, float) @ self.bc_unit
        if b_mag_axis is None and bot_pos is not None and self.has_bot:
            b_mag_axis = self.magnet_axis_field(bot_pos)
        if b_mag_axis is not None:
            b_ext = b_ext + b_mag_axis
        m = np.linalg.solve(self.A_lin, self.chi * b_ext / MU0)
        h = (b_ext + self.G @ m) / MU0 - m
        if np.max(self.chi * np.abs(h) / MS) > 0.05:   # tanh(x)/x differs from 1 by > 0.1 %: iterate for saturation
            chi_eff = np.full(b_ext.size, self.chi)
            for _ in range(80):
                chi_sat = np.where(np.abs(h) > 1e-6, MS * np.tanh(self.chi * h / MS) / np.where(h == 0, 1, h), self.chi)
                new = 0.5 * chi_eff + 0.5 * chi_sat
                done = np.max(np.abs(new - chi_eff) / chi_eff) < 1e-7
                chi_eff = new
                A = np.diag(1 + chi_eff) - chi_eff[:, None] * self.G / MU0
                m = np.linalg.solve(A, chi_eff * b_ext / MU0)
                h = (b_ext + self.G @ m) / MU0 - m
                if done:
                    break
        return m.reshape(5, -1)

    # --- bot magnets ---
    def _setup_bot(self):
        c, mm = self.cfg, 1e-3
        n = int(c["mag_n"])
        dirs = list(c["mag_dirs"]) if c["mag_pattern"] == "custom" else [PATTERNS[c["mag_pattern"]][k % 4] for k in range(n)]
        if len(dirs) < n:
            raise ValueError("mag_dirs needs one direction per block")
        L, W, T, S = c["mag_len"] * mm, c["mag_wid"] * mm, c["mag_thk"] * mm, c["mag_space"] * mm
        along_y = c["bot_axis"] == "y"
        # "fwd" points from the start of the row toward the far end; the row starts at +y (coil 1) or at -x (coil 2)
        fwd = np.array([0.0, -1.0, 0.0]) if along_y else np.array([1.0, 0.0, 0.0])
        unit = {"up": np.array([0, 0, 1.0]), "down": np.array([0, 0, -1.0]), "fwd": fwd, "back": -fwd}
        z_c = self.z_top + c["mag_gap"] * mm + 0.5 * T
        self.mag_half = np.array([W / 2, L / 2, T / 2]) if along_y else np.array([L / 2, W / 2, T / 2])
        self.mag_off, self.mag_j, self.mag_dirs = [], [], dirs[:n]
        for k in range(n):
            off = fwd * (k - (n - 1) / 2) * (L + S)      # first block at the start of the row
            self.mag_off.append(np.array([off[0], off[1], z_c]))
            self.mag_j.append(unit[dirs[k]] * c["mag_br"])
        self.mag_off, self.mag_j = np.array(self.mag_off), np.array(self.mag_j)
        na, nc, nt = c["mag_cells"]
        counts = (nc, na, nt) if along_y else (na, nc, nt)
        g = [self.mag_half[i] * (2 * (np.arange(nn) + 0.5) / nn - 1) for i, nn in enumerate(counts)]
        cx, cy, cz = [v.ravel() for v in np.meshgrid(*g, indexing="ij")]
        self.cloud = np.stack([cx, cy, cz], axis=1)
        self.cell_v = 8 * np.prod(self.mag_half) / self.cloud.shape[0]
        self.bot_mass_kg = 4900.0 * 8 * np.prod(self.mag_half) * n   # ferrite ~4.9 g/cm3

    def magnet_field(self, x, y, z, bot_pos, real=True, image=True):
        """Field of the bot blocks (real=True) and of their images in the plate (image=True)."""
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        bx = np.zeros(x.shape); by = np.zeros_like(bx); bz = np.zeros_like(bx)
        for off, j in zip(self.mag_off, self.mag_j):
            if real:
                u, v, w = cuboid_b(x, y, z, (bot_pos[0] + off[0], bot_pos[1] + off[1], off[2]), self.mag_half, j)
                bx += u; by += v; bz += w
            if image and self.has_plate:  # mirror image: z mirrored, horizontal magnetisation reversed
                ji = self.plate_R * np.array([-j[0], -j[1], j[2]])
                u, v, w = cuboid_b(x, y, z, (bot_pos[0] + off[0], bot_pos[1] + off[1], 2 * self.z_plate - off[2]), self.mag_half, ji)
                bx += u; by += v; bz += w
        return bx, by, bz

    def magnet_axis_field(self, bot_pos):
        if not self.has_core:
            return None
        nd = self.core_z.size
        out = np.zeros(5 * nd)
        for cc in range(5):
            out[cc * nd:(cc + 1) * nd] = self.magnet_field(np.full(nd, self.centres[cc, 0]), np.full(nd, self.centres[cc, 1]),
                                                           self.core_z, bot_pos)[2]
        return out

    def inside_magnet(self, x, y, z, bot_pos, margin=0.5e-3):
        inside = np.zeros(np.broadcast(x, y, z).shape, bool)
        for off in self.mag_off:
            inside |= ((np.abs(x - bot_pos[0] - off[0]) < self.mag_half[0] + margin) &
                       (np.abs(y - bot_pos[1] - off[1]) < self.mag_half[1] + margin) &
                       (np.abs(z - off[2]) < self.mag_half[2] + margin))
        return inside

    def bot_unit_data(self, bot_pos, d=0.25e-3):
        """Force on the bot [N] per 1 A in each coil (no cores), per unit magnetisation of each core disc,
        and the magnets' axial field on the cores. Everything is linear, so any currents can be combined."""
        pts, mom = [], []
        for off, j in zip(self.mag_off, self.mag_j):
            p = self.cloud + np.array([bot_pos[0] + off[0], bot_pos[1] + off[1], off[2]])
            pts.append(p); mom.append(np.tile(j / MU0 * self.cell_v, (p.shape[0], 1)))
        pts, mom = np.vstack(pts), np.vstack(mom)
        shifts = [np.array(v) for v in ((d, 0, 0), (0, d, 0), (0, 0, d))]

        def force_from(fn):
            f = np.zeros(3)
            for ax, s in enumerate(shifts):
                bp = np.array(fn(*(pts + s).T)).T
                bm = np.array(fn(*(pts - s).T)).T
                f[ax] = np.sum(mom * (bp - bm)) / (2 * d)
            return f

        f_coil = np.array([force_from(lambda x, y, z, j=j: self.coil_field(j, x, y, z, 1.0)) for j in range(5)])
        f_img = force_from(lambda x, y, z: self.magnet_field(x, y, z, bot_pos, real=False)) if self.has_plate else np.zeros(3)
        f_disc, b_axis = None, None
        if self.has_core:
            nd = self.core_z.size
            f_disc = np.array([force_from(lambda x, y, z, m=m, l=l: self.disc_field(m, l, x, y, z, 1.0))
                               for m in range(5) for l in range(nd)])
            b_axis = self.magnet_axis_field(bot_pos)
        return {"f_coil": f_coil, "f_disc": f_disc, "b_axis": b_axis, "f_img": f_img}

    def bot_force(self, unit, currents):
        """(force [N] (3), core magnetisation) for coil currents, from bot_unit_data()."""
        currents = np.asarray(currents, float)
        f = currents @ unit["f_coil"] + unit["f_img"]
        mc = None
        if self.has_core:
            mc = self.solve_cores(currents, b_mag_axis=unit["b_axis"])
            f = f + mc.ravel() @ unit["f_disc"]
        return f, mc

    def path_study(self, i_drive=None, step=None):
        """Bot moved from coil 1 to coil 5 (or 2 to 4). Returns positions and forces along the path."""
        c = self.cfg
        i_drive = c["drive_current"] if i_drive is None else i_drive
        step = (c["path_step"] if step is None else step) * 1e-3
        along_y = c["bot_axis"] == "y"
        fwd = np.array([0, -1.0]) if along_y else np.array([1.0, 0])
        start = np.array([0, self.pitch]) if along_y else np.array([-self.pitch, 0])
        s = np.arange(0.0, 2 * self.pitch + 1e-9, step)
        res = {k: [] for k in ("s", "f_fwd", "f_side", "f_down", "cog_fwd", "cog_down", "coils", "power", "f_fwd_best1")}
        for si in s:
            pos = start + fwd * si
            u = self.bot_unit_data(pos)
            f0, _ = self.bot_force(u, np.zeros(5))
            gains = []
            for j in range(5):
                cur = np.zeros(5); cur[j] = i_drive
                fj, _ = self.bot_force(u, cur)
                gains.append(np.dot((fj - f0)[:2], fwd))
            gains = np.array(gains)
            use = np.abs(gains) > 0.02 * np.max(np.abs(gains))
            cur = np.where(use, np.sign(gains) * i_drive, 0.0)
            f, _ = self.bot_force(u, cur)
            res["s"].append(si); res["f_fwd"].append(np.dot(f[:2], fwd)); res["f_side"].append(fwd[0] * f[1] - fwd[1] * f[0])
            res["f_down"].append(-f[2]); res["cog_fwd"].append(np.dot(f0[:2], fwd)); res["cog_down"].append(-f0[2])
            res["coils"].append(cur.tolist()); res["power"].append(float(np.sum(cur ** 2) * self.r20))
            j_best = int(np.argmax(np.abs(gains)))       # best single coil, for comparison
            cur1 = np.zeros(5); cur1[j_best] = np.sign(gains[j_best]) * i_drive
            res["f_fwd_best1"].append(np.dot(self.bot_force(u, cur1)[0][:2], fwd))
        return {k: np.array(v) for k, v in res.items()}

    def plate_flux_density(self, currents=None, m_core=None, bot_pos=None, n_rho=8, n_phi=12):
        """Estimated flux density [T] in the plate around each coil: the flux entering the plate inside radius r
        spreads out radially through the plate cross-section 2 pi r t. Checked at the core edge and at r_out;
        the larger value is returned. Above about 1.5 T the plate saturates and the image model overstates it."""
        if not self.has_plate:
            return np.zeros(5)
        currents = self.currents if currents is None else currents
        z = self.z_plate + 1e-4
        t = self.cfg["plate_t"] * 1e-3
        ph = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
        radii = [self.core_r, self.r_out] if self.has_core else [self.r_in, self.r_out]
        out = np.zeros(5)
        for i in range(5):
            flux, r_prev, best = 0.0, 0.0, 0.0
            for rad in radii:
                rr = r_prev + (rad - r_prev) * (np.arange(n_rho) + 0.5) / n_rho
                R, PH = np.meshgrid(rr, ph, indexing="ij")
                bz = self.field(self.centres[i, 0] + R * np.cos(PH), self.centres[i, 1] + R * np.sin(PH), np.full_like(R, z),
                                currents, m_core, bot_pos)[2]
                flux += np.sum(bz * R) * ((rad - r_prev) / n_rho) * (2 * np.pi / n_phi)
                best = max(best, abs(flux) / (2 * np.pi * rad * t))
                r_prev = rad
            out[i] = best
        return out

    def motion(self, path, dt=1e-3, t_max=10.0):
        """Bot released at rest at the start coil, pushed by the path force with all helpful coils on.
        m a = F_fwd - mu (m g + F_down) while moving; it stays put while |F_fwd| is below the friction limit."""
        m, mu, g = self.cfg["moved_mass"], self.cfg["mu_roll"], 9.81
        s_end = path["s"][-1]
        t, s, v, ts, ss, vs = 0.0, 0.0, 0.0, [0.0], [0.0], [0.0]
        stalled = False
        while t < t_max and s < s_end:
            f = np.interp(s, path["s"], path["f_fwd"])
            fric = mu * max(m * g + np.interp(s, path["s"], path["f_down"]), 0.0)
            if v <= 1e-9 and f <= fric:
                stalled = True
                break
            a = (f - fric * np.sign(v if v > 1e-9 else 1.0)) / m
            v = max(v + a * dt, 0.0)
            s += v * dt; t += dt
            ts.append(t); ss.append(min(s, s_end)); vs.append(v)
        return {"t": np.array(ts), "s": np.array(ss), "v": np.array(vs), "stalled": stalled, "reached": s >= s_end}

    def field(self, x, y, z, currents=None, m_core=None, bot_pos=None):
        """Total (Bx, By, Bz) [T] at points from coils, cores and (if bot_pos) the bot magnets."""
        currents = self.currents if currents is None else currents
        x, y, z = (np.asarray(v, float) for v in np.broadcast_arrays(x, y, z))
        bx = np.zeros_like(x); by = np.zeros_like(x); bz = np.zeros_like(x)
        for j in range(5):
            if currents[j] != 0:
                fx, fy, fz = self.coil_field(j, x, y, z, currents[j])
                bx += fx; by += fy; bz += fz
        if m_core is not None:
            for m in range(5):
                for l in range(self.core_z.size):
                    if m_core[m, l] != 0:
                        fx, fy, fz = self.disc_field(m, l, x, y, z, m_core[m, l])
                        bx += fx; by += fy; bz += fz
        if bot_pos is not None and self.has_bot:
            fx, fy, fz = self.magnet_field(x, y, z, bot_pos)
            bx += fx; by += fy; bz += fz
        return bx, by, bz

    def flux_through(self, i, currents, m_core, n_rho=8, n_phi=12):
        """Flux linkage [Wb-turns] of coil i from coils and cores (not the bot). Mutual terms only."""
        total = 0.0
        ph = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
        for a, zl in zip(self.loop_r, self.loop_z):
            edges = [0.0, a]
            if self.has_core and self.core_r < a:
                edges = [0.0, self.core_r, a]
            for r0, r1 in zip(edges[:-1], edges[1:]):
                rr = r0 + (r1 - r0) * (np.arange(n_rho) + 0.5) / n_rho
                R, PH = np.meshgrid(rr, ph, indexing="ij")
                x = self.centres[i, 0] + R * np.cos(PH)
                y = self.centres[i, 1] + R * np.sin(PH)
                bz = self.field(x, y, np.full_like(x, zl), currents, m_core)[2]
                total += np.sum(bz * R) * ((r1 - r0) / n_rho) * (2 * np.pi / n_phi) * self.turns_per_loop
        return total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cfg = json.load(open(args[0])) if args else {}
    self_checks()
    p = Platform(cfg)
    c = p.cfg
    print(f"\nCoil: body {c['body_w']:.0f} x {c['body_w']:.0f} x {c['body_h']:.0f} mm, {p.n:.0f} turns of {c['wire_d']:.2f} mm wire")
    print(f"  winding r_in {p.r_in*1e3:.1f} mm, r_out {p.r_out*1e3:.1f} mm (from square-stack fill), "
          f"window {p.win_h*1e3:.1f} mm, wire {p.wire_len:.1f} m, R20 {p.r20:.3f} ohm, L (Wheeler, air) {p.l_wheeler*1e3:.3f} mH")
    if not p.fits:
        print(f"  WARNING: r_out {p.r_out*1e3:.1f} mm is larger than half the body width ({p.body_w*500:.1f} mm): "
              "these turns do not fit. Raise body_h or body_w, or use thinner wire.")
    if p.has_core:
        print(f"  core {c['core_d']:.1f} x {min(c['core_len'], c['body_h']):.1f} mm, mu_r {c['core_mu_r']:.0f}, top flush with the body top")
    if p.has_plate:
        print(f"  steel plate {c['plate_t']:.2f} mm, mu_r {c['plate_mu_r']:.0f}, {c['plate_gap']:.1f} mm under the coil bodies: "
              f"image strength R = {p.plate_R:.3f} (linear {p.plate_R_lin:.3f}; 1 = ideal iron)" + (f"; {p.plate_sat_note}" if p.plate_sat_note else ""))
    bot = p.bot_pos
    if p.has_bot:
        print(f"Bot: {c['mag_n']} blocks {c['mag_len']:.0f} x {c['mag_wid']:.0f} x {c['mag_thk']:.0f} mm, Br {c['mag_br']:.2f} T, "
              f"{c['mag_pattern']} {p.mag_dirs}, along {c['bot_axis']}, {c['mag_gap']:.1f} mm above the body top, "
              f"magnet mass {p.bot_mass_kg*1e3:.0f} g (ferrite density)")

    m_core = p.m_core
    z_plane = p.z_top + c["plane_gap"] * 1e-3
    cx, cy = p.centres[:, 0], p.centres[:, 1]
    bz_plane = p.field(cx, cy, np.full(5, z_plane), m_core=m_core, bot_pos=bot)[2]
    bz_top = p.field(cx, cy, np.full(5, p.z_top), m_core=m_core, bot_pos=bot)[2]
    print(f"\nField at each coil centre (plane = {c['plane_gap']:.1f} mm above the body top, bot included):")
    print(f"{'coil':>4s} {'I [A]':>6s} {'P [W]':>6s} {'Bz plane [mT]':>14s} {'Bz body top [mT]':>17s} {'core B [T]':>10s}")
    for i in range(5):
        cb = float(np.max(np.abs(m_core[i]))) * MU0 if m_core is not None else 0.0
        print(f"{i+1:4d} {p.currents[i]:6.2f} {p.currents[i]**2*p.r20:6.2f} {bz_plane[i]*1e3:14.3f} {bz_top[i]*1e3:17.3f} {cb:10.3f}")

    f = f0 = None
    if p.has_bot:
        u = p.bot_unit_data(bot)
        f, _ = p.bot_force(u, p.currents)
        f0, _ = p.bot_force(u, np.zeros(5))
        print(f"\nForce on the bot at ({c['bot_x']:.0f}, {c['bot_y']:.0f}) mm with the currents above: "
              f"Fx {f[0]:+.3f} N, Fy {f[1]:+.3f} N, Fz {f[2]:+.3f} N  (cogging at 0 A: Fx {f0[0]:+.3f}, Fy {f0[1]:+.3f}, Fz {f0[2]:+.3f})")

    coup = np.zeros((5, 5)); mut = np.zeros((5, 5))
    for j in range(5):
        cur = np.zeros(5); cur[j] = 1.0
        mc = p.solve_cores(cur)
        coup[:, j] = p.field(cx, cy, np.full(5, z_plane), cur, mc)[2]
        for i in range(5):
            mut[i, j] = p.flux_through(i, cur, mc) if i != j else np.nan
    print("\nCoupling without the bot: Bz [mT] at the centre of coil i (rows), on the plane, per 1 A in coil j (columns)")
    print("      " + "".join(f"{'j='+str(j+1):>10s}" for j in range(5)))
    for i in range(5):
        print(f"i={i+1:<3d} " + "".join(f"{coup[i,j]*1e3:10.4f}" for j in range(5)))
    print("\nMutual inductance M_ij [uH] between coils (cores included; the diagonal is not computed)")
    for i in range(5):
        print(f"i={i+1:<3d} " + "".join(f"{'-':>10s}" if i == j else f"{mut[i,j]*1e6:10.3f}" for j in range(5)))
    print(f"Neighbour 2-3: M = {mut[1,2]*1e6:.2f} uH, k = M / L_air = {mut[1,2]/p.l_wheeler:.4f} "
          f"(L_air = Wheeler {p.l_wheeler*1e3:.3f} mH; the iron raises L, so the true k is smaller)")

    path = None
    if p.has_bot:
        print(f"\nPath study: bot moved from coil {'1 to 5' if c['bot_axis']=='y' else '2 to 4'}, drive {c['drive_current']:.1f} A per coil ...")
        path = p.path_study()
        print(f"  forward force: min {path['f_fwd'].min():.3f} N at {path['s'][np.argmin(path['f_fwd'])]*1e3:.0f} mm, "
              f"mean {path['f_fwd'].mean():.3f} N, max {path['f_fwd'].max():.3f} N")
        print(f"  cogging (0 A) forward force: {path['cog_fwd'].min():+.3f} to {path['cog_fwd'].max():+.3f} N")
        print(f"  downward pull: {path['f_down'].min():.2f} to {path['f_down'].max():.2f} N   "
              f"(magnet weight {p.bot_mass_kg*9.81:.2f} N)")
        print(f"  share of the path at or above the 1.98 N rolling target: {np.mean(path['f_fwd'] >= 1.98)*100:.0f} %; "
              f"above zero: {np.mean(path['f_fwd'] > 0)*100:.0f} %")
        print(f"  power: {path['power'].min():.1f} to {path['power'].max():.1f} W")
        mo = p.motion(path)
        if mo["reached"]:
            print(f"  motion ({c['moved_mass']:.1f} kg, rolling {c['mu_roll']:.2f}): reaches the end coil in {mo['t'][-1]:.2f} s, "
                  f"top speed {mo['v'].max():.2f} m/s")
        else:
            print(f"  motion ({c['moved_mass']:.1f} kg, rolling {c['mu_roll']:.2f}): stalls at {mo['s'][-1]*1e3:.0f} mm "
                  f"after {mo['t'][-1]:.2f} s")
    if p.has_plate:
        bp = p.plate_flux_density(m_core=m_core, bot_pos=bot)
        print(f"Plate flux density near each coil (estimate, currents above): {np.round(bp, 2)} T"
              + ("  WARNING: above about 1.5 T the plate saturates and the image model overstates its effect" if bp.max() > 1.5 else ""))

    h = c["map_half"] * 1e-3
    g = np.linspace(-h, h, int(c["map_n"]))
    X, Y = np.meshgrid(g, g)
    bx, by, bz = p.field(X, Y, np.full_like(X, z_plane), m_core=m_core, bot_pos=bot)
    sec_x = np.linspace(-h, h, int(c["map_n"]))
    z_hi = p.z_top + 0.040 + ((c["mag_gap"] + c["mag_thk"]) * 1e-3 if p.has_bot else 0.0)
    sec_z = np.linspace(-0.5 * p.body_h - 0.01, z_hi, 91)
    SX, SZ = np.meshgrid(sec_x, sec_z)
    if c["section"] == "column":
        sbx, sby, sbz = p.field(np.zeros_like(SX), SX, SZ, m_core=m_core, bot_pos=bot); s_h = sby
    else:
        sbx, sby, sbz = p.field(SX, np.zeros_like(SX), SZ, m_core=m_core, bot_pos=bot); s_h = sbx

    results = {"config": c, "r_out_mm": p.r_out * 1e3, "R20_ohm": p.r20, "bz_plane_mT": (bz_plane * 1e3).tolist(),
               "bz_top_mT": (bz_top * 1e3).tolist(), "coupling_mT_per_A": (coup * 1e3).tolist(),
               "mutual_uH": np.where(np.isnan(mut), 0, mut * 1e6).tolist()}
    if path is not None:
        results["path"] = {k: v.tolist() for k, v in path.items()}
        results["bot_force_N"] = f.tolist(); results["bot_cogging_N"] = f0.tolist()
    json.dump(results, open("plus_field_results.json", "w"), indent=1)
    plot(p, c, X, Y, bx, by, bz, SX, SZ, s_h, sbz, bz_plane, z_plane, bot)
    if path is not None:
        plot_path(p, c, path)
    print("\nSaved plus_field.png" + (", plus_field_path.png" if path is not None else "") + " and plus_field_results.json")
    if "--no-show" not in sys.argv:
        import matplotlib.pyplot as plt
        plt.show()


def _mpl():
    import matplotlib
    if "--no-show" in sys.argv:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return matplotlib, plt


def plot(p, c, X, Y, bx, by, bz, SX, SZ, s_h, sbz, bz_plane, z_plane, bot):
    matplotlib, plt = _mpl()
    from matplotlib.patches import Rectangle, Circle

    fig, ax = plt.subplots(2, 2, figsize=(15, 12.5))
    vmax = np.nanmax(np.abs(bz)) * 1e3
    im = ax[0, 0].pcolormesh(X * 1e3, Y * 1e3, bz * 1e3, cmap="RdBu_r", shading="auto",
                             norm=matplotlib.colors.SymLogNorm(linthresh=max(vmax * 1e-3, 1e-4), vmin=-vmax, vmax=vmax))
    fig.colorbar(im, ax=ax[0, 0], label="Bz [mT] (symmetric log: weak fields stay visible)")
    bmag = np.sqrt(bx ** 2 + by ** 2 + bz ** 2) * 1e3
    im2 = ax[0, 1].pcolormesh(X * 1e3, Y * 1e3, bmag, cmap="magma", norm=matplotlib.colors.LogNorm(
        vmin=max(bmag.max() * 1e-4, 1e-4), vmax=bmag.max()), shading="auto")
    fig.colorbar(im2, ax=ax[0, 1], label="|B| [mT] (log scale)")
    ax[0, 1].streamplot(X * 1e3, Y * 1e3, bx, by, color="w", density=1.1, linewidth=0.6, arrowsize=0.7)
    for a in (ax[0, 0], ax[0, 1]):
        for i, (x0, y0) in enumerate(p.centres * 1e3):
            w = p.body_w * 1e3
            a.add_patch(Rectangle((x0 - w / 2, y0 - w / 2), w, w, fill=False, ec="k", lw=1))
            a.add_patch(Circle((x0, y0), p.r_out * 1e3, fill=False, ec="#b87333", lw=1))
            a.text(x0, y0 + w / 2 + 3, f"{i+1}: {p.currents[i]:+.1f} A", ha="center", fontsize=9)
        if bot is not None:
            for off, d in zip(p.mag_off, p.mag_dirs):
                a.add_patch(Rectangle(((bot[0] + off[0] - p.mag_half[0]) * 1e3, (bot[1] + off[1] - p.mag_half[1]) * 1e3),
                                      2 * p.mag_half[0] * 1e3, 2 * p.mag_half[1] * 1e3, fill=False, ec="#2ca02c", lw=1.4, ls="--"))
                a.text((bot[0] + off[0]) * 1e3, (bot[1] + off[1]) * 1e3, d, ha="center", va="center", fontsize=7, color="#2ca02c")
        a.set_aspect("equal"); a.set_xlabel("x [mm]"); a.set_ylabel("y [mm]")
    ax[0, 0].set_title(f"Bz on the plane {c['plane_gap']:.1f} mm above the body top (coils, cores and bot)")
    ax[0, 1].set_title("|B| on that plane, in-plane field lines")

    smag = np.sqrt(s_h ** 2 + sbz ** 2) * 1e3
    hide = np.zeros_like(SX, dtype=bool)
    for x0 in (-p.pitch, 0.0, p.pitch):
        rr = np.abs(SX - x0)
        hide |= (rr >= p.r_in - 1e-3) & (rr <= p.r_out + 1e-3) & (np.abs(SZ) <= 0.5 * p.win_h + 1e-3)
        if p.has_core:
            hide |= (rr <= p.core_r + 1e-3) & (SZ >= p.core_z[0] - p.dz_core) & (SZ <= p.core_z[-1] + p.dz_core)
    col = c["section"] == "column"
    if p.has_plate:                 # the image model is only valid above the plate
        hide |= SZ < p.z_plate
    if bot is not None:
        hide |= p.inside_magnet(np.zeros_like(SX) if col else SX, SX if col else np.zeros_like(SX), SZ, bot)
    smag = np.where(hide, np.nan, smag)
    im3 = ax[1, 0].pcolormesh(SX * 1e3, SZ * 1e3, smag, cmap="magma", norm=matplotlib.colors.LogNorm(
        vmin=max(np.nanpercentile(smag, 99) * 1e-4, 1e-4), vmax=np.nanpercentile(smag, 99)), shading="auto")
    fig.colorbar(im3, ax=ax[1, 0], label="|B| [mT] (log)")
    ax[1, 0].streamplot(SX * 1e3, SZ * 1e3, np.where(hide, 0, s_h), np.where(hide, 0, sbz), color="w", density=1.2, linewidth=0.6, arrowsize=0.7)
    names = ("5", "3", "1") if col else ("2", "3", "4")
    for k, x0 in enumerate((-p.pitch, 0, p.pitch)):
        for s in (-1, 1):
            x1 = x0 * 1e3 + (p.r_in if s > 0 else -p.r_out) * 1e3
            ax[1, 0].add_patch(Rectangle((x1, -p.win_h * 500), (p.r_out - p.r_in) * 1e3, p.win_h * 1e3, fc="#b87333", ec="k", lw=0.6))
        if p.has_core:
            ax[1, 0].add_patch(Rectangle((x0 * 1e3 - p.core_r * 1e3, (p.core_z[0] - p.dz_core / 2) * 1e3), 2 * p.core_r * 1e3,
                                         p.core_z.size * p.dz_core * 1e3, fc="#777", ec="k", lw=0.6))
        ax[1, 0].text(x0 * 1e3, p.z_top * 1e3 + 2, f"coil {names[k]}", ha="center", color="w", fontsize=9)
    if bot is not None:
        for off, j in zip(p.mag_off, p.mag_j):
            s0 = (bot[1] + off[1]) if col else (bot[0] + off[0])
            hw = p.mag_half[1] if col else p.mag_half[0]
            ax[1, 0].add_patch(Rectangle(((s0 - hw) * 1e3, (off[2] - p.mag_half[2]) * 1e3), 2 * hw * 1e3, 2 * p.mag_half[2] * 1e3,
                                         fc="#5a6b7a", ec="w", lw=0.8))
            jh = j[1] if col else j[0]
            d = np.array([jh, j[2]]); d = d / np.linalg.norm(d)
            ax[1, 0].annotate("", xy=((s0 + 0.6 * hw * d[0]) * 1e3, (off[2] + 0.6 * p.mag_half[2] * d[1]) * 1e3),
                              xytext=((s0 - 0.6 * hw * d[0]) * 1e3, (off[2] - 0.6 * p.mag_half[2] * d[1]) * 1e3),
                              arrowprops=dict(arrowstyle="->", color="w", lw=1.5))
    if p.has_plate:
        ax[1, 0].axhspan((p.z_plate - max(c["plate_t"] * 1e-3, 0.8e-3)) * 1e3, p.z_plate * 1e3, color="#9aa4ad")
        ax[1, 0].text(-c["map_half"] * 0.98, p.z_plate * 1e3 - 2, f"steel plate {c['plate_t']:.1f} mm (drawn thicker)", color="w", fontsize=8, va="top")
    ax[1, 0].axhline(z_plane * 1e3, color="cyan", ls="--", lw=0.8)
    ax[1, 0].set_title("Vertical section through " + "-".join(names))
    ax[1, 0].set_xlabel("y [mm]" if col else "x [mm]"); ax[1, 0].set_ylabel("z [mm] (0 = winding mid-plane)")

    ax[1, 1].bar([f"coil {i+1}" for i in range(5)], bz_plane * 1e3, color=["#c0504d" if v >= 0 else "#4f81bd" for v in bz_plane])
    for i, v in enumerate(bz_plane * 1e3):
        ax[1, 1].text(i, v, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top")
    ax[1, 1].axhline(0, color="k", lw=0.6)
    ax[1, 1].set_ylabel("Bz at coil centre on the plane [mT]")
    ax[1, 1].set_title("Field at each coil centre")
    ax[1, 1].set_yscale("symlog", linthresh=0.01)
    fig.suptitle(f"5-coil plus: {p.n:.0f} turns, {c['body_w']:.0f}x{c['body_w']:.0f}x{c['body_h']:.0f} mm, pitch {c['pitch']:.0f} mm, "
                 f"{'iron core' if p.has_core else 'air core'}")
    fig.tight_layout()
    fig.savefig("plus_field.png", dpi=120)


def plot_path(p, c, path):
    _, plt = _mpl()
    s = path["s"] * 1e3
    names = ("1", "3", "5") if c["bot_axis"] == "y" else ("2", "3", "4")
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(s, path["f_fwd"], "-", color="#00a862", lw=2.2, label=f"driven, {c['drive_current']:.1f} A, best polarity per coil")
    ax[0].plot(s, path["f_fwd_best1"], ":", color="#00a862", lw=1.4, label="driven, best single coil only")
    ax[0].plot(s, path["cog_fwd"], "--", color="gray", lw=1.4, label="cogging at 0 A")
    ax[0].axhline(1.98, color="k", ls="-.", lw=1, label="rolling target 1.98 N")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel(f"force toward coil {names[2]} [N]")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[0].set_title(f"Bot moving from coil {names[0]} to coil {names[2]}: {c['mag_n']} x {c['mag_len']:.0f}x{c['mag_wid']:.0f}x{c['mag_thk']:.0f} mm, "
                    f"Br {c['mag_br']:.2f} T, {c['mag_pattern']}")
    ax[1].plot(s, path["f_down"], "-", color="#4f81bd", lw=2, label="downward pull, driven")
    ax[1].plot(s, path["cog_down"], "--", color="#4f81bd", lw=1.2, label="downward pull at 0 A")
    ax[1].set_ylabel("downward force [N]"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    for a in ax:
        for k, x0 in enumerate((0, p.pitch * 1e3, 2 * p.pitch * 1e3)):
            a.axvline(x0, color="#b87333", lw=0.8)
            a.text(x0, a.get_ylim()[1], f" coil {names[k]}", va="top", fontsize=8, color="#b87333")
    ax[1].set_xlabel(f"bot centre position from coil {names[0]} [mm]")
    fig.tight_layout()
    fig.savefig("plus_field_path.png", dpi=120)


if __name__ == "__main__":
    main()
