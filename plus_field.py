"""Magnetic field of a 5-coil plus platform (any coil size, any turn count), with optional iron cores.

Layout (coil numbers as in the brief's Milestone 1 plus pattern, pitch P between centres):
            1            1 = (0, +P)
        2   3   4        2 = (-P, 0), 3 = (0, 0), 4 = (+P, 0)
            5            5 = (0, -P)

Model (same physics as process.py / core_study.py, extended to 5 coils):
  * Each coil is a round winding (r_in = bore/2 to r_out) of N turns, modelled as a grid of circular
    loops; each loop uses the exact elliptic-integral formula (checked here against Biot-Savart).
  * r_out follows from the turn count: a square stack of wires of pitch (wire + enamel) filling the
    window height (body height minus two flanges). A warning is printed if r_out exceeds the body.
  * Optional soft-iron core in each bore: a stack of 1 mm discs, each equivalent to a surface-current
    loop. All 5 cores are solved together (each core is magnetised by every coil and every other core),
    linear permeability with tanh saturation at 1.5 T. Accuracy about +-25 % until an FEM check.
  * Field is linear in the coil currents only while the cores are below saturation.

Outputs:
  * Bz and |B| maps on a horizontal plane (default: the magnet bottom face, GAP above the body top),
  * a vertical x-z section through coils 2-3-4 (or y-z through 1-3-5),
  * the field at each coil's centre (on that plane and at the top of the body),
  * the coupling matrix: Bz at the centre of coil i per 1 A in coil j,
  * the mutual inductance matrix M_ij [uH] (flux of coil j's field, cores included, through coil i's turns).

Run:
    python plus_field.py                     uses the defaults below
    python plus_field.py my_config.json      any keys from DEFAULTS, others keep their default
    add --no-show to only save plus_field.png and plus_field_results.json
The website (plus_field.html) uses the same model and the same JSON keys: "Copy config" there gives a file
this script reads.
"""
import json
import sys

import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * np.pi
RHO_CU = 1.72e-8          # copper resistivity at 20 C [ohm m]
MS = 1.5 / MU0            # iron saturation magnetisation [A/m]

# All lengths in mm, currents in A (converted to SI inside).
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
    "plane_gap": 7.0,      # map plane height above the body top [mm] (7 mm = magnet bottom face)
    "section": "row",      # "row" = x-z section through 2-3-4, "column" = y-z section through 1-3-5
    "map_half": 150.0,     # half width of the map [mm]
    "map_n": 121,          # map points per side
    "n_r": 6,              # loops across the winding radius
    "n_z": 6,              # loops along the winding height
}


# ---------------------------------------------------------------------------
# Single loop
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


def biot_savart_check():
    """Compare the closed form with numerical Biot-Savart at a few points; raise if they disagree."""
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
    print(f"[{'PASS' if worst < 1e-6 else 'FAIL'}] loop formula vs Biot-Savart, worst relative error {worst:.1e}")
    if worst >= 1e-6:
        raise RuntimeError("loop formula check failed")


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

        nr, nz = int(c["n_r"]), int(c["n_z"])
        dr, dz = (self.r_out - self.r_in) / nr, self.win_h / nz
        rr = self.r_in + dr * (np.arange(nr) + 0.5)
        zz = -0.5 * self.win_h + dz * (np.arange(nz) + 0.5)
        self.loop_r, self.loop_z = [g.ravel() for g in np.meshgrid(rr, zz, indexing="ij")]
        self.turns_per_loop = self.n / self.loop_r.size

        # cores
        self.has_core = bool(c["core"])
        if self.has_core:
            self.core_r = 0.5 * c["core_d"] * mm
            L = min(c["core_len"] * mm, self.body_h)
            nd = max(1, int(round(L / 1e-3)))
            self.dz_core = L / nd
            self.core_z = self.z_top - L + self.dz_core * (np.arange(nd) + 0.5)
            self.chi = c["core_mu_r"] - 1.0
            self._core_matrix()
        self.m_core = np.zeros((5, self.core_z.size)) if self.has_core else None

    def _wheeler(self):
        inch = 0.0254
        a = 0.5 * (self.r_in + self.r_out) / inch
        b, cdep = self.win_h / inch, (self.r_out - self.r_in) / inch
        return 0.8 * (a * self.n) ** 2 / (6 * a + 9 * b + 10 * cdep) * 1e-6

    # --- field of the coils only, per unit current, at points ---
    def coil_field(self, j, x, y, z, current):
        dx, dy = x - self.centres[j, 0], y - self.centres[j, 1]
        rho = np.hypot(dx, dy)
        cos_t = np.where(rho > 1e-12, dx / np.maximum(rho, 1e-12), 0)
        sin_t = np.where(rho > 1e-12, dy / np.maximum(rho, 1e-12), 0)
        bx = np.zeros_like(rho); by = np.zeros_like(rho); bz = np.zeros_like(rho)
        i_loop = current * self.turns_per_loop
        for a, zl in zip(self.loop_r, self.loop_z):
            br, bzz = loop_b(rho, z - zl, a, i_loop)
            bx += br * cos_t; by += br * sin_t; bz += bzz
        return bx, by, bz

    def core_field(self, m, x, y, z, m_core):
        dx, dy = x - self.centres[m, 0], y - self.centres[m, 1]
        rho = np.hypot(dx, dy)
        cos_t = np.where(rho > 1e-12, dx / np.maximum(rho, 1e-12), 0)
        sin_t = np.where(rho > 1e-12, dy / np.maximum(rho, 1e-12), 0)
        bx = np.zeros_like(rho); by = np.zeros_like(rho); bz = np.zeros_like(rho)
        for zl, mag in zip(self.core_z, m_core):
            br, bzz = loop_b(rho, z - zl, self.core_r, mag * self.dz_core)
            bx += br * cos_t; by += br * sin_t; bz += bzz
        return bx, by, bz

    def _core_matrix(self):
        """G[(c,k),(m,l)] = Bz at disc k on core c's axis from disc l of core m carrying M = 1 A/m."""
        nd = self.core_z.size
        G = np.zeros((5 * nd, 5 * nd))
        for c in range(5):
            for m in range(5):
                d = np.hypot(*(self.centres[c] - self.centres[m]))
                for k in range(nd):
                    _, bz = loop_b(d, self.core_z[k] - self.core_z, self.core_r, self.dz_core)
                    G[c * nd + k, m * nd:(m + 1) * nd] = bz
        self.G = G

    def solve_cores(self, currents):
        """Magnetisation [A/m] of every core disc for the given coil currents (all cores solved together)."""
        if not self.has_core:
            return None
        nd = self.core_z.size
        b_ext = np.zeros(5 * nd)
        for c in range(5):
            xs = np.full(nd, self.centres[c, 0]); ys = np.full(nd, self.centres[c, 1])
            for j in range(5):
                if currents[j] != 0:
                    b_ext[c * nd:(c + 1) * nd] += self.coil_field(j, xs, ys, self.core_z, currents[j])[2]
        chi_eff = np.full(5 * nd, self.chi)
        m = np.zeros(5 * nd)
        for _ in range(60):
            A = np.diag(1 + chi_eff) - chi_eff[:, None] * self.G / MU0
            m = np.linalg.solve(A, chi_eff * b_ext / MU0)
            h = (b_ext + self.G @ m) / MU0 - m
            chi_sat = np.where(np.abs(h) > 1e-6, MS * np.tanh(self.chi * h / MS) / np.where(h == 0, 1, h), self.chi)
            chi_eff = 0.5 * chi_eff + 0.5 * chi_sat
        return m.reshape(5, nd)

    def field(self, x, y, z, currents=None, m_core=None):
        """Total (Bx, By, Bz) [T] at points from all coils and cores."""
        currents = self.currents if currents is None else currents
        x, y, z = (np.asarray(v, float) for v in np.broadcast_arrays(x, y, z))
        bx = np.zeros_like(x); by = np.zeros_like(x); bz = np.zeros_like(x)
        for j in range(5):
            if currents[j] != 0:
                fx, fy, fz = self.coil_field(j, x, y, z, currents[j])
                bx += fx; by += fy; bz += fz
        if m_core is not None:
            for m in range(5):
                if np.any(m_core[m] != 0):
                    fx, fy, fz = self.core_field(m, x, y, z, m_core[m])
                    bx += fx; by += fy; bz += fz
        return bx, by, bz

    def flux_through(self, i, currents, m_core, n_rho=8, n_phi=12):
        """Flux linkage [Wb-turns] of coil i from the given sources: sum over its loop grid of the flux of Bz
        through each loop. The radial integral is split at the core surface, where Bz jumps.
        Use it for mutual terms (another coil as the source); a coil's own flux is singular at its own turns."""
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
    biot_savart_check()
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

    m_core = p.solve_cores(p.currents)
    z_plane = p.z_top + c["plane_gap"] * 1e-3

    # field at each coil centre
    cx, cy = p.centres[:, 0], p.centres[:, 1]
    bz_plane = p.field(cx, cy, np.full(5, z_plane), m_core=m_core)[2]
    bz_top = p.field(cx, cy, np.full(5, p.z_top), m_core=m_core)[2]
    print(f"\nField at each coil centre (plane = {c['plane_gap']:.1f} mm above the body top):")
    print(f"{'coil':>4s} {'I [A]':>6s} {'P [W]':>6s} {'Bz plane [mT]':>14s} {'Bz body top [mT]':>17s} {'core B [T]':>10s}")
    for i in range(5):
        cb = float(np.max(np.abs(m_core[i]))) * MU0 if m_core is not None else 0.0
        print(f"{i+1:4d} {p.currents[i]:6.2f} {p.currents[i]**2*p.r20:6.2f} {bz_plane[i]*1e3:14.3f} {bz_top[i]*1e3:17.3f} {cb:10.3f}")

    # coupling and mutual inductance (one coil at 1 A at a time)
    coup = np.zeros((5, 5)); mut = np.zeros((5, 5))
    for j in range(5):
        cur = np.zeros(5); cur[j] = 1.0
        mc = p.solve_cores(cur)
        coup[:, j] = p.field(cx, cy, np.full(5, z_plane), cur, mc)[2]
        for i in range(5):
            mut[i, j] = p.flux_through(i, cur, mc) if i != j else np.nan
    print("\nCoupling: Bz [mT] at the centre of coil i (rows), on the plane, per 1 A in coil j (columns)")
    print("      " + "".join(f"{'j='+str(j+1):>10s}" for j in range(5)))
    for i in range(5):
        print(f"i={i+1:<3d} " + "".join(f"{coup[i,j]*1e3:10.4f}" for j in range(5)))
    print("\nMutual inductance M_ij [uH] between coils (cores included; the diagonal is not computed)")
    for i in range(5):
        print(f"i={i+1:<3d} " + "".join(f"{'-':>10s}" if i == j else f"{mut[i,j]*1e6:10.3f}" for j in range(5)))
    print(f"Neighbour 2-3: M = {mut[1,2]*1e6:.2f} uH, k = M / L_air = {mut[1,2]/p.l_wheeler:.4f} "
          f"(L_air = Wheeler {p.l_wheeler*1e3:.3f} mH; the iron raises L, so the true k is smaller)")

    # maps
    h = c["map_half"] * 1e-3
    g = np.linspace(-h, h, int(c["map_n"]))
    X, Y = np.meshgrid(g, g)
    bx, by, bz = p.field(X, Y, np.full_like(X, z_plane), m_core=m_core)
    sec_x = np.linspace(-h, h, int(c["map_n"]))
    sec_z = np.linspace(-0.5 * p.body_h - 0.01, p.z_top + 0.04, 81)
    SX, SZ = np.meshgrid(sec_x, sec_z)
    if c["section"] == "column":
        sbx, sby, sbz = p.field(np.zeros_like(SX), SX, SZ, m_core=m_core); s_h = sby
    else:
        sbx, sby, sbz = p.field(SX, np.zeros_like(SX), SZ, m_core=m_core); s_h = sbx

    json.dump({"config": c, "r_out_mm": p.r_out * 1e3, "R20_ohm": p.r20, "bz_plane_mT": (bz_plane * 1e3).tolist(),
               "bz_top_mT": (bz_top * 1e3).tolist(), "coupling_mT_per_A": (coup * 1e3).tolist(),
               "mutual_uH": np.where(np.isnan(mut), 0, mut * 1e6).tolist()}, open("plus_field_results.json", "w"), indent=1)
    plot(p, c, X, Y, bx, by, bz, SX, SZ, s_h, sbz, bz_plane, z_plane)


def plot(p, c, X, Y, bx, by, bz, SX, SZ, s_h, sbz, bz_plane, z_plane):
    import matplotlib
    if "--no-show" in sys.argv:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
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
        a.set_aspect("equal"); a.set_xlabel("x [mm]"); a.set_ylabel("y [mm]")
    ax[0, 0].set_title(f"Bz on the plane {c['plane_gap']:.0f} mm above the body top")
    ax[0, 1].set_title("|B| on that plane, in-plane field lines")

    smag = np.sqrt(s_h ** 2 + sbz ** 2) * 1e3
    # hide the inside of the copper and the iron: the loop/sheet model is singular on its own sources
    hide = np.zeros_like(SX, dtype=bool)
    for x0 in (-p.pitch, 0.0, p.pitch):
        rr = np.abs(SX - x0)
        hide |= (rr >= p.r_in - 1e-3) & (rr <= p.r_out + 1e-3) & (np.abs(SZ) <= 0.5 * p.win_h + 1e-3)
        if p.has_core:
            hide |= (rr <= p.core_r + 1e-3) & (SZ >= p.core_z[0] - p.dz_core) & (SZ <= p.core_z[-1] + p.dz_core)
    smag = np.where(hide, np.nan, smag)
    im3 = ax[1, 0].pcolormesh(SX * 1e3, SZ * 1e3, smag, cmap="magma", norm=matplotlib.colors.LogNorm(
        vmin=max(np.nanpercentile(smag, 99) * 1e-4, 1e-4), vmax=np.nanpercentile(smag, 99)), shading="auto")
    fig.colorbar(im3, ax=ax[1, 0], label="|B| [mT] (log)")
    ax[1, 0].streamplot(SX * 1e3, SZ * 1e3, s_h, sbz, color="w", density=1.2, linewidth=0.6, arrowsize=0.7)
    names = ("2", "3", "4") if c["section"] != "column" else ("5", "3", "1")
    for k, x0 in enumerate((-p.pitch, 0, p.pitch)):
        for s in (-1, 1):
            x1 = x0 * 1e3 + (p.r_in if s > 0 else -p.r_out) * 1e3
            ax[1, 0].add_patch(Rectangle((x1, -p.win_h * 500), (p.r_out - p.r_in) * 1e3, p.win_h * 1e3, fc="#b87333", ec="k", lw=0.6))
        if p.has_core:
            ax[1, 0].add_patch(Rectangle((x0 * 1e3 - p.core_r * 1e3, (p.core_z[0] - p.dz_core / 2) * 1e3), 2 * p.core_r * 1e3,
                                         p.core_z.size * p.dz_core * 1e3, fc="#777", ec="k", lw=0.6))
        ax[1, 0].text(x0 * 1e3, p.z_top * 1e3 + 2, f"coil {names[k]}", ha="center", color="w", fontsize=9)
    ax[1, 0].axhline(z_plane * 1e3, color="cyan", ls="--", lw=0.8)
    ax[1, 0].set_title("Vertical section through " + "-".join(names))
    ax[1, 0].set_xlabel("position [mm]"); ax[1, 0].set_ylabel("z [mm] (0 = winding mid-plane)")

    ax[1, 1].bar([f"coil {i+1}" for i in range(5)], bz_plane * 1e3, color=["#c0504d" if v >= 0 else "#4f81bd" for v in bz_plane])
    for i, v in enumerate(bz_plane * 1e3):
        ax[1, 1].text(i, v, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top")
    ax[1, 1].axhline(0, color="k", lw=0.6)
    ax[1, 1].set_ylabel("Bz at coil centre on the plane [mT]")
    ax[1, 1].set_title("Field reaching each coil")
    ax[1, 1].set_yscale("symlog", linthresh=0.01)
    fig.suptitle(f"5-coil plus: {p.n:.0f} turns, {c['body_w']:.0f}x{c['body_w']:.0f}x{c['body_h']:.0f} mm, pitch {c['pitch']:.0f} mm, "
                 f"{'iron core' if p.has_core else 'air core'}")
    fig.tight_layout()
    fig.savefig("plus_field.png", dpi=120)
    print("\nSaved plus_field.png and plus_field_results.json")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
