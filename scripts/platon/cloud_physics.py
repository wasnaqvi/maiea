"""Condensate-cloud physics for Patchwork: can a real cloud mute a spectrum?

Pure numpy (runs on the Mac and in the PLATON env alike). Three jobs:

1. **Forward**: an Ackerman & Marley (2001, AM01) cloud for one condensate
   on one planet -- cloud base where the T-P profile crosses the
   condensation curve, condensate mass mixing ratio set by the limiting
   element and the metallicity, particle size from the settling/mixing
   balance -- and the pressure where its slant optical depth reaches the
   transit radius (``cloud_top``). ``platon_mie_kwargs`` turns the same
   cloud into PLATON's Mie arguments.
2. **Feasibility**: ``critical_fsed`` -- the largest sedimentation
   efficiency for which the cloud still reaches a required deck pressure.
   A flat spectrum that needs the deck higher than any condensate can be
   lofted (f_sed far below the ~0.1 that fits exo-Neptunes, Brande et al.
   2024) is not explained by condensate clouds at that metallicity.
3. **Inverse**: ``am01_inverse`` reads a PLATON Mie posterior (number
   density, particle size, particle scale height, base pressure) back into
   AM01 terms -- f_sed, the K_zz the particle size implies, and the base
   mass mixing ratio as a fraction of what the metallicity can supply.
   A fit that needs more condensate than the planet has is unphysical.

The PLATON link: PLATON's Mie density is n(P) = n_ref (P/P_ref)^(1/fsh)
above the deck; AM01 in an isothermal layer with constant particle size
gives n(P) = n_base (P/P_base)^(1+f_sed), so frac_scale_height =
1/(1+f_sed) exactly.

Sources (all equations as printed there):
- Condensation curves 10^4/T_cond = a - b log10 p_t - c [M/H] (p_t in
  bar), limiting elements and solar abundances: Morley et al. 2012
  (arXiv:1206.4313) Eqs. 7, 10, 13, 16, 20 and Table 2 (Lodders 2003).
- AM01 particle sizes, the Rosner gas viscosity and slip correction: as
  implemented in Virga (Batalha et al.; Rooney et al. 2022).
- Water ice saturation pressure: Murphy & Koop 2005, Eq. 7; liquid above
  273.16 K by Clausius-Clapeyron.
- T-P profile: Guillot 2010, Eq. 49 (global average, f = 1/4).
- Slant/vertical optical depth sqrt(2 pi Rp / H) (Fortney 2005); transit
  radius at slant tau = 0.56 (Lecavelier des Etangs et al. 2008).

Limitations, stated once: one condensate at a time, no nucleation (Gao &
Benneke 2018 find ZnS cannot form without KCl seeds, and seeding shrinks
particles), particle size evaluated level by level but the condensate
profile assumes an isothermal column above the base, global-average T-P
(terminators are cooler), constant refractive index per species at the
reference wavelength. These are feasibility numbers, not spectra: the
spectra come from PLATON (``platon_mie_kwargs``).
"""
from dataclasses import dataclass

import numpy as np

K_B = 1.380649e-23        # J/K
AMU = 1.66053907e-27      # kg
G_NEWTON = 6.674e-11
R_EARTH = 6.371e6
M_EARTH = 5.972e24
BAR = 1e5                 # Pa

# Total mass of gas per H atom (amu) at solar composition: H + He/H*m_He +
# metal mass per H (Asplund 2009: X = 0.7381, Z = 0.0134 by mass).
MASS_PER_H_SOLAR_HHE = 1.008 + 0.0851 * 4.0026
METAL_MASS_PER_H_SOLAR = 0.0134 / 0.7381 * 1.008
SOLAR_O_PER_H = 10 ** (8.69 - 12)     # Asplund 2009
O_IN_WATER = 0.78                     # rest in silicates (Burrows & Sharp 1999)

# Gas viscosity of the H2-dominated gas (Rosner 2000, as in Virga).
D_MOLECULE = 2.827e-10    # m, H2
EPS_K = 59.7              # K, H2


@dataclass(frozen=True)
class Condensate:
    name: str            # PLATON / LX-MIE species name
    a: float             # 10^4/T_cond = a - b log10(p_t/bar) - c [M/H]
    b: float
    c: float
    limiting_A: float    # solar A(X) of the limiting element (Lodders 2003)
    per_atom: float      # condensate molecules per limiting atom
    mol_mass: float      # amu
    rho_p: float         # particle density, kg/m^3
    n_ref: complex       # refractive index near 4 um (n - i k convention below)


CONDENSATES = {
    # Morley+2012 Eq. 20 / Table 2 (K limits KCl)
    "KCl": Condensate("KCl", 12.479, 0.879, 0.879, 5.18, 1.0, 74.55, 1980., 1.47 + 0j),
    # Eq. 16 (Zn limits ZnS)
    "ZnS": Condensate("ZnS", 12.527, 0.63, 1.26, 4.70, 1.0, 97.47, 4090., 2.25 + 0j),
    # Eq. 13 (Na limits Na2S; two Na per molecule)
    "Na2S": Condensate("Na2S", 10.045, 0.72, 1.08, 6.37, 0.5, 78.04, 1856., 2.0 + 0j),
    # Eq. 10 (Mn limits MnS)
    "MnS": Condensate("MnS", 7.447, 0.42, 0.84, 5.58, 1.0, 87.00, 4000., 2.6 + 0j),
    # Eq. 7 (Cr metal)
    "Cr": Condensate("Cr", 6.576, 0.486, 0.486, 5.72, 1.0, 52.00, 7190., 3.6 + 4.0j),
}
# Water is handled separately (saturation pressure, not a fitted curve).
WATER = Condensate("H2O_s", np.nan, np.nan, np.nan, 8.69, 1.0, 18.015, 920., 1.30 + 0.01j)

# Plausible deep T-P profiles (T_int K, kappa_IR m^2/kg; 1e-3 = 0.01 cm^2/g).
# Cloud bases move a lot between them: for GJ 1214 b KCl sits at ~2 bar
# with a hot interior and metal-rich opacity but beyond 1 kbar with
# T_int = 60 K and 0.01 cm^2/g; water clouds need the cold end. A cloud
# is placed at the SHALLOWEST base any of them gives, which leaves the
# most condensate aloft, so a verdict of "no condensate cloud can do
# this" is conservative.
TP_BRACKET = ((60.0, 1e-3), (60.0, 1e-2), (200.0, 1e-3), (200.0, 1e-2))
KZZ_SCAN_CGS = (1e6, 1e7, 1e8, 1e9, 1e10, 1e11)


# ----------------------------------------------------------------------
# Gas and planet
# ----------------------------------------------------------------------
def gravity(mp_mearth, rp_rearth):
    return G_NEWTON * mp_mearth * M_EARTH / (rp_rearth * R_EARTH) ** 2


def scale_height(T, mu, g):
    return K_B * T / (mu * AMU * g)


def gas_density(P, T, mu):
    return P * mu * AMU / (K_B * T)


def viscosity(T, mu):
    """Dynamic viscosity (Pa s) of the gas: Rosner (2000) as in Virga."""
    return (5.0 / 16.0 * np.sqrt(np.pi * K_B * T * mu * AMU)
            / (np.pi * D_MOLECULE ** 2) / (1.22 * (T / EPS_K) ** -0.16))


def mean_free_path(P, T):
    return K_B * T / (np.sqrt(2.0) * np.pi * D_MOLECULE ** 2 * P)


def fall_speed(r, P, T, mu, g, rho_p):
    """Stokes settling with the Cunningham slip correction (m/s)."""
    beta = 1.0 + 1.26 * mean_free_path(P, T) / r
    return 2.0 / 9.0 * beta * g * r ** 2 * (rho_p - gas_density(P, T, mu)) / viscosity(T, mu)


def guillot_tp(P, Teq, g, T_int=60.0, kappa_ir=1e-3, gamma=0.4):
    """Guillot (2010) Eq. 49, global average (f = 1/4, T_irr^4 f = Teq^4).

    P in Pa, kappa_ir in m^2/kg (1e-3 = 0.01 cm^2/g)."""
    tau = kappa_ir * np.asarray(P, float) / g
    s3 = np.sqrt(3.0)
    irr = Teq ** 4 * (2.0 / 3.0 + 1.0 / (gamma * s3)
                      + (gamma / s3 - 1.0 / (gamma * s3)) * np.exp(-gamma * tau * s3))
    return (0.75 * T_int ** 4 * (2.0 / 3.0 + tau) + 0.75 * irr) ** 0.25


# ----------------------------------------------------------------------
# Condensation
# ----------------------------------------------------------------------
def water_vmr(logZ):
    """H2O number fraction for metallicity 10^logZ x solar (O_IN_WATER of O)."""
    n = O_IN_WATER * SOLAR_O_PER_H * 10.0 ** logZ
    return min(n / (0.5 + 0.0851 + n), 0.95)


def water_saturation_pressure(T):
    """Pa. Ice: Murphy & Koop (2005) Eq. 7; liquid: Clausius-Clapeyron."""
    T = np.asarray(T, float)
    ice = np.exp(9.550426 - 5723.265 / T + 3.53068 * np.log(T) - 0.00728332 * T)
    liq = 611.657 * np.exp(2.501e6 / 461.5 * (1.0 / 273.16 - 1.0 / T))
    return np.where(T < 273.16, ice, liq)


def condensation_temperature(species, P, logZ):
    """T_cond (K) at total pressure P (Pa) for 10^logZ x solar."""
    P = np.asarray(P, float)
    if species == "H2O_s":
        pw = water_vmr(logZ) * P
        lo, hi = np.full_like(P, 100.0), np.full_like(P, 700.0)
        for _ in range(60):  # bisection: p_sat is monotonic in T
            mid = 0.5 * (lo + hi)
            over = water_saturation_pressure(mid) > pw
            hi = np.where(over, mid, hi)
            lo = np.where(over, lo, mid)
        return 0.5 * (lo + hi)
    c = CONDENSATES[species]
    return 1e4 / (c.a - c.b * np.log10(P / BAR) - c.c * logZ)


def base_mass_fraction(species, logZ):
    """Condensable mass mixing ratio below the cloud base (kg/kg)."""
    Z = 10.0 ** logZ
    m_tot = MASS_PER_H_SOLAR_HHE + METAL_MASS_PER_H_SOLAR * Z
    if species == "H2O_s":  # m_tot's metal term already holds the O
        return O_IN_WATER * SOLAR_O_PER_H * Z * WATER.mol_mass / m_tot
    c = CONDENSATES[species]
    return c.per_atom * 10 ** (c.limiting_A - 12) * Z * c.mol_mass / m_tot


def condensate(species):
    return WATER if species == "H2O_s" else CONDENSATES[species]


def cloud_base(species, Teq, g, logZ, T_int=60.0, kappa_ir=1e-3, P_grid=None):
    """Deepest pressure (Pa) where the T-P profile meets the condensation
    curve going up from below; None if the profile never cools enough.
    Returns (P_base, flag) with flag 'ok', 'deep' (condensed at the
    bottom of the grid: the base is deeper still) or 'none'."""
    if P_grid is None:
        P_grid = np.logspace(-2, 8, 2001)  # 1e-7 to 1000 bar, Pa
    T = guillot_tp(P_grid, Teq, g, T_int, kappa_ir)
    Tc = condensation_temperature(species, P_grid, logZ)
    cold = T <= Tc
    if not cold.any():
        return None, "none"
    if cold[-1]:
        return float(P_grid[-1]), "deep"
    i = np.nonzero(cold)[0].max()  # last cold level going down
    # interpolate the crossing between i and i+1 in log P
    d0, d1 = T[i] - Tc[i], T[i + 1] - Tc[i + 1]
    f = d0 / (d0 - d1)
    return float(np.exp(np.log(P_grid[i]) + f * np.log(P_grid[i + 1] / P_grid[i]))), "ok"


def shallowest_base(species, Teq, g, logZ, bracket=TP_BRACKET):
    """The shallowest cloud base over the T-P bracket.

    Returns (P_base, flag, (T_int, kappa_ir)); P_base None if no profile
    of the bracket ever reaches the condensation curve."""
    best = (None, "none", bracket[0])
    for T_int, kap in bracket:
        P, flag = cloud_base(species, Teq, g, logZ, T_int, kap)
        if P is not None and (best[0] is None or P < best[0]):
            best = (P, flag, (T_int, kap))
    return best


# ----------------------------------------------------------------------
# Mie extinction
# ----------------------------------------------------------------------
def mie_qext(m, x):
    """Extinction efficiency of a sphere (Bohren & Huffman BHMIE series).

    m = n + i k (absorbing k >= 0), x = 2 pi r / lambda (array)."""
    x = np.atleast_1d(np.asarray(x, float))
    out = np.empty_like(x)
    m = complex(m.real, abs(m.imag))
    for j, xi in enumerate(x):
        if xi < 1e-3:  # Rayleigh limit (+ absorption term)
            a = (m ** 2 - 1) / (m ** 2 + 2)
            out[j] = 8.0 / 3.0 * xi ** 4 * abs(a) ** 2 + 4 * xi * a.imag
            continue
        nmax = int(xi + 4.0 * xi ** (1.0 / 3.0) + 2)
        mx = m * xi
        nmx = int(max(nmax, abs(mx))) + 16
        D = np.zeros(nmx + 1, complex)
        for n in range(nmx, 0, -1):
            D[n - 1] = n / mx - 1.0 / (D[n] + n / mx)
        psi0, psi1 = np.cos(xi), np.sin(xi)
        chi0, chi1 = -np.sin(xi), np.cos(xi)
        xi1 = complex(psi1, -chi1)
        q = 0.0
        for n in range(1, nmax + 1):
            fn = (2.0 * n - 1.0) / xi
            psi = fn * psi1 - psi0
            chi = fn * chi1 - chi0
            xin = complex(psi, -chi)
            ta = D[n] / m + n / xi
            tb = D[n] * m + n / xi
            an = (ta * psi - psi1) / (ta * xin - xi1)
            bn = (tb * psi - psi1) / (tb * xin - xi1)
            q += (2 * n + 1) * (an.real + bn.real)
            psi0, psi1, chi0, chi1 = psi1, psi, chi1, chi
            xi1 = complex(psi1, -chi1)
        out[j] = 2.0 / xi ** 2 * q
    return out


class _QextTable:
    """Q_ext(x) on a log grid per refractive index, then interpolated."""

    def __init__(self):
        self._cache = {}
        self.x = np.logspace(-3, 3, 600)

    def __call__(self, m, x):
        key = complex(m)
        if key not in self._cache:
            self._cache[key] = mie_qext(key, self.x)
        x = np.asarray(x, float)
        q = np.interp(np.log(x), np.log(self.x), self._cache[key])
        # Below the table, the Rayleigh limit (Q ~ x for absorbing, ~ x^4 for
        # pure scatterers). Clamping to Q(x_min) instead made the extinction
        # per unit mass grow as 1/r for vanishing particles.
        small = x < self.x[0]
        if np.any(small):
            mc = complex(key.real, abs(key.imag))
            a = (mc ** 2 - 1) / (mc ** 2 + 2)
            xs = x[small]
            q = np.where(small, 0.0, q)
            q[small] = 8.0 / 3.0 * xs ** 4 * abs(a) ** 2 + 4.0 * xs * a.imag
        return q


QEXT = _QextTable()


def mass_extinction(r_g, ln_sigma, rho_p, m, wavelength):
    """Extinction per unit condensate mass (m^2/kg) of a log-normal
    population with geometric radius r_g (m) and ln(sigma_g) = ln_sigma."""
    z = np.linspace(-4, 4, 81)
    w = np.exp(-z ** 2 / 2)
    r = np.multiply.outer(np.atleast_1d(r_g), np.exp(z * ln_sigma))
    q = QEXT(m, 2 * np.pi * r / wavelength)
    qr2 = (q * r ** 2 * w).sum(-1) / w.sum()
    r3 = (r ** 3 * w).sum(-1) / w.sum()
    return np.squeeze(3.0 * qr2 / (4.0 * rho_p * r3))


# ----------------------------------------------------------------------
# AM01 cloud
# ----------------------------------------------------------------------
def settling_radius(w, P, T, mu, g, rho_p):
    """Radius (m) whose fall speed equals the mixing speed w, and the
    local power-law slope alpha = d ln v / d ln r there (array-safe)."""
    w, P, T = np.broadcast_arrays(np.asarray(w, float), np.asarray(P, float),
                                  np.asarray(T, float))
    lo = np.full(w.shape, np.log(1e-10))
    hi = np.full(w.shape, np.log(1e-1))
    for _ in range(60):  # fall speed rises monotonically with radius
        mid = 0.5 * (lo + hi)
        fast = fall_speed(np.exp(mid), P, T, mu, g, rho_p) > w
        hi = np.where(fast, mid, hi)
        lo = np.where(fast, lo, mid)
    r_w = np.exp(0.5 * (lo + hi))
    # The slope of the fall-speed law at r_w. Measured against w itself it
    # is only right when r_w solves v = w; where even the smallest radius
    # falls faster than the mixing (bisection pinned at the floor) it gave
    # alpha ~ 100 and AM01's exp(-(alpha + 6) ln^2 sigma / 2) then shrank
    # r_g to 1e-27 m.
    alpha = (np.log(fall_speed(1.1 * r_w, P, T, mu, g, rho_p)
                    / fall_speed(r_w, P, T, mu, g, rho_p)) / np.log(1.1))
    return r_w, alpha


def am01_radius(f_sed, Kzz_cgs, P, T, mu, g, rho_p, ln_sigma):
    """AM01 Eq. 13: geometric radius r_g and effective radius (m)."""
    w = Kzz_cgs * 1e-4 / scale_height(T, mu, g)
    r_w, alpha = settling_radius(w, P, T, mu, g, rho_p)
    r_g = r_w * f_sed ** (1.0 / alpha) * np.exp(-(alpha + 6.0) / 2.0 * ln_sigma ** 2)
    return r_g, r_g * np.exp(2.5 * ln_sigma ** 2), alpha


@dataclass
class Cloud:
    species: str
    P_base: float          # Pa
    base_flag: str
    q_base: float          # kg/kg
    r_g_base: float        # m
    r_eff_base: float      # m
    n_base: float          # m^-3
    f_sed: float
    Kzz_cgs: float
    P_top: float           # Pa where the slant tau reaches 0.56; nan if never
    tau_slant_base: float


def am01_cloud(species, Teq, mp_mearth, rp_rearth, mu, logZ, f_sed,
               Kzz_cgs=1e9, T_int=None, kappa_ir=None, sigma_g=2.0,
               wavelength=4e-6, n_levels=300, P_base=None):
    """One AM01 condensate cloud on a planet, and the pressure where its
    slant optical depth at `wavelength` reaches the transit radius.

    By default the base is the shallowest over TP_BRACKET (and that
    profile sets T aloft); give T_int and kappa_ir to use one profile, or
    P_base (Pa) to place the base directly."""
    c = condensate(species)
    g = gravity(mp_mearth, rp_rearth)
    Rp = rp_rearth * R_EARTH
    if T_int is None or kappa_ir is None:
        P_b, flag, (T_int, kappa_ir) = shallowest_base(species, Teq, g, logZ)
    else:
        P_b, flag = cloud_base(species, Teq, g, logZ, T_int, kappa_ir)
    if P_base is not None:
        P_b, flag = float(P_base), "given"
    ln_s = np.log(sigma_g)
    if P_b is None:
        return Cloud(species, np.nan, flag, 0.0, np.nan, np.nan, 0.0, f_sed,
                     Kzz_cgs, np.nan, 0.0)
    q_b = base_mass_fraction(species, logZ)
    # Levels from the base up to 1e-8 of the base pressure.
    P = P_b * np.logspace(0, -8, n_levels)
    T = guillot_tp(P, Teq, g, T_int, kappa_ir)
    r_g, r_e, _ = am01_radius(f_sed, Kzz_cgs, P, T, mu, g, c.rho_p, ln_s)
    kext = mass_extinction(r_g, ln_s, c.rho_p, c.n_ref, wavelength)
    q = q_b * (P / P_b) ** f_sed
    # tau_vert(P) = int_0^P kext q dP'/g; P is descending, integrate from top.
    integrand = (kext * q / g)[::-1]
    Pa = P[::-1]
    tau_vert = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1])
                                                * np.diff(Pa))])
    H_c = scale_height(T[::-1], mu, g) / (1.0 + f_sed)
    tau_slant = tau_vert * np.sqrt(2 * np.pi * Rp / H_c)
    if tau_slant[-1] < 0.56:
        P_top = np.nan
    else:
        j = np.searchsorted(tau_slant, 0.56)
        f = (0.56 - tau_slant[j - 1]) / (tau_slant[j] - tau_slant[j - 1])
        P_top = float(np.exp(np.log(Pa[j - 1]) + f * np.log(Pa[j] / Pa[j - 1])))
    rho_b = gas_density(P_b, T[0], mu)
    r3 = r_g[0] ** 3 * np.exp(4.5 * ln_s ** 2)
    n_b = q_b * rho_b / (c.rho_p * 4.0 / 3.0 * np.pi * r3)
    return Cloud(species, P_b, flag, q_b, r_g[0], r_e[0], n_b, f_sed, Kzz_cgs,
                 P_top, float(tau_slant[-1]))


def critical_fsed(P_required, species, Teq, mp_mearth, rp_rearth, mu, logZ,
                  Kzz_grid=KZZ_SCAN_CGS, f_range=(1e-3, 10.0), n_grid=25, **kw):
    """Largest f_sed whose cloud top reaches P_required (Pa) or higher,
    maximised over the K_zz grid (in AM01 K_zz only sets particle size,
    and the size with the most extinction per mass wins).

    Returns (f_sed, Kzz): f_sed nan when no f_sed in f_range works at any
    K_zz, f_range[1] when the top of the range still works. P_top is not
    monotonic in f_sed at the low end (particles shrink until they stop
    extinguishing at 4 um), so f_sed is searched on a log grid first and
    refined by bisection above the largest grid value that works."""
    grid = np.logspace(np.log10(f_range[0]), np.log10(f_range[1]), n_grid)
    best = (np.nan, np.nan)
    for Kzz in Kzz_grid:
        def reaches(f):
            cl = am01_cloud(species, Teq, mp_mearth, rp_rearth, mu, logZ, f,
                            Kzz, **kw)
            return np.isfinite(cl.P_top) and cl.P_top <= P_required
        ok = [f for f in grid if reaches(f)]
        if not ok:
            continue
        f_ok = max(ok)
        if f_ok >= grid[-1]:
            return float(grid[-1]), Kzz
        lo, hi = np.log(f_ok), np.log(grid[np.searchsorted(grid, f_ok) + 1])
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if reaches(np.exp(mid)):
                lo = mid
            else:
                hi = mid
        if not np.exp(lo) <= best[0]:
            best = (float(np.exp(lo)), Kzz)
    return best


def platon_mie_kwargs(cloud, sigma_g=2.0):
    """PLATON compute_depths arguments for an AM01 cloud.

    frac_scale_height = 1/(1+f_sed) (see module docstring); the grey deck
    sits at the cloud base, below which the cloud is opaque anyway."""
    return dict(ri=cloud.species, cloudtop_pressure=cloud.P_base,
                number_density=cloud.n_base, part_size=cloud.r_g_base,
                part_size_std=float(np.log(sigma_g)),
                frac_scale_height=1.0 / (1.0 + cloud.f_sed))


def am01_inverse(species, log_number_density, log_part_size, frac_scale_height,
                 log_cloudtop_P, T, mu, mp_mearth, rp_rearth, logZ=None,
                 ln_sigma=0.5):
    """PLATON Mie parameters (arrays of posterior draws) -> AM01 terms.

    Returns f_sed, the K_zz (cm^2/s) whose settling balance gives that
    particle size, the base condensate mass fraction, and (if logZ is
    given) that mass fraction over what the metallicity can supply."""
    c = condensate(species)
    g = gravity(mp_mearth, rp_rearth)
    n = 10.0 ** np.asarray(log_number_density, float)
    r_g = 10.0 ** np.asarray(log_part_size, float)
    fsh = np.asarray(frac_scale_height, float)
    P_b = 10.0 ** np.asarray(log_cloudtop_P, float)
    T = np.broadcast_to(np.asarray(T, float), n.shape)
    mu = np.broadcast_to(np.asarray(mu, float), n.shape)
    f_sed = 1.0 / fsh - 1.0
    r3 = r_g ** 3 * np.exp(4.5 * ln_sigma ** 2)
    q_b = n * c.rho_p * 4.0 / 3.0 * np.pi * r3 / gas_density(P_b, T, mu)
    Kzz = np.full(n.shape, np.nan)
    for i in np.ndindex(n.shape):
        if not f_sed[i] > 0:
            continue
        alpha = 2.0
        for _ in range(8):  # r_w depends on alpha, alpha on r_w
            r_w = r_g[i] / (f_sed[i] ** (1.0 / alpha)
                            * np.exp(-(alpha + 6.0) / 2.0 * ln_sigma ** 2))
            v = fall_speed(r_w, P_b[i], T[i], mu[i], g, c.rho_p)
            alpha = np.log(fall_speed(1.1 * r_w, P_b[i], T[i], mu[i], g, c.rho_p)
                           / v) / np.log(1.1)
        Kzz[i] = v * scale_height(T[i], mu[i], g) * 1e4
    out = dict(f_sed=f_sed, Kzz_cgs=Kzz, q_base=q_b)
    if logZ is not None:
        out["q_over_available"] = q_b / base_mass_fraction(species, logZ)
    return out
