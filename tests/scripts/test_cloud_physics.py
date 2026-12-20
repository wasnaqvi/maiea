"""Tests for the clouds-or-mu tools in scripts/platon/ (no PLATON needed).

cloud_physics.py (Ackerman & Marley clouds + Mie), the driver's spectrum
segments, and muting_diagnosis.template_test (scaled vs clipped features).

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/scripts/test_cloud_physics.py -q
"""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "platon"))

import cloud_physics as cp  # noqa: E402
import retrieve_patchwork as rp  # noqa: E402

GJ1214B = dict(Teq=567.0, mp_mearth=8.17, rp_rearth=2.74)


# --- Mie -----------------------------------------------------------------

def test_mie_large_particle_limit():
    """Extinction paradox: Q_ext -> 2 for x >> 1."""
    for x in (200.0, 800.0):
        assert cp.mie_qext(1.5 + 1e-3j, x) == pytest.approx(2.0, abs=0.1)


def test_mie_rayleigh_limit():
    """x << 1, non-absorbing: Q_sca = 8/3 x^4 |(m^2-1)/(m^2+2)|^2."""
    m, x = 1.5 + 0j, 0.01
    rayleigh = 8.0 / 3.0 * x ** 4 * abs((m ** 2 - 1) / (m ** 2 + 2)) ** 2
    assert cp.mie_qext(m, x) == pytest.approx(rayleigh, rel=1e-3)


def test_mass_extinction_bounded_for_vanishing_particles():
    """Below the Q_ext table the lookup must follow the Rayleigh limit: per
    unit mass, absorption tends to a constant and scattering to zero. The
    table used to hold Q at its first x, so kappa grew as 1/r and a cloud
    of 1e-27 m 'particles' became opaque at the top of the atmosphere."""
    m, rho, lam = 2.0 + 0.01j, 2000.0, 4e-6
    k = [cp.mass_extinction(r, np.log(2.0), rho, m, lam) for r in (1e-9, 1e-12, 1e-20)]
    assert k[2] == pytest.approx(k[1], rel=0.05)
    assert k[2] < 10.0 * k[0]
    assert cp.QEXT(1.5 + 0j, np.array([1e-6]))[0] < 1e-20


def test_settling_slope_is_the_fall_speed_law():
    """Where even the smallest particle falls faster than the mixing, the
    bisection stops at its floor; alpha must still be the local slope of the
    fall-speed law (1 free-molecular to 2 Stokes), not ln(v / w) / ln 1.1."""
    g = cp.gravity(GJ1214B["mp_mearth"], GJ1214B["rp_rearth"])
    P = np.array([1e-4, 1e-2, 1.0, 1e2, 1e4])  # Pa
    T = np.full_like(P, 600.0)
    r_w, alpha = cp.settling_radius(np.full_like(P, 1e-9), P, T, 2.3, g, 2000.0)
    assert np.all((alpha > 0.9) & (alpha < 2.1))
    r_g, _, _ = cp.am01_radius(0.1, 1e6, P, T, 2.3, g, 2000.0, np.log(2.0))
    assert np.all(r_g > 1e-13)


# --- condensation --------------------------------------------------------

@pytest.mark.parametrize("species,T_morley", [
    ("Cr", 1521), ("MnS", 1343), ("Na2S", 996), ("ZnS", 798), ("KCl", 801)])
def test_condensation_temperature_matches_morley2012(species, T_morley):
    """Morley et al. (2012) quote these at 1 bar, solar metallicity."""
    T = cp.condensation_temperature(species, 1e5, 0.0)
    assert T == pytest.approx(T_morley, abs=8)


def test_metallicity_raises_condensation_temperature():
    for sp in ("KCl", "Na2S", "ZnS"):
        assert (cp.condensation_temperature(sp, 1e5, 2.0)
                > cp.condensation_temperature(sp, 1e5, 0.0))


# --- AM01 clouds ---------------------------------------------------------

def _kcl(f_sed, logZ=2.0, Kzz=1e10):
    return cp.am01_cloud("KCl", GJ1214B["Teq"], GJ1214B["mp_mearth"],
                         GJ1214B["rp_rearth"], 2.6, logZ, f_sed, Kzz)


def test_gj1214b_kcl_needs_low_fsed_and_high_metallicity():
    """Morley+2013 / Gao & Benneke 2018: a KCl cloud reaches ~0.1 mbar on
    GJ 1214 b only at f_sed ~ 0.1 and >= 100x solar."""
    rich = _kcl(0.1, logZ=2.0)
    solar = _kcl(0.1, logZ=0.0)
    assert rich.P_top < 1e-3 * cp.BAR       # above 1 mbar
    assert solar.P_top > 10 * rich.P_top    # solar cloud sits much deeper


def test_lower_fsed_lifts_the_cloud_top():
    tops = [_kcl(f).P_top for f in (3.0, 1.0, 0.3, 0.1)]
    finite = [t for t in tops if np.isfinite(t)]
    assert len(finite) >= 3
    assert all(a > b for a, b in zip(finite, finite[1:]))


def test_critical_fsed_reaches_the_required_pressure():
    P_req = 10.0  # Pa
    f, kzz = cp.critical_fsed(P_req, "KCl", GJ1214B["Teq"], GJ1214B["mp_mearth"],
                              GJ1214B["rp_rearth"], 2.9, 1.9)
    assert 1e-3 < f < 10
    top = cp.am01_cloud("KCl", GJ1214B["Teq"], GJ1214B["mp_mearth"],
                        GJ1214B["rp_rearth"], 2.9, 1.9, f, kzz).P_top
    assert top == pytest.approx(P_req, rel=0.5)


def test_am01_inverse_round_trip():
    """AM01 cloud -> PLATON Mie arguments -> AM01 terms recovers f_sed,
    the base mass fraction and (roughly) K_zz."""
    T_int, kap, mu, logZ, f_sed, Kzz = 60.0, 1e-2, 2.6, 2.0, 0.3, 1e9
    cl = cp.am01_cloud("KCl", GJ1214B["Teq"], GJ1214B["mp_mearth"], GJ1214B["rp_rearth"],
                       mu, logZ, f_sed, Kzz, T_int=T_int, kappa_ir=kap)
    assert np.isfinite(cl.P_base)
    kw = cp.platon_mie_kwargs(cl, sigma_g=2.0)
    T_b = cp.guillot_tp(np.array([cl.P_base]), GJ1214B["Teq"],
                        cp.gravity(GJ1214B["mp_mearth"], GJ1214B["rp_rearth"]), T_int, kap)
    inv = cp.am01_inverse("KCl", [np.log10(kw["number_density"])],
                          [np.log10(kw["part_size"])], [kw["frac_scale_height"]],
                          [np.log10(kw["cloudtop_pressure"])], T_b, mu,
                          GJ1214B["mp_mearth"], GJ1214B["rp_rearth"], logZ=logZ,
                          ln_sigma=np.log(2.0))
    assert inv["f_sed"][0] == pytest.approx(f_sed, rel=1e-9)
    assert inv["q_over_available"][0] == pytest.approx(1.0, rel=1e-6)
    assert inv["Kzz_cgs"][0] == pytest.approx(Kzz, rel=0.3)


# --- driver: extra spectra and offsets ----------------------------------

def _write(path, wave):
    with open(path, "w") as f:
        f.write("wave_um,wave_err_um,depth_ppm,depth_err_ppm\n")
        for w in wave:
            f.write(f"{w},0.01,1000,20\n")


def test_load_spectrum_orders_segments_and_offsets(tmp_path):
    comb = tmp_path / "X_b" / "combined"
    comb.mkdir(parents=True)
    _write(comb / "combined_nrs1_transmission_spectrum.csv", [3.0, 3.1, 3.2])
    _write(comb / "combined_nrs2_transmission_spectrum.csv", [4.0, 4.1])
    soss = tmp_path / "soss.csv"
    _write(soss, [0.9, 1.0, 1.1, 1.2])
    prism = tmp_path / "nirspec.csv"
    _write(prism, [2.0])
    bins, depth, err, segs = rp.load_spectrum(tmp_path, "X_b",
                                              [("g235", str(prism)), ("soss", str(soss))])
    assert [s[0] for s in segs] == ["soss", "g235", "nrs1", "nrs2"]
    assert segs[-1][2] == len(depth) == 10
    assert np.all(np.diff(bins.mean(axis=1)) > 0)
    assert depth[0] == pytest.approx(1e-3) and err[0] == pytest.approx(2e-5)
    offs = rp.transit_offsets(segs)
    assert set(offs) == {"offset_soss", "offset_g235", "offset_nrs2"}
    assert rp.segment(segs, "nrs1") == (5, 8)
    assert rp.segment(segs, "miri") == (0, 0)


def test_parse_mie_species():
    assert rp.parse_mie_species("KCl") == ("KCl", None)
    assert rp.parse_mie_species("n=1.47,logk=-5") == (None, (1.47, -5.0))


def test_background_summary_counts_the_dominant_gas():
    gases = ["H2O", "N2", "H2-He"]
    vmrs = np.array([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1], [0.1, 0.5, 0.4], [0.05, 0.05, 0.9]])
    out = rp.background_summary(vmrs, gases)
    assert out["p_dominant"]["H2-He"] == pytest.approx(0.5)
    assert out["p_dominant"]["H2O"] == pytest.approx(0.25)
    assert out["p_H2He_above_half"] == pytest.approx(0.5)


# --- scaled vs clipped features -----------------------------------------

def test_template_test_tells_scaling_from_clipping():
    md = pytest.importorskip("muting_diagnosis")
    rng = np.random.default_rng(3)
    n = 150
    t = np.abs(rng.standard_normal(n)) ** 2 * 100e-6 + 0.002
    mask = np.arange(n) >= 70
    err = np.full(n, 15e-6)
    scaled = 0.002 + 0.3 * (t - t.mean()) + 20e-6 * mask + rng.normal(0, 15e-6, n)
    clipped = (0.002 + np.maximum(t - np.percentile(t, 70), 0) + 20e-6 * mask
               + rng.normal(0, 15e-6, n))
    s = md.template_test(scaled, err, t, mask)
    c = md.template_test(clipped, err, t, mask)
    assert s["delta_bic_clip_minus_scale"] < 0
    assert s["scale_b"] == pytest.approx(0.3, abs=0.05)
    assert c["delta_bic_clip_minus_scale"] > 10


def test_chromatic_scaling_separates_mu_from_blue_muting():
    """mu scales features equally in every segment; small-particle aerosols
    mute the blue (SOSS) segment more than G395H."""
    md = pytest.importorskip("muting_diagnosis")
    rng = np.random.default_rng(5)
    n = 240
    t = np.abs(rng.standard_normal(n)) ** 2 * 100e-6 + 0.002
    soss, nrs1, nrs2 = (np.arange(n) < 100), (np.arange(n) >= 100) & (np.arange(n) < 170), \
        np.arange(n) >= 170
    err = np.full(n, 10e-6)
    tc = t - t.mean()
    uniform = 0.002 + 0.3 * tc + 15e-6 * nrs2 - 10e-6 * soss + rng.normal(0, 10e-6, n)
    blue = (0.002 + np.where(soss, 0.08, 0.3) * tc + 15e-6 * nrs2 - 10e-6 * soss
            + rng.normal(0, 10e-6, n))
    u = md.template_test(uniform, err, t, [nrs1, soss, nrs2])
    b = md.template_test(blue, err, t, [nrs1, soss, nrs2])
    assert u["chromatic_dchi2"] < 12          # chi2 with 2 dof: consistent
    assert b["chromatic_dchi2"] > 50
    assert b["scale_b_segments"][1] == pytest.approx(0.08, abs=0.03)


def test_condensate_only_hypothesis_moves_flat_spectra_to_high_mu():
    """A flat-spectrum posterior (low Z with a high deck, or high Z with any
    deck): forbidding decks above the condensate reach removes the H2-rich
    arm, so B_mu rises and B_cond < 1; no restriction gives B_cond = 1."""
    md = pytest.importorskip("muting_diagnosis")
    rng = np.random.default_rng(0)
    n = 20000
    arm = rng.random(n) < 0.5
    lz = np.where(arm, rng.uniform(-1, 1.5, n), rng.uniform(2.0, 3.0, n))
    lp = np.where(arm, rng.uniform(-1, 1, n), rng.uniform(-1, 8, n))   # log10 Pa
    p_high = lambda z: (np.asarray(z) >= 1.8).astype(float)
    free = md.deck_hypothesis(lz, lp, p_high)
    assert free["B_cond"] == pytest.approx(1.0, abs=0.02)
    reach = np.full(len(md.LOGZ_GRID), 3.0)   # no condensate cloud above 10 mbar
    cond = md.deck_hypothesis(lz, lp, p_high, reach)
    assert cond["B_cond"] < 1.0
    assert cond["B_mu"] > 10 * free["B_mu"]
