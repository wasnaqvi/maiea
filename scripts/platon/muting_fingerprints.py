"""Same G395H feature amplitude, different physics: muting fingerprints.

    platon-python muting_fingerprints.py TOI_270_d            # one planet
    platon-python muting_fingerprints.py --all                # every planet
                                                              # with an eq run

Run on Fir (PLATON + its opacity data); a GPU is not needed, one
forward model takes well under a second on CPU. Writes
~/scratch/platon/fingerprints/<slug>.npz, which plot_muting.py and
muting_diagnosis.py --fingerprints read on the Mac.

For one planet it builds a clear, H2-rich reference atmosphere (isothermal
at the equilibrium retrieval's median T, logZ = --logZ, C/O 0.55) and then
mutes it by each mechanism below until the peak-to-peak depth over G395H
(2.87-5.18 um) is --amplitude (default 0.3) of the clear one:

  mu_dilution  absorber VMRs held fixed, H2-He swapped for N2: a pure
               scale-height change -- every band shrinks by the same
               factor ("symmetric squish"), continuum included.
  metallicity  equilibrium logZ raised: mu rises AND the chemistry moves
               (CO2 grows fastest with Z, Moses et al. 2013).
  grey_deck    an opaque deck rises: the windows are cut first and only
               the strongest band cores survive ("clipping").
  patchy       an opaque deck at the top of the grid over a fraction f
               of the limb (Line & Parmentier 2016): D = f D_flat +
               (1-f) D_clear, which scales features like mu_dilution.
  haze         a Rayleigh-slope (lambda^-4) haze: mutes SOSS long before
               G395H; matching G395H leaves the blue end a steep slope.
  mie_KCl      an Ackerman & Marley KCl cloud (cloud_physics.am01_cloud)
               with f_sed lowered: large particles, nearly grey.
  tholin       Titan-tholin haze of 0.1 um particles (LX-MIE indices):
               non-grey, with the tholin absorption near 3 and 4.6 um.
  water_ice    (T_eq < 450 K) 1 um water-ice particles: the 3.1 um ice
               band sits under the H2O/CH4 features.

It also writes the clear reference binned onto the planet's own G395H
channels (template_*), which muting_diagnosis.py uses to ask whether the
observed features look scaled (mu or patchy clouds) or clipped (a uniform
deck) relative to a clear atmosphere -- the Benneke & Seager (2013)
diagnostic, d(depth)/d(ln opacity) constant vs broken.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cloud_physics as cp  # noqa: E402
from retrieve_patchwork import DEFAULT_PARAMS, load_planet, load_spectrum  # noqa: E402

G395H = (2.87e-6, 5.18e-6)
TRACE = ("H2O", "CH4", "CO2", "CO", "NH3")
N_GRID = 41


def r100_bins(lo=0.6e-6, hi=5.2e-6, R=100):
    edges = [lo]
    while edges[-1] < hi:
        edges.append(edges[-1] * (1 + 1.0 / R))
    edges = np.array(edges)
    return np.column_stack([edges[:-1], edges[1:]])


def amplitude(wl, depth):
    sel = (wl >= G395H[0]) & (wl <= G395H[1])
    return float(np.ptp(depth[sel]))


class Planet:
    def __init__(self, slug, params_csv, platon_root, logZ_ref, co_ref=0.55):
        from platon.constants import AU, M_earth, R_earth, R_sun
        self.row = load_planet(params_csv, slug)
        self.slug = slug
        self.Rs = float(self.row["rstar_rsun"]) * R_sun
        self.Rp = float(self.row["rp_rearth"]) * R_earth
        self.Mp = float(self.row["mp_mearth"]) * M_earth
        self.Teff = float(self.row["teff_k"])
        self.Teq = self.Teff * np.sqrt(self.Rs / (2 * float(self.row["a_au"]) * AU))
        eq = Path(platon_root) / slug / "eq" / "summary.json"
        self.eq = json.loads(eq.read_text())["params"] if eq.exists() else None
        self.T = self.eq["T"]["median"] if self.eq else 0.8 * self.Teq
        self.logZ, self.co = logZ_ref, co_ref


def calculator(bins):
    from platon.transit_depth_calculator import TransitDepthCalculator
    calc = TransitDepthCalculator()
    calc.change_wavelength_bins(bins)
    return calc


def run(calc, pl, full=False, **kw):
    from platon.TP_profile import Profile
    args = dict(logZ=pl.logZ, CO_ratio=pl.co, T_star=pl.Teff)
    args.update(kw)
    wl, depth, info = calc.compute_depths(Profile.isothermal(pl.T), pl.Rs, pl.Mp,
                                          pl.Rp, full_output=True, **args)
    return (np.asarray(wl), np.asarray(depth), info) if full else \
        (np.asarray(wl), np.asarray(depth))


def kappa_at(info, P_target=100.0):
    """ln absorption coefficient at the layer nearest P_target (Pa), on
    PLATON's native wavelength grid: the opacity rank of each wavelength."""
    k = np.asarray(info["absorption_coeff_atm"])
    P = np.asarray(info["P_profile"])
    if k.shape[0] != len(P):
        k = k.T
    i = int(np.argmin(np.abs(np.log(P) - np.log(P_target))))
    return np.log(np.maximum(k[i], 1e-99))


def mechanisms(pl, clear_info):
    """name -> (parameter grid, kwargs(parameter), label of the parameter)."""
    P = np.asarray(clear_info["P_profile"])
    i = int(np.argmin(np.abs(np.log(P) - np.log(100.0))))
    ab = clear_info["atm_abundances"]
    trace = {g: float(ab[g][i]) for g in TRACE if g in ab}
    x_tr = sum(trace.values())

    def dilute(x_n2):
        gases = list(trace) + ["N2", "H2-He"]
        vmrs = list(trace.values()) + [x_n2, 1.0 - x_tr - x_n2]
        return dict(logZ=None, CO_ratio=None, gases=gases, vmrs=vmrs)

    mech = {
        "mu_dilution": (np.linspace(0.0, 0.98 - x_tr, N_GRID), dilute, "x_N2"),
        "metallicity": (np.linspace(pl.logZ, 3.0, N_GRID),
                        lambda z: dict(logZ=z), "logZ"),
        "grey_deck": (np.linspace(8.0, -3.9, N_GRID),
                      lambda lp: dict(cloudtop_pressure=10.0 ** lp), "log10 P_deck (Pa)"),
        "patchy": (np.linspace(0.0, 1.0, N_GRID),
                   lambda f: dict(cloudtop_pressure=10.0 ** -3.9, cloud_fraction=f),
                   "cloud_fraction"),
        "haze": (np.linspace(0.0, 12.0, N_GRID),
                 lambda s: dict(scattering_factor=10.0 ** s, scattering_slope=4),
                 "log10 scattering_factor"),
        "tholin": (np.linspace(0.0, 16.0, N_GRID),
                   lambda n: dict(ri="Titan_tholin", part_size=1e-7, part_size_std=0.5,
                                  frac_scale_height=1.0, number_density=10.0 ** n,
                                  cloudtop_pressure=1e4),
                   "log10 n (m^-3) at 0.1 bar"),
    }
    mu_ref = float(np.asarray(clear_info["mu_profile"]).mean())
    mp, rp = float(pl.row["mp_mearth"]), float(pl.row["rp_rearth"])

    def kcl(log_fsed):
        cl = cp.am01_cloud("KCl", pl.Teq, mp, rp, mu_ref, pl.logZ,
                           10.0 ** log_fsed, Kzz_cgs=1e9)
        if not np.isfinite(cl.P_base):
            raise ValueError("no KCl cloud base")
        kw = cp.platon_mie_kwargs(cl)
        kw["cloudtop_pressure"] = min(kw["cloudtop_pressure"], 1e8)
        return kw
    mech["mie_KCl"] = (np.linspace(1.0, -2.5, N_GRID), kcl, "log10 f_sed")
    if pl.Teq < 450:
        mech["water_ice"] = (np.linspace(0.0, 14.0, N_GRID),
                             lambda n: dict(ri="H2O_s", part_size=1e-6, part_size_std=0.5,
                                            frac_scale_height=0.3,
                                            number_density=10.0 ** n,
                                            cloudtop_pressure=1e4),
                             "log10 n (m^-3) at 0.1 bar")
    return mech, trace


def match(calc, pl, grid, make, target):
    """Spectrum whose G395H amplitude is closest to target (absolute ppm),
    refined by linear interpolation between the bracketing grid points."""
    amps, specs, ok = [], [], []
    for p in grid:
        try:
            wl, d = run(calc, pl, **make(p))
        except Exception as exc:  # outside PLATON's grids, etc.
            amps.append(np.nan); specs.append(None); ok.append(False)
            last_err = repr(exc)
            continue
        amps.append(amplitude(wl, d)); specs.append(d); ok.append(True)
    amps = np.array(amps)
    if not np.any(ok):
        return None, {"error": last_err}
    j = int(np.nanargmin(np.abs(amps - target)))
    p_best = grid[j]
    for k in (j - 1, j):  # bracket the target and interpolate the parameter
        if 0 <= k < len(grid) - 1 and ok[k] and ok[k + 1] and \
                (amps[k] - target) * (amps[k + 1] - target) <= 0 and amps[k] != amps[k + 1]:
            p_best = grid[k] + (target - amps[k]) * (grid[k + 1] - grid[k]) / (amps[k + 1] - amps[k])
            break
    try:
        wl, d = run(calc, pl, **make(p_best))
    except Exception:
        p_best, d = grid[j], specs[j]
    return d, {"param": float(p_best), "amplitude": amplitude(wl, d),
               "grid": grid.tolist(), "grid_amplitude": amps.tolist()}


def fingerprint(slug, args):
    pl = Planet(slug, args.params, args.platon_root, args.logZ)
    bins = r100_bins()
    calc = calculator(bins)
    wl, clear, info = run(calc, pl, full=True)
    A_clear = amplitude(wl, clear)
    target = args.amplitude * A_clear
    mech, trace = mechanisms(pl, info)
    out = {"wavelength_m": wl, "bins_m": bins, "clear": clear,
           "native_wavelength_m": np.asarray(info["unbinned_wavelengths"])[::10],
           "native_clear": np.asarray(info["unbinned_depths"])[::10],
           "ln_kappa_1mbar": kappa_at(info)[::10]}
    meta = {"planet": pl.row["pl_name"], "slug": slug, "T_K": pl.T, "Teq_K": pl.Teq,
            "logZ_ref": pl.logZ, "CO_ref": pl.co, "amplitude_target": args.amplitude,
            "A_clear_ppm": 1e6 * A_clear, "trace_vmr_1mbar": trace,
            "mu_clear": float(np.asarray(info["mu_profile"]).mean()), "mechanisms": {}}
    for name, (grid, make, label) in mech.items():
        d, m = match(calc, pl, grid, make, target)
        m["param_label"] = label
        meta["mechanisms"][name] = m
        if d is None:
            print(f"  {name:12s} failed: {m['error']}")
            continue
        out[name] = d
        try:  # native resolution of the matched model, for the opacity diagram
            _, _, inf = run(calc, pl, full=True, **make(m["param"]))
            out[f"native_{name}"] = np.asarray(inf["unbinned_depths"])[::10]
        except Exception:
            pass
        print(f"  {name:12s} {label} = {m['param']:.3g}: G395H amplitude "
              f"{m['amplitude'] / A_clear:.2f} of clear")

    # The clear reference on the planet's own G395H channels.
    try:
        extras = [tuple(e.split("=", 1)) for e in args.extra]
        dbins, depth, err, segs = load_spectrum(Path(args.root), slug, extras)
        tcalc = calculator(dbins)
        if pl.eq:  # the eq median atmosphere without its clouds
            ref = dict(logZ=pl.eq["logZ"]["median"], CO_ratio=pl.eq["CO_ratio"]["median"])
        else:
            ref = {}
        _, tdepth = run(tcalc, pl, **ref)
        out.update(template_bins_m=dbins, template_depth=tdepth, data_depth=depth,
                   data_err=err, segments=np.array([[s, e] for _, s, e in segs]),
                   segment_labels=np.array([lab for lab, _, _ in segs]))
        meta["template_reference"] = ref or "logZ_ref"
    except SystemExit as exc:
        meta["template_error"] = str(exc)
    return out, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("slugs", nargs="*")
    ap.add_argument("--all", action="store_true", help="every planet with an eq run")
    ap.add_argument("--root", default=os.path.expanduser("~/scratch/patchwork"))
    ap.add_argument("--platon-root", default=os.path.expanduser("~/scratch/platon"))
    ap.add_argument("--params", default=str(DEFAULT_PARAMS))
    ap.add_argument("--out", default=os.path.expanduser("~/scratch/platon/fingerprints"))
    ap.add_argument("--logZ", type=float, default=1.0,
                    help="reference metallicity (log10 x solar) of the clear atmosphere")
    ap.add_argument("--extra", action="append", default=[], metavar="LABEL=PATH",
                    help="also bin the clear template onto this spectrum (e.g. "
                         "soss=<csv>), for the chromatic scaling test; one planet")
    ap.add_argument("--amplitude", type=float, default=0.3,
                    help="target G395H peak-to-peak as a fraction of the clear one")
    args = ap.parse_args()
    slugs = args.slugs
    if args.all:
        slugs = sorted(p.parent.parent.name for p in
                       Path(args.platon_root).glob("*/eq/summary.json"))
    if not slugs:
        sys.exit("give slugs or --all")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for slug in slugs:
        print(f"=== {slug}")
        try:
            arrays, meta = fingerprint(slug, args)
        except SystemExit as exc:
            print(f"  skipped: {exc}")
            continue
        np.savez_compressed(out / f"{slug}.npz", meta=json.dumps(meta), **arrays)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
