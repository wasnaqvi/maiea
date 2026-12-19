"""Equilibrium vs photochemistry: the kinetics grid against the G395H data.

    platon-python photochem_spectra.py TOI_270_d
    platon-python photochem_spectra.py --all          # every planet with a grid

Runs on Fir in the PLATON environment (photochem_spectra.sbatch, one GPU)
after photochem_grid.py. For every model of a planet's grid it computes
two PLATON transit spectra on the planet's own channels, from the same
pressure-temperature profile:

    diseq  the Photochem steady state (vertical mixing + photochemistry,
           or mixing alone for the UV-off models)
    eq     the chemical-equilibrium abundances Photochem returns for the
           same profile

so the only difference between a pair is the chemistry, and the
opacities are those of the PLATON retrievals. Every spectrum is fitted to
the data the way Alderson et al. (2026, arXiv:2612.27513) fit their
PICASO/KINETICS grid: R_p free (at 1 bar), the NRS2 offset free
(analytic, added to the NRS2 model as in PLATON), and an opaque grey
deck chosen from DECKS_BAR (or none). Errors are the data errors plus,
in quadrature, the median error_excess of the planet's PLATON
equilibrium retrieval, so a chi^2 near the number of points means a good
fit and the comparisons are not inflated by the underestimated errors.

BIC = chi^2 + k ln n, with k counting R_p, the offset and the grid axes
the family spans: eq 4 (+ logZ, T_int), diseq 5 (+ K_zz); a deck adds 1.
Delta BIC = BIC(diseq) - BIC(eq) < -6 favours disequilibrium, > 6
equilibrium (Kass & Raftery 1995).

For each disequilibrium model it also measures what photochemistry adds
that G395H could see: the SO2 band (4.05 um) as the depth difference
with and without SO2 opacity, its peak in ppm and its S/N on the
planet's channels, sqrt(sum (delta / sigma)^2).

Outputs, <grid root>/<slug>/:
  fits.json     per model and chemistry: chi^2 per deck, best deck, R_p,
                offset, BIC; the family-level comparison; SO2 band
  spectra.npz   data, errors, segments and, per model and chemistry, the
                best-fit spectrum on the channels and on an R = 300 grid
                over 2.8-5.2 um (for the figures)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from retrieve_patchwork import DEFAULT_PARAMS, load_planet, load_spectrum, segment  # noqa: E402

DEFAULT_GRID = Path.home() / "scratch" / "photochem"
DEFAULT_PLATON = Path.home() / "scratch" / "platon"
DEFAULT_DATA = Path.home() / "scratch" / "patchwork"
DECKS_BAR = (None, 1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5)   # None: clear
K_EQ, K_DISEQ = 4, 5
SO2_BAND_UM = (3.95, 4.15)
FINE_R = 300
# PLATON's default opacities lack C2H2, a photochemical product
EXTRA_OPACITIES = ("C2H2",)


def fine_bins(lo=2.8e-6, hi=5.2e-6, R=FINE_R):
    edges = [lo]
    while edges[-1] < hi:
        edges.append(edges[-1] * (1 + 1.0 / R))
    edges = np.array(edges)
    return np.column_stack([edges[:-1], edges[1:]])


def load_model(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def platon_abundances(model, which, species_known, P_pa):
    """species -> VMR on PLATON's layers (P_pa ascending), interpolated in
    log VMR vs log P; held constant beyond the model's pressure range."""
    P_m = np.asarray(model["pressure_bar"], float) * 1e5
    order = np.argsort(P_m)
    lp = np.log10(P_m[order])
    mix = model["mix" if which == "diseq" else "mix_eq"]
    out = {}
    for i, sp in enumerate(model["species"]):
        sp = str(sp)
        if sp not in species_known:
            continue
        v = np.asarray(mix[i], float)[order]
        if not np.any(v > 0):
            continue
        lv = np.log10(np.maximum(v, 1e-30))
        out[sp] = 10.0 ** np.interp(np.log10(P_pa), lp, lv)
    return out


def profile_temperatures(model, P_pa, T_min, T_max):
    P_m = np.asarray(model["pressure_bar"], float) * 1e5
    order = np.argsort(P_m)
    T = np.interp(np.log10(P_pa), np.log10(P_m[order]), np.asarray(model["temperature"])[order])
    return np.clip(T, T_min, T_max)


def chi2_offset(model, data, w, seg2):
    """chi^2 with the NRS2 offset solved analytically (added to the model)."""
    r = data - model
    off = 0.0
    s, e = seg2
    if e > s:
        off = float(np.sum(w[s:e] * r[s:e]) / np.sum(w[s:e]))
        r = r.copy()
        r[s:e] -= off
    return float(np.sum(w * r ** 2)), off


class Fitter:
    def __init__(self, planet_row, bins, depth, err, segments, excess):
        from platon.constants import M_earth, R_earth, R_sun
        from platon.TP_profile import _default_pressures
        from platon.transit_depth_calculator import TransitDepthCalculator
        from platon._atmosphere_solver import get_species_names
        self.Rs = float(planet_row["rstar_rsun"]) * R_sun
        self.Rp0 = float(planet_row["rp_rearth"]) * R_earth
        self.Mp = float(planet_row["mp_mearth"]) * M_earth
        self.Teff = float(planet_row["teff_k"])
        self.depth, self.err = depth, np.sqrt(err ** 2 + excess ** 2)
        self.w = 1.0 / self.err ** 2
        self.seg2 = segment(segments, "nrs2")
        from platon._atmosphere_solver import DEFAULT_OPACITIES
        opac = tuple(DEFAULT_OPACITIES) + EXTRA_OPACITIES
        self.calc = TransitDepthCalculator(include_opacities=opac)
        self.calc.change_wavelength_bins(bins)
        self.fine = TransitDepthCalculator(include_opacities=opac)
        self.fine.change_wavelength_bins(fine_bins())
        self.P = np.asarray(_default_pressures(), float)
        self.known = set(get_species_names())
        atm = self.calc.atm
        self.T_min, self.T_max = float(atm.min_temperature), float(atm.max_temperature)
        self.P_min, self.P_max = float(atm.P_grid.min()), float(atm.P_grid.max())

    def depths(self, calc, prof, ab, Rp, deck_bar, zero=()):
        P_c = np.inf if deck_bar is None else float(np.clip(deck_bar * 1e5, self.P_min * 1.001,
                                                             self.P_max))
        wl, d = calc.compute_depths(prof, self.Rs, self.Mp, Rp, logZ=None, CO_ratio=None,
                                    custom_abundances=ab, cloudtop_pressure=P_c,
                                    T_star=self.Teff, add_H_minus_absorption=False,
                                    zero_opacities=list(zero))[:2]  # (wl, depths, info)
        return np.asarray(wl), np.asarray(d, float)

    def fit_deck(self, prof, ab, deck_bar):
        from scipy.optimize import minimize_scalar

        def f(x):
            try:
                _, d = self.depths(self.calc, prof, ab, x * self.Rp0, deck_bar)
            except Exception:
                return 1e30
            return chi2_offset(d, self.depth, self.w, self.seg2)[0]
        res = minimize_scalar(f, bounds=(0.75, 1.25), method="bounded",
                              options=dict(xatol=2e-5))
        _, d = self.depths(self.calc, prof, ab, res.x * self.Rp0, deck_bar)
        chi2, off = chi2_offset(d, self.depth, self.w, self.seg2)
        return dict(chi2=chi2, Rp_over_cat=float(res.x), offset_ppm=1e6 * off), d

    def so2_band(self, prof, ab, Rp, deck_bar, wl_f, d_f):
        """The SO2 4.05 um band: depth with minus without SO2 opacity."""
        _, d = self.depths(self.calc, prof, ab, Rp, deck_bar)
        _, d_no = self.depths(self.calc, prof, ab, Rp, deck_bar, zero=("SO2",))
        _, d_no_f = self.depths(self.fine, prof, ab, Rp, deck_bar, zero=("SO2",))
        delta = d - d_no
        band = (wl_f * 1e6 >= SO2_BAND_UM[0]) & (wl_f * 1e6 <= SO2_BAND_UM[1])
        return dict(peak_ppm_fine=float(1e6 * np.max(d_f[band] - d_no_f[band])) if band.any() else 0.0,
                    snr_channels=float(np.sqrt(np.sum((delta / self.err) ** 2))),
                    peak_ppm_channels=float(1e6 * np.max(delta))), d_no_f

    def fit(self, model, which):
        from platon.TP_profile import Profile
        prof = Profile(self.P, profile_temperatures(model, self.P, self.T_min, self.T_max))
        ab = platon_abundances(model, which, self.known, self.P)
        decks, best, best_d = {}, None, None
        for deck in DECKS_BAR:
            r, d = self.fit_deck(prof, ab, deck)
            key = "clear" if deck is None else f"{np.log10(deck):+.0f}"
            decks[key] = r
            if best is None or r["chi2"] < decks[best]["chi2"]:
                best, best_d = key, d
        deck_bar = None if best == "clear" else 10.0 ** float(best)
        r = decks[best]
        Rp = r["Rp_over_cat"] * self.Rp0
        out = dict(decks=decks, best_deck=best, chi2=r["chi2"], chi2_clear=decks["clear"]["chi2"],
                   Rp_over_cat=r["Rp_over_cat"], offset_ppm=r["offset_ppm"])
        wl_f, d_f = self.depths(self.fine, prof, ab, Rp, deck_bar)
        spec = dict(channels=best_d, fine=d_f)
        if which == "diseq" and "SO2" in ab:
            out["so2"], spec["fine_noSO2"] = self.so2_band(prof, ab, Rp, deck_bar, wl_f, d_f)
            Rp_c = decks["clear"]["Rp_over_cat"] * self.Rp0
            _, d_c = self.depths(self.fine, prof, ab, Rp_c, None)
            out["so2_clear"], _ = self.so2_band(prof, ab, Rp_c, None, wl_f, d_c)
        return out, spec, wl_f


def family_best(fits, n, which, filt=lambda m: True, clear_only=False):
    """Lowest-BIC model of one chemistry family among models passing filt."""
    k0 = K_EQ if which == "eq" else K_DISEQ
    best = None
    for mid, f in fits.items():
        if which not in f or not filt(f["params"]):
            continue
        c = f[which]
        chi2 = c["chi2_clear"] if clear_only else c["chi2"]
        k = k0 + (0 if clear_only or c["best_deck"] == "clear" else 1)
        bic = chi2 + k * np.log(n)
        if best is None or bic < best["bic"]:
            best = dict(model=mid, chi2=chi2, k=k, bic=float(bic),
                        deck="clear" if clear_only else c["best_deck"])
    return best


def compare(fits, n, logZs):
    """Family comparisons: overall, clear only, per metallicity, and
    photolysis on vs off at the UV-off K_zz. Only models that reached steady
    state count as photochemistry; their equilibrium abundances, which do
    not depend on convergence, all count."""
    ok = lambda p: p.get("converged", True)
    uv = lambda p: p["uv"] and ok(p)
    out = {}
    for label, clear in (("best", False), ("clear", True)):
        e = family_best(fits, n, "eq", clear_only=clear)
        d = family_best(fits, n, "diseq", uv, clear_only=clear)
        out[label] = dict(eq=e, diseq=d, delta_bic=(d["bic"] - e["bic"]) if e and d else None)
    per_z = {}
    for z in logZs:
        at = lambda p, z=z: abs(p["logZ"] - z) < 1e-6
        e = family_best(fits, n, "eq", at)
        d = family_best(fits, n, "diseq", lambda p, z=z: at(p) and uv(p))
        per_z[f"{z:+.1f}"] = dict(eq=e, diseq=d,
                                  delta_bic=(d["bic"] - e["bic"]) if e and d else None)
    out["per_logZ"] = per_z
    noUV = [f for f in fits.values() if not f["params"]["uv"]]
    if noUV:
        kzz = noUV[0]["params"]["logKzz"]
        on = family_best(fits, n, "diseq", lambda p: p["uv"] and abs(p["logKzz"] - kzz) < 1e-6)
        off = family_best(fits, n, "diseq", lambda p: not p["uv"] and ok(p))
        out["photolysis"] = dict(logKzz=kzz, uv_on=on, uv_off=off,
                                 delta_bic=(on["bic"] - off["bic"]) if on and off else None)
    return out


def run_planet(slug, args):
    gdir = Path(args.grid) / slug
    models = sorted(gdir.glob("Z*.npz"))
    if not models:
        print(f"{slug}: no grid models in {gdir}")
        return
    done = gdir / "fits.json"
    if done.exists() and not args.force:
        # redo when the grid changed since (a pilot, or models added later)
        prev = json.loads(done.read_text()).get("models", {})
        if (len(prev) == len(models)
                and done.stat().st_mtime >= max(p.stat().st_mtime for p in models)):
            print(f"{slug}: fits.json is current (--force to redo)")
            return
    row = load_planet(args.params, slug)
    bins, depth, err, segments = load_spectrum(args.data, slug)
    eqs = Path(args.platon_root) / slug / "eq" / "summary.json"
    excess = json.loads(eqs.read_text())["params"]["error_excess"]["median"] if eqs.exists() else 0.0
    fit = Fitter(row, bins, depth, err, segments, excess)
    fits, spectra, wl_f = {}, {}, None
    for path in models:
        m = load_model(path)
        mid = path.stem
        params = dict(logZ=float(m["logZ"]), logKzz=float(m["logKzz"]), Tint=float(m["Tint"]),
                      uv=bool(m["uv"]), converged=bool(m["converged"]))
        rec = dict(params=params)
        for which in ("eq", "diseq"):
            try:
                r, spec, wl_f = fit.fit(m, which)
            except Exception as exc:
                rec[which + "_error"] = repr(exc)
                continue
            rec[which] = r
            for k, v in spec.items():
                spectra[f"{mid}|{which}|{k}"] = v
        fits[mid] = rec
        e, d = rec.get("eq", {}), rec.get("diseq", {})
        print(f"{slug} {mid}: chi2 eq {e.get('chi2', np.nan):.1f} ({e.get('best_deck')}) "
              f"diseq {d.get('chi2', np.nan):.1f} ({d.get('best_deck')}) "
              f"SO2 S/N {d.get('so2', {}).get('snr_channels', np.nan):.2f}", flush=True)
    n = len(depth)
    logZs = sorted({f["params"]["logZ"] for f in fits.values()})
    summary = dict(planet=row["pl_name"], slug=slug, n_data=n, error_excess=excess,
                   decks_bar=[d for d in DECKS_BAR], k_eq=K_EQ, k_diseq=K_DISEQ,
                   comparison=compare(fits, n, logZs), models=fits)
    (gdir / "fits.json").write_text(json.dumps(summary, indent=1))
    if wl_f is None:
        sys.exit(f"{slug}: every fit failed; see the *_error entries in {gdir / 'fits.json'}")
    wl = 1e6 * bins.mean(axis=1)
    np.savez_compressed(gdir / "spectra.npz", wl_um=wl, half_width_um=1e6 * (bins[:, 1] - bins[:, 0]) / 2,
                        depth=depth, err=err, err_fit=fit.err,
                        seg_labels=np.array([s[0] for s in segments]),
                        seg_ranges=np.array([[s[1], s[2]] for s in segments]),
                        wl_fine_um=1e6 * np.asarray(wl_f), **{k: np.asarray(v) for k, v in spectra.items()})
    c = summary["comparison"]
    print(f"{slug}: Delta BIC (diseq - eq) best {c['best']['delta_bic']:+.1f}, "
          f"clear {c['clear']['delta_bic']:+.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("slugs", nargs="*")
    ap.add_argument("--all", action="store_true", help="every planet with a grid")
    ap.add_argument("--grid", default=str(DEFAULT_GRID))
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--platon-root", default=str(DEFAULT_PLATON))
    ap.add_argument("--params", default=str(DEFAULT_PARAMS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    slugs = args.slugs
    if args.all:
        slugs = sorted(p.parent.name for p in Path(args.grid).glob("*/grid.json"))
    if not slugs:
        sys.exit("give slugs or --all")
    for slug in slugs:
        run_planet(slug, args)


if __name__ == "__main__":
    main()
