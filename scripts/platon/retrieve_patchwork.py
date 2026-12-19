"""PLATON 7 retrieval of one Patchwork G395H transmission spectrum.

    platon-python retrieve_patchwork.py L_98_59_d --mode eq
    platon-python retrieve_patchwork.py L_98_59_d --mode free

Run on a GPU node (retrieve_patchwork.sbatch), never a login node.

Input: the per-detector combined spectra the Patchwork combine step writes,
<root>/<slug>/combined/combined_{nrs1,nrs2}_transmission_spectrum.csv
(wave_um, wave_err_um = half bin width, depth_ppm, depth_err_ppm). Planet
and star come from scripts/patchwork/planet_params_v17.csv. (The Stage 6.5
corrected spectrum is not an input: it has no bin widths or detector split,
and stellar contamination belongs in the retrieval, not divided out first.)

Model choices, and why:
- NRS1 is the reference and NRS2 gets a fitted offset (`offset_nrs2`):
  the combine step only MEASURES the NRS1-NRS2 offset, it never applies it.
- `error_excess` (added in quadrature) is fitted: the combined spectra have
  chi2_red 1.5-2.9 against smooth models, so the quoted errors are too small
  and a retrieval that trusts them gives over-tight posteriors.
- Planet mass is fixed at the catalogue value; Rp is the radius at
  PLATON's 1 bar reference pressure, free over +-30%.
- Isothermal terminator, grey cloud top (log_cloudtop_P in Pa, up to 1e8 =
  effectively cloud-free).
- eq:   logZ (log10 x solar) and C/O in chemical equilibrium.
  free: constant log VMRs of --gases (default H2O CH4 CO2 CO NH3 SO2
        H2S), prior [-12, --vmr-max = -0.3], H2+He filling the rest.
        --tag noCH4 with CH4 left out of --gases gives the run whose
        evidence, against the full free run, tests CH4's detection.
  flat: featureless null -- cloud top at the top of PLATON's pressure grid
        (10^-3.9 Pa), so only Rp, the NRS2 offset and the error excess are
        fitted. ln B = ln Z(eq or free) - ln Z(flat) is the evidence for
        any atmospheric feature in the spectrum.
  clr:  the background-gas retrieval (Patchwork II). Centred-log-ratio
        priors (Benneke & Seager 2012; PLATON's add_gases_clr) over
        --gases plus --bg-gases (default N2 and H2-He): every gas gets the
        same prior and any of them may dominate, so the posterior on the
        H2-He fraction IS the constraint on the background. N2 is the
        spectrally silent heavy gas (Rayleigh only; PLATON 7 has no N2 CIA),
        so it raises mu without features. Reported: VMR posteriors, the
        H2-He fraction, the dominant gas per draw, mu.
  free --filler GAS: the free retrieval with another filler (N2, H2O,
        CO2); its evidence against the H2-He-filled run compares
        backgrounds. PLATON's "H2-He" is 2.300 amu (He/H2 = 0.167); its CIA
        uses 0.85/0.15 weights (misc/generate_CIA_files.py).
- Clouds (--clouds, eq/free/clr): grey (default; deck only), patchy (adds
  cloud_fraction, Line & Parmentier 2016 -- area-weighted clear + cloudy
  columns, which mimic a high mu), or mie (Mie particles above the deck:
  log_number_density, log_part_size, frac_scale_height; --mie-species
  KCl / ZnS / Na2S / MnS / Cr / H2O_s / Titan_tholin / C ... uses the
  LX-MIE refractive indices, n=<n>,logk=<log k> a constant index). With
  Mie the deck is the cloud base and frac_scale_height = 1/(1 + f_sed)
  maps the fit onto Ackerman & Marley (cloud_physics.am01_inverse).
- Patchwork II: --extra LABEL=PATH adds a spectrum (same CSV columns,
  e.g. NIRISS/SOSS order 1) with its own fitted offset_<LABEL>; NRS1
  stays the reference. Extras are placed before NRS1 (bluer data first).
- The mean molecular weight mu at 1 mbar is computed for posterior draws
  and reported, since mu is what the Patchwork population science uses.

Outputs in --out (default ~/scratch/platon/<slug>/<mode>[_haze]/):
result.pkl (PLATON RetrievalResult), posterior.npz (equal-weight
samples + names), models.npz (data, best fit and 1-sigma model band at
native resolution), summary.json (medians, 1-sigma, ln
evidence, chi2, mu), spectrum.pdf, corner.pdf, contrib.pdf. Refuses to overwrite an
existing result without --force.
"""
import argparse
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_PARAMS = HERE.parent / "patchwork" / "planet_params_v17.csv"
# The survey's free-retrieval gases (H2-He is appended as the filler).
FREE_GASES = "H2O,CH4,CO2,CO,NH3,SO2,H2S"
LOG_VMR_MIN = -12.0
MU_PRESSURE_PA = 100.0  # 1 mbar, where G395H transmission probes
CLOUD_SPECIES = ("KCl", "ZnS", "Na2S", "MnS", "Cr", "H2O_s")  # cloud_physics knows these
FLAT_LOG_CLOUDTOP_P = -3.9  # log10 Pa: just inside the top of PLATON's grid (1e-4 Pa;
                           # exactly -4 fails its bounds check by rounding)


def slugify(name):
    return name.replace(" ", "_").replace("-", "_").replace(".", "_")


def load_planet(params_csv, slug):
    with open(params_csv) as f:
        for row in csv.DictReader(f):
            if slugify(row["pl_name"]) == slug:
                return row
    sys.exit(f"{slug}: no row in {params_csv}")


def read_csv_spectrum(path):
    rows = [r for r in csv.reader(open(path)) if r and not r[0].startswith("#")]
    header, data = rows[0], np.array(rows[1:], dtype=float)
    col = {name: data[:, i] for i, name in enumerate(header)}
    return col


def load_spectrum(root, slug, extras=()):
    """Return bins (m), depths, errors (fractional) and the segments.

    Segments are (label, start, end) index ranges in the returned arrays:
    the --extra spectra first (bluest first), then nrs1 and nrs2."""
    parts = []
    for label, path in sorted(extras, key=lambda e: read_csv_spectrum(e[1])["wave_um"].min()):
        parts.append((label, read_csv_spectrum(path)))
    for det in ("nrs1", "nrs2"):
        p = Path(root) / slug / "combined" / f"combined_{det}_transmission_spectrum.csv"
        if not p.exists():
            sys.exit(f"missing {p}")
        parts.append((det, read_csv_spectrum(p)))
    segments, start = [], 0
    for label, c in parts:
        segments.append((label, start, start + len(c["wave_um"])))
        start += len(c["wave_um"])
    w = np.concatenate([c["wave_um"] for _, c in parts])
    hw = np.concatenate([c["wave_err_um"] for _, c in parts])
    depth = 1e-6 * np.concatenate([c["depth_ppm"] for _, c in parts])
    err = 1e-6 * np.concatenate([c["depth_err_ppm"] for _, c in parts])
    bins = 1e-6 * np.column_stack([w - hw, w + hw])
    return bins, depth, err, segments


def segment(segments, label):
    """(start, end) of a segment; (0, 0) if --wl-max removed all of it."""
    return next(((s, e) for lab, s, e in segments if lab == label), (0, 0))


def transit_offsets(segments):
    """Every segment but NRS1 (the reference) gets offset_<label>."""
    return {f"offset_{lab}": (s, e) for lab, s, e in segments if lab != "nrs1"}


def parse_mie_species(text):
    """'KCl' -> ('KCl', None); 'n=1.47,logk=-5' -> (None, (1.47, -5.0))."""
    if "=" not in text:
        return text, None
    kv = dict(part.split("=") for part in text.split(","))
    return None, (float(kv["n"]), float(kv["logk"]))


def use_named_aerosol(species, ln_sigma=0.5):
    """Make PLATON's retriever use a named LX-MIE condensate.

    CombinedRetriever builds ri = n - i 10^log_k from fit parameters and
    passes it to TransitDepthCalculator.compute_depths; named species
    (real, wavelength-dependent indices) are only accepted by the
    calculator. This wraps compute_depths so that whenever the retriever
    asks for Mie scattering, the named species is used instead of the
    placeholder index. Re-check after a PLATON upgrade."""
    from platon.transit_depth_calculator import TransitDepthCalculator as TDC
    if getattr(TDC.compute_depths, "_patchwork_species", None) == species:
        return
    original = getattr(TDC.compute_depths, "_patchwork_original", TDC.compute_depths)

    def compute_depths(self, *args, **kwargs):
        if kwargs.get("ri") is not None:
            kwargs["ri"] = species
            kwargs["part_size_std"] = ln_sigma
        return original(self, *args, **kwargs)

    compute_depths._patchwork_species = species
    compute_depths._patchwork_original = original
    TDC.compute_depths = compute_depths


def build_fit_info(retriever, planet, mode, segments, haze, gases,
                   log_vmr_max=-0.3, clouds="grey", mie=None,
                   filler="H2-He", bg_gases=("N2", "H2-He")):
    from platon.constants import R_sun, R_earth, M_earth, AU
    Rs = float(planet["rstar_rsun"]) * R_sun
    Rp = float(planet["rp_rearth"]) * R_earth
    Mp = float(planet["mp_mearth"]) * M_earth
    Teff = float(planet["teff_k"])
    Teq = Teff * np.sqrt(Rs / (2 * float(planet["a_au"]) * AU))
    T_hi = min(4000.0, 1.5 * Teq)
    T0 = min(max(0.8 * Teq, 110.0), T_hi - 1)

    offsets = transit_offsets(segments)
    common = dict(Rs=Rs, Mp=Mp, Rp=Rp, T=T0, log_cloudtop_P=4,
                  log_scatt_factor=0, error_excess=0, T_star=Teff,
                  transit_offsets=offsets)
    if clouds == "patchy":
        common["cloud_fraction"] = 0.5
    if clouds == "mie":
        species, const = mie
        n, log_k = const if const else (1.5, -5.0)  # placeholder when named
        common.update(log_number_density=8, log_part_size=-6,
                      frac_scale_height=0.5, n=n, log_k=log_k)
    if mode == "flat":
        common["log_cloudtop_P"] = FLAT_LOG_CLOUDTOP_P
        fit_info = retriever.get_default_fit_info(logZ=0, CO_ratio=0.53, **common)
    elif mode == "eq":
        fit_info = retriever.get_default_fit_info(logZ=1, CO_ratio=0.53, **common)
        fit_info.add_uniform_fit_param("logZ", -1, 3)
        fit_info.add_uniform_fit_param("CO_ratio", 0.05, 2.0)
    elif mode == "clr":
        fit_info = retriever.get_default_fit_info(logZ=None, CO_ratio=None,
                                                  fit_clr=True, **common)
        # Every gas, background included, under one symmetric prior; the
        # last gas's CLR is minus the sum of the others (PLATON). Draws
        # with any VMR below 1e-12 are rejected.
        fit_info.add_gases_clr([g for g in gases if g not in bg_gases]
                               + list(bg_gases), 10**LOG_VMR_MIN)
    else:
        fit_info = retriever.get_default_fit_info(logZ=None, CO_ratio=None,
                                                  fit_vmr=True, **common)
        # log VMR prior [-12, log_vmr_max] per gas. Draws whose gases sum
        # past 1 leave no filler and are rejected by PLATON.
        fit_info.add_gases_vmr([g for g in gases if g != filler] + [filler],
                               10**LOG_VMR_MIN, 10**log_vmr_max)

    # Rp is the radius at 1 bar; with the flat model's deck at 1e-4 Pa the
    # visible radius sits ~20 scale heights higher, so it needs room below.
    fit_info.add_uniform_fit_param("Rp", (0.4 if mode == "flat" else 0.7) * Rp,
                                   1.3 * Rp)
    if mode != "flat":
        fit_info.add_uniform_fit_param("T", 100, T_hi)
        fit_info.add_uniform_fit_param("log_cloudtop_P", -1, 8)
        if clouds == "patchy":
            fit_info.add_uniform_fit_param("cloud_fraction", 0, 1)
        if clouds == "mie":
            # Number density (m^-3) at the deck, geometric radius (m) and
            # particle scale height / gas scale height; fsh <= 1 is AM01's
            # f_sed >= 0.
            fit_info.add_uniform_fit_param("log_number_density", 0, 18)
            fit_info.add_uniform_fit_param("log_part_size", -7, -4.5)
            fit_info.add_uniform_fit_param("frac_scale_height", 0.05, 1.0)
    for name in offsets:
        fit_info.add_uniform_fit_param(name, -300e-6, 300e-6)
    fit_info.add_uniform_fit_param("error_excess", 0, 300e-6)
    if haze and mode != "flat":
        fit_info.add_uniform_fit_param("log_scatt_factor", -2, 6)
    return fit_info, Teq


def vmr_draws(names, samples, gases):
    """VMRs per posterior row for free/clr runs (filler or CLR background
    last, as PLATON orders them)."""
    from platon.combined_retriever import CombinedRetriever
    if any(n.startswith("clr_") for n in names):
        clr = samples[:, [names.index(f"clr_{g}") for g in gases[:-1]]]
        return np.array([CombinedRetriever.convert_clr_to_vmr(c) for c in clr])
    X = 10.0 ** samples[:, [names.index(f"log_{g}") for g in gases[:-1]]]
    return np.column_stack([X, 1.0 - X.sum(1)])


def background_summary(vmrs, gases):
    """What dominates the envelope: per gas, the posterior probability that
    it is the most abundant, and the H2-He fraction's quantiles."""
    dom = np.bincount(np.argmax(vmrs, axis=1), minlength=len(gases)) / len(vmrs)
    out = {"p_dominant": {g: float(p) for g, p in zip(gases, dom)}}
    if "H2-He" in gases:
        x = vmrs[:, gases.index("H2-He")]
        q = np.percentile(x, [2.5, 15.865, 50, 84.135, 97.5])
        out["x_H2He"] = dict(zip(("p2.5", "p16", "p50", "p84", "p97.5"),
                                 map(float, q)))
        out["p_H2He_above_half"] = float(np.mean(x > 0.5))
    return out


def mu_posterior(retriever, result, data, n_draws):
    """Mean molecular weight at MU_PRESSURE_PA for posterior draws.

    Re-evaluates the likelihood with ret_best_fit=True, which returns the
    full transit info dict (P_profile, mu_profile); this uses PLATON's
    private _make_ln_like, so re-check it after a PLATON upgrade."""
    ln_like = retriever._make_ln_like(data, result.fit_info, True, (), None, None)
    draws = result.equal_samples
    idx = np.random.default_rng(0).choice(len(draws), min(n_draws, len(draws)),
                                          replace=False)
    mus = []
    for params in draws[idx]:
        ret = ln_like(params, ret_best_fit=True)
        if np.isscalar(ret):
            continue
        info = ret[1]
        # mu_profile is on PLATON's full pressure grid, whose pressures are
        # full_TP_profile[0]; P_profile is only the layers above the cloud
        # deck / below the escape radius, so it is usually shorter.
        mu = np.asarray(info["mu_profile"])
        P = np.asarray(info["full_TP_profile"])[0]
        mus.append(float(np.interp(np.log(MU_PRESSURE_PA), np.log(P), mu)))
    return np.array(mus)


def summarize(samples, names):
    out = {}
    for i, name in enumerate(names):
        lo, med, hi = np.percentile(samples[:, i], [15.865, 50, 84.135])
        out[name] = {"median": float(med), "minus": float(med - lo),
                     "plus": float(hi - med)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("slug", help="target directory name, e.g. L_98_59_d")
    ap.add_argument("--mode", choices=["eq", "free", "flat", "clr"], default="eq")
    ap.add_argument("--root", default=os.path.expanduser("~/scratch/patchwork"))
    ap.add_argument("--params", default=str(DEFAULT_PARAMS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-live", type=int, default=1000)
    ap.add_argument("--n-eff", type=int, default=5000,
                    help="nautilus stopping point (effective posterior samples); "
                         "lower it for weakly constrained free retrievals")
    ap.add_argument("--haze", action="store_true",
                    help="also fit a Rayleigh-like scattering amplitude")
    ap.add_argument("--gases", default=FREE_GASES,
                    help="free mode: comma-separated gases to fit (H2-He fills)")
    ap.add_argument("--vmr-max", type=float, default=-0.3,
                    help="free mode: upper edge of each log10 VMR prior")
    ap.add_argument("--filler", default="H2-He",
                    help="free mode: the gas that fills the rest (H2-He, N2, H2O, CO2)")
    ap.add_argument("--bg-gases", default="N2,H2-He",
                    help="clr mode: background candidates added to --gases")
    ap.add_argument("--clouds", choices=["grey", "patchy", "mie"], default="grey",
                    help="grey deck (default), patchy deck (cloud_fraction), or "
                         "Mie particles above the deck")
    ap.add_argument("--mie-species", default="KCl",
                    help="--clouds mie: LX-MIE species (KCl, ZnS, Na2S, MnS, Cr, "
                         "H2O_s, Titan_tholin, C, ...) or n=<n>,logk=<log10 k>")
    ap.add_argument("--extra", action="append", default=[], metavar="LABEL=PATH",
                    help="another spectrum (CSV: wave_um, wave_err_um, depth_ppm, "
                         "depth_err_ppm) with its own offset_<LABEL>, e.g. "
                         "soss=.../soss_order1_transmission_spectrum.csv")
    ap.add_argument("--wl-max", type=float, default=None,
                    help="drop channels whose upper bin edge is redder than this (um); "
                         "a robustness test, always with --tag")
    ap.add_argument("--tag", default="",
                    help="suffix for the output directory, e.g. noCH4 -> <mode>_noCH4")
    ap.add_argument("--mu-draws", type=int, default=300)
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing result")
    ap.add_argument("--post-only", action="store_true",
                    help="reuse result.pkl: redo summary, mu and plots, no sampling")
    args = ap.parse_args()

    mie = parse_mie_species(args.mie_species) if args.clouds == "mie" else None
    if args.mode == "flat" and args.clouds != "grey":
        sys.exit("flat is the featureless null: no --clouds")
    if args.clouds == "mie" and args.haze:
        sys.exit("PLATON cannot fit parametric haze and Mie particles together")
    extras = [tuple(e.split("=", 1)) for e in args.extra]
    cloud_tag = {"grey": "", "patchy": "_patchy",
                 "mie": f"_mie{mie[0] or 'const'}" if mie else ""}[args.clouds]
    out = Path(args.out or os.path.expanduser(
        f"~/scratch/platon/{args.slug}/{args.mode}" + cloud_tag
        + (f"_bg{args.filler}" if args.mode == "free" and args.filler != "H2-He" else "")
        + ("_" + "+".join(lab for lab, _ in extras) if extras else "")
        + ("_haze" if args.haze else "") + (f"_{args.tag}" if args.tag else "")))
    have = (out / "result.pkl").exists()
    if args.post_only and not have:
        sys.exit(f"--post-only: no {out}/result.pkl")
    if have and not (args.force or args.post_only):
        sys.exit(f"{out}/result.pkl exists; --force reruns, --post-only redoes outputs")
    out.mkdir(parents=True, exist_ok=True)

    import jax
    import platon
    from platon.combined_retriever import CombinedRetriever
    from platon.plotter import Plotter

    if os.environ.get("CUDA_VISIBLE_DEVICES") and jax.default_backend() != "gpu":
        sys.exit("GPU allocated but jax is on CPU; check platon-python / modules")

    planet = load_planet(args.params, args.slug)
    bins, depths, errors, segments = load_spectrum(Path(args.root), args.slug, extras)
    if args.wl_max is not None:
        if not args.tag:
            sys.exit("--wl-max changes the data: give --tag so it cannot overwrite a survey run")
        keep = 1e6 * bins[:, 1] <= args.wl_max
        segments = [(lab, int(keep[:s].sum()), int(keep[:e].sum()))
                    for lab, s, e in segments]
        segments = [sg for sg in segments if sg[2] > sg[1]]
        bins, depths, errors = bins[keep], depths[keep], errors[keep]
    s1, e1 = segment(segments, "nrs1")
    n1 = e1 - s1
    if mie and mie[0]:
        use_named_aerosol(mie[0])
    retriever = CombinedRetriever()
    gases = [g.strip() for g in args.gases.split(",") if g.strip()]
    bg_gases = tuple(g.strip() for g in args.bg_gases.split(",") if g.strip())
    fit_info, Teq = build_fit_info(retriever, planet, args.mode, segments,
                                   args.haze, gases, args.vmr_max,
                                   clouds=args.clouds, mie=mie,
                                   filler=args.filler, bg_gases=bg_gases)
    print(f"{planet['pl_name']}: "
          + ", ".join(f"{e - s} {lab}" for lab, s, e in segments)
          + f" channels, Teq {Teq:.0f} K, mode {args.mode}, clouds {args.clouds}, "
          f"backend {jax.default_backend()}")
    print("fit params:", fit_info.fit_param_names)

    if args.post_only:
        with open(out / "result.pkl", "rb") as f:
            result = pickle.load(f)
        if list(result.fit_info.fit_param_names) != list(fit_info.fit_param_names):
            sys.exit("result.pkl was fit with different parameters; rerun with --force")
        fit_info = result.fit_info
        old = out / "summary.json"
        elapsed = json.loads(old.read_text())["elapsed_s"] if old.exists() else None
    else:
        ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
        t0 = time.time()
        result = retriever.run_nautilus(bins, depths, errors, None, None, None,
                                        fit_info, n_live=args.n_live,
                                        n_eff=args.n_eff, n_train_workers=ncpu)
        elapsed = round(time.time() - t0, 1)
        with open(out / "result.pkl", "wb") as f:
            pickle.dump(result, f)
    data = (bins, depths, errors, None, None, None)
    # The flat model fixes the composition (logZ=0), so its mu means nothing.
    mus = (np.array([]) if args.mode == "flat"
           else mu_posterior(retriever, result, data, args.mu_draws))

    names = list(fit_info.fit_param_names)
    eq = np.asarray(result.equal_samples)
    fit_gases = list(getattr(fit_info, "gases", []) or [])
    background = None
    if args.mode in ("free", "clr"):
        background = background_summary(vmr_draws(names, eq, fit_gases), fit_gases)
    summary = {
        "planet": planet["pl_name"], "slug": args.slug, "mode": args.mode,
        "spectrum": str(Path(args.root) / args.slug / "combined"),
        "extra_spectra": dict(extras) or None,
        "segments": [list(sg) for sg in segments],
        "haze": args.haze,
        "clouds": args.clouds,
        "mie_species": args.mie_species if args.clouds == "mie" else None,
        "gases": fit_gases or None,
        "filler": args.filler if args.mode == "free" else None,
        "prior_type": {"free": "log-uniform VMR", "clr": "centred log-ratio"}.get(args.mode),
        "log_vmr_prior": ([LOG_VMR_MIN, args.vmr_max] if args.mode == "free"
                          else [LOG_VMR_MIN, 0.0] if args.mode == "clr" else None),
        "background": background,
        "tag": args.tag or None,
        "wl_max_um": args.wl_max,
        "platon_version": platon.__version__, "jax_version": jax.__version__,
        "sampler": "nautilus", "n_live": args.n_live, "n_eff_target": args.n_eff,
        "n_nrs1": n1, "n_nrs2": int(np.diff(segment(segments, "nrs2"))[0]),
        "Teq_K": Teq,
        "planet_params": planet,
        "ln_evidence": float(np.atleast_1d(result.final_logz)[-1])
        if hasattr(result, "final_logz") else None,
        "chi2_best": float(result.transit_chi_sqr),
        # For BIC = k ln n - 2 ln L_max (uniform priors: the best fit).
        "ln_like_max": float(np.max(result.logl)),
        "n_params": len(fit_info.fit_param_names),
        "n_data": int(len(depths)),
        "params": summarize(np.asarray(result.equal_samples), names),
        "priors": {n: [float(fit_info.all_params[n].low_lim),
                       float(fit_info.all_params[n].high_lim)] for n in names},
        "mu_1mbar": ({"median": float(np.median(mus)),
                      "p16": float(np.percentile(mus, 15.865)),
                      "p84": float(np.percentile(mus, 84.135)),
                      "n_draws": int(len(mus))} if len(mus) else None),
        "elapsed_s": elapsed,
        # Peak-to-peak of the binned best fit over NRS1 (no offset there):
        # ~0 for the flat model, the size of the fitted features otherwise.
        "model_span_nrs1_ppm": float(1e6 * np.ptp(
            np.asarray(result.best_fit_transit_depths)[s1:e1])),
    }
    if args.clouds == "mie" and mie[0] in CLOUD_SPECIES:
        # The Mie posterior in Ackerman & Marley terms (cloud_physics).
        import cloud_physics as cph
        pick = lambda n: eq[:, names.index(n)]
        mu_med = float(np.median(mus)) if len(mus) else 2.3
        am = cph.am01_inverse(
            mie[0], pick("log_number_density"), pick("log_part_size"),
            pick("frac_scale_height"), pick("log_cloudtop_P"), pick("T"),
            mu_med, float(planet["mp_mearth"]), float(planet["rp_rearth"]),
            logZ=(pick("logZ") if "logZ" in names else None), ln_sigma=0.5)
        summary["am01"] = {
            k: dict(zip(("p16", "p50", "p84"),
                        map(float, np.nanpercentile(v, [15.865, 50, 84.135]))))
            for k, v in am.items()}
    offset_names = [f"offset_{lab}" for lab, _, _ in segments if lab != "nrs1"]
    for k in offset_names + ["error_excess"]:
        if k in summary["params"]:
            summary["params"][k + "_ppm"] = {
                kk: 1e6 * v for kk, v in summary["params"][k].items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Light products for plotting off Fir (result.pkl needs PLATON to load).
    np.savez_compressed(out / "posterior.npz", names=np.array(names),
                        samples=eq, mu_1mbar=mus)
    bf = result.best_fit_transit_dict
    rand = np.asarray(result.random_transit_depths)
    off = (float(np.median(eq[:, names.index("offset_nrs2")]))
           if "offset_nrs2" in names else 0.0)
    np.savez_compressed(
        out / "models.npz",
        bins_m=bins, depth=depths, depth_err=errors, n_nrs1=n1,
        offset_nrs2_median=off,
        segment_labels=np.array([lab for lab, _, _ in segments]),
        segment_ranges=np.array([[s, e] for _, s, e in segments]),
        offset_medians=np.array([float(np.median(eq[:, names.index(o)]))
                                 for o in offset_names]),
        best_fit_binned=np.asarray(result.best_fit_transit_depths),
        wavelength_m=np.asarray(bf["unbinned_wavelengths"]),
        best_fit=np.asarray(bf["unbinned_depths"]),
        band_p16=np.percentile(rand, 15.865, axis=0) if len(rand) else [],
        band_p50=np.percentile(rand, 50, axis=0) if len(rand) else [],
        band_p84=np.percentile(rand, 84.135, axis=0) if len(rand) else [],
        band_p2=np.percentile(rand, 2.275, axis=0) if len(rand) else [],
        band_p97=np.percentile(rand, 97.725, axis=0) if len(rand) else [])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cwd = os.getcwd()
    os.chdir(out)
    try:
        # PLATON's Plotter writes PNGs under fixed names; keep each figure as
        # a PDF instead and remove the PNG (PDF only unless asked).
        for name, plot in (
                ("spectrum", lambda: Plotter.plot_retrieval_transit_spectrum(
                    result, prefix="spectrum")),
                ("corner", lambda: Plotter.plot_retrieval_corner(result)),
                ("contrib", lambda: Plotter.plot_contrib_func(
                    bf, log_scale=True, prefix="contrib"))):
            if name == "contrib" and args.mode == "flat":
                continue  # fully opaque deck: no contribution function
            before = set(Path(".").glob("*.png"))
            try:
                plot()
                plt.gcf().savefig(f"{name}.pdf")
            except Exception as exc:  # one bad plot must not lose the rest
                print(f"plot {name} failed: {exc!r}")
            for png in set(Path(".").glob("*.png")) - before:
                png.unlink()
            plt.close("all")
    finally:
        os.chdir(cwd)

    p = summary["params"]
    print(f"sampling took {elapsed} s -> {out}")
    for name in names:
        print(f"  {name:16s} {p[name]['median']:.4g} "
              f"-{p[name]['minus']:.2g} +{p[name]['plus']:.2g}")
    if summary["mu_1mbar"]:
        m = summary["mu_1mbar"]
        print(f"  mu(1 mbar)       {m['median']:.2f} "
              f"[{m['p16']:.2f}, {m['p84']:.2f}]")
    print(f"  chi2 {summary['chi2_best']:.1f} / {summary['n_data']} points, "
          f"ln(evidence) {summary['ln_evidence']:.2f}, "
          f"NRS1 model span {summary['model_span_nrs1_ppm']:.0f} ppm")


if __name__ == "__main__":
    main()
