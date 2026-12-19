#!/usr/bin/env python
"""Do the PCA regressors mute spectral features? Pixel-level injection test.

The survey PCA regressors (lightcurves.pca_regressors) are the principal
components of the relative pixel flux F_ij / sum F over ALL integrations.
Dividing by the total cancels a grey transit, but a chromatic one leaves
(delta_lambda - mean delta) x T(t) in the pixels, so a component can carry
a copy of the spectral feature, and a channel fit with a free coefficient
on that component can subtract part of it. pca_transit_leakage.py showed
the stored components carry no detectable transit, but the bound it
gives is no tighter than the channel errors. This measures it directly.

For one visit x detector:

  prepare  rebuild the survey components from the Stage 2 calints and check
           they match the stored ones; build the components from an
           out-of-transit basis (SVD of the out-of-transit integrations
           only, every integration projected onto it); inject a Gaussian
           absorption band (CH4 3.3 um on NRS1, CO2 4.3 um on NRS2) into
           every calints column with the white-light transit shape, rebuild
           both kinds of component from the injected cube, and inject the
           same band into the channel lightcurves.
  fit      refit every channel with juliet, exactly as the survey does
           (stored lc.dat and priors.dat; orbit, limb-darkening priors,
           GP rho and the out-of-transit GP training unchanged), for one
           configuration: survey / oot / nopca components, each clean and
           injected.
  report   recovered = injected-config minus clean-config, channel by
           channel, so the noise realisation cancels; the recovered
           fraction of the band and what the out-of-transit basis does to
           the real spectrum.
  sbatch   write a SLURM array script, one task per visit x detector.

Read-only on the survey products; everything is written under --out.

    python scripts/patchwork/pca_muting_test.py sbatch --root ~/scratch/patchwork \\
        --out ~/scratch/patchwork_tests/pca_muting K2_18_b:o004 LTT_3780_c:o005
    python scripts/patchwork/pca_muting_test.py report --out ~/scratch/patchwork_tests/pca_muting
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aster_toolkit.data_reduction.exotedrf import find_stage3_products  # noqa: E402
from aster_toolkit.data_reduction.juliet import (  # noqa: E402
    GP_KERNEL,
    N_LIVE_SPEC,
    SAMPLER,
    _import_juliet,
    _repair_batman_namespace,
    gp_time_input,
    out_of_transit_mask,
    train_gp_out_of_transit,
    transit_window_from_summary,
)
from aster_toolkit.data_reduction.lightcurves import (  # noqa: E402
    find_stage2_calints,
    load_stage3_spectra,
    pca_regressors,
)

# Injected band per detector: centre and Gaussian sigma in um. CH4 3.3 um
# and CO2 4.3 um, the two bands the survey band indices measure.
BANDS = {"NRS1": (3.32, 0.07), "NRS2": (4.30, 0.05)}
DEFAULT_AMP_SIGMA = 3.0          # peak = this x the visit's median channel error

CONFIGS = {
    # name: (components, injected)
    "survey": ("survey", False),
    "survey_inj": ("survey_inj", True),
    "oot": ("oot", False),
    "oot_inj": ("oot_inj", True),
    "nopca": (None, False),
    "nopca_inj": (None, True),
}
PAIRS = (("survey_inj", "survey"), ("oot_inj", "oot"), ("nopca_inj", "nopca"))


# -------------------- components --------------------


def load_cube(calints: list[str]) -> np.ndarray:
    from astropy.io import fits
    cubes = []
    for f in calints:
        with fits.open(f) as hdul:
            cubes.append(np.asarray(hdul["SCI"].data, dtype=float))
    return np.concatenate(cubes, axis=0)


def relative_pixel_pcs(cube: np.ndarray, *, basis: np.ndarray | None = None,
                       n_components: int = 6, max_pixels: int = 1000) -> np.ndarray:
    """lightcurves.pca_regressors on an in-memory cube, with an optional basis.

    ``basis=None`` is the survey construction (the prepare step checks it
    reproduces pca_regressors). With a boolean ``basis`` the pixel choice,
    centring, scaling and SVD use those integrations only, and every
    integration is projected onto the resulting components.
    """
    n = cube.shape[0]
    X = np.where(np.isfinite(cube), cube, 0.0).reshape(n, -1)
    total = X.sum(axis=1, keepdims=True)
    total[total == 0] = np.nan
    X = X / total
    rows = np.ones(n, dtype=bool) if basis is None else np.asarray(basis, dtype=bool)

    bright = np.argsort(np.nanmedian(X[rows], axis=0))[::-1][:max_pixels]
    X = X[:, bright]
    X = X - np.nanmean(X[rows], axis=0, keepdims=True)
    std = np.nanstd(X[rows], axis=0, keepdims=True)
    std[std == 0] = 1.0
    X = np.where(np.isfinite(X / std), X / std, 0.0)

    k = min(n_components, X.shape[1])
    if basis is None:
        U, s, _ = np.linalg.svd(X, full_matrices=False)
        comps = U[:, :k] * s[:k]
    else:
        _, _, Vt = np.linalg.svd(X[rows], full_matrices=False)
        comps = X @ Vt[:k].T
    med = np.nanmedian(comps, axis=0, keepdims=True)
    mad = 1.4826 * np.nanmedian(np.abs(comps - med), axis=0, keepdims=True)
    mad[mad == 0] = 1.0
    return (comps - med) / mad


def band_profile(wave: np.ndarray, detector: str, amplitude: float) -> np.ndarray:
    centre, sigma = BANDS[detector]
    out = amplitude * np.exp(-0.5 * ((wave - centre) / sigma) ** 2)
    return np.where(np.isfinite(out), out, 0.0)


def transit_shape(time: np.ndarray, white: dict, detector: str) -> np.ndarray:
    """White-light transit dip over its depth: ~1 at mid-transit, 0 outside."""
    _repair_batman_namespace()
    import batman
    med = lambda k: float(white[k]["median"])  # noqa: E731
    params = batman.TransitParams()
    params.t0, params.per = med("t0_p1"), med("P_p1")
    params.rp, params.a = med("p_p1"), med("a_p1")
    params.inc = np.degrees(np.arccos(med("b_p1") / params.a))
    params.ecc, params.w = 0.0, 90.0
    q1, q2 = med(f"q1_{detector}"), med(f"q2_{detector}")
    params.u = [2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)]
    params.limb_dark = "quadratic"
    flux = batman.TransitModel(params, time).light_curve(params)
    return (1.0 - flux) / params.rp ** 2


# -------------------- survey products --------------------


def read_spectrum(path: Path) -> dict[str, np.ndarray]:
    lines = [l for l in open(path) if not l.lstrip('"').startswith("#")]
    rows = list(csv.DictReader(lines))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def read_priors(path: Path) -> dict[str, dict]:
    out = {}
    for line in open(path):
        parts = line.split()
        if len(parts) < 3:
            continue
        name, dist, hyper = parts[0], parts[1], parts[2]
        vals = [float(v) for v in hyper.split(",")]
        out[name] = {"distribution": dist,
                     "hyperparameters": vals[0] if dist == "fixed" else vals}
    return out


def survey_paths(root: Path, slug: str, visit: str, detector: str) -> dict[str, Path]:
    det = detector.lower()
    fit = root / slug / "fits" / visit / det
    return {"fit": fit, "spectro": fit / "spectro",
            "white": fit / "white_fit_summary.json",
            "reduction": root / slug / "reductions" / visit / det}


def task_dir(out: Path, slug: str, visit: str, detector: str) -> Path:
    return out / slug / visit / detector.lower()


# -------------------- prepare --------------------


def prepare(root: Path, out: Path, slug: str, visit: str, detector: str,
            amp_sigma: float) -> None:
    p = survey_paths(root, slug, visit, detector)
    white = json.load(open(p["white"]))
    names = list(white["regressor_names"])
    pca_cols = [i for i, n in enumerate(names) if n.startswith("pca_")]
    if not pca_cols:
        raise SystemExit(f"{slug} {visit} {detector}: survey fit has no PCA columns.")
    bins = sorted(p["spectro"].glob("bin[0-9][0-9][0-9]"))
    spec = read_spectrum(p["spectro"] / "transmission_spectrum.csv")
    if len(bins) != spec["wave_um"].size:
        raise SystemExit(f"{len(bins)} channel dirs but {spec['wave_um'].size} spectrum rows.")

    stage3 = [s for s in find_stage3_products(p["reduction"])
              if detector.lower() in os.path.basename(s).lower()] \
        or find_stage3_products(p["reduction"])
    calints = find_stage2_calints(p["reduction"], detector)
    if not stage3 or not calints:
        raise SystemExit(f"No Stage 3 / calints under {p['reduction']}.")
    s3 = load_stage3_spectra(stage3[0])
    cube = load_cube(calints)
    if cube.shape[0] != s3["time"].size:
        raise SystemExit(f"calints {cube.shape[0]} integrations, Stage 3 {s3['time'].size}.")
    if cube.shape[-1] != s3["wave"].size:
        raise SystemExit(f"calints {cube.shape[-1]} columns, Stage 3 {s3['wave'].size} "
                         "wavelengths: cannot place the injection per column.")

    # Survey components, rebuilt: must reproduce what the fit used.
    pcs_survey = relative_pixel_pcs(cube)
    ref = pca_regressors(calints)
    if not np.allclose(pcs_survey, ref, atol=1e-8):
        raise SystemExit("relative_pixel_pcs does not reproduce pca_regressors.")

    lc0 = np.loadtxt(bins[0] / "lc.dat", usecols=[0] + list(range(4, 4 + len(names))))
    t_kept = lc0[:, 0]
    idx = np.searchsorted(s3["time"], t_kept)
    idx = np.clip(idx, 0, s3["time"].size - 1)
    if np.max(np.abs(s3["time"][idx] - t_kept)) > 1e-6:
        raise SystemExit("channel lightcurve times do not match the Stage 3 time axis.")
    stored = lc0[:, 1:][:, pca_cols]
    match = float(np.max(np.abs(pcs_survey[idx] - stored)))
    if match > 1e-6:
        raise SystemExit(f"rebuilt components differ from the stored ones by {match:.2e}; "
                         "the calints or the code are not what the survey fit used.")

    oot = out_of_transit_mask(s3["time"], *transit_window_from_summary(white))
    pcs = {"survey": pcs_survey, "oot": relative_pixel_pcs(cube, basis=oot)}

    T = transit_shape(s3["time"], white, detector)
    amplitude = amp_sigma * float(np.median(spec["depth_err_ppm"])) * 1e-6
    dd_col = band_profile(s3["wave"], detector, amplitude)
    injected = cube * (1.0 - dd_col[None, None, :] * T[:, None, None])
    del cube
    pcs["survey_inj"] = relative_pixel_pcs(injected)
    pcs["oot_inj"] = relative_pixel_pcs(injected, basis=oot)
    del injected

    # Channel injection: the column profile averaged over each channel.
    lo = spec["wave_um"] - spec["wave_err_um"]
    hi = spec["wave_um"] + spec["wave_err_um"]
    dd_chan = np.array([dd_col[(s3["wave"] >= a) & (s3["wave"] < b)].mean()
                        if np.any((s3["wave"] >= a) & (s3["wave"] < b)) else 0.0
                        for a, b in zip(lo, hi)])

    d = task_dir(out, slug, visit, detector)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "inputs.npz", idx=idx, T=T[idx], dd_chan=dd_chan,
             wave=spec["wave_um"], wave_err=spec["wave_err_um"],
             survey_depth_ppm=spec["depth_ppm"], survey_err_ppm=spec["depth_err_ppm"],
             pca_cols=np.array(pca_cols), n_names=len(names),
             **{f"pcs_{k}": v[idx] for k, v in pcs.items()})
    report = {"slug": slug, "visit": visit, "detector": detector,
              "survey_fit_dir": str(p["fit"]), "calints": calints, "stage3": stage3[0],
              "n_integrations": int(s3["time"].size), "n_kept": int(idx.size),
              "n_oot_basis": int(oot.sum()),
              "band_centre_um": BANDS[detector][0], "band_sigma_um": BANDS[detector][1],
              "amplitude_ppm": amplitude * 1e6, "amp_sigma": amp_sigma,
              "stored_vs_rebuilt_max_abs": match,
              "oot_vs_survey_component_corr": [
                  float(abs(np.corrcoef(pcs["oot"][:, k], pcs_survey[:, k])[0, 1]))
                  for k in range(pcs_survey.shape[1])]}
    json.dump(report, open(d / "prepare.json", "w"), indent=1)
    print(json.dumps(report, indent=1))


# -------------------- fit --------------------


def _fit_channel(args):
    (j, bin_dir, out_dir, instrument, regressors, flux, priors, gp) = args
    os.environ["OMP_NUM_THREADS"] = "1"
    juliet = _import_juliet()
    data = np.loadtxt(Path(bin_dir) / "lc.dat", usecols=(0, 1, 2))
    t, e = data[:, 0], data[:, 2]
    kw = {}
    if gp is not None:
        kw["GP_regressors_lc"] = {instrument: gp_time_input(t, gp["origin"])}
    dataset = juliet.load(priors=priors, t_lc={instrument: t}, y_lc={instrument: flux},
                          yerr_lc={instrument: e},
                          linear_regressors_lc={instrument: regressors},
                          out_folder=str(out_dir), **kw)
    res = dataset.fit(sampler=SAMPLER, n_live_points=N_LIVE_SPEC, verbose=False)
    d = np.percentile(res.posteriors["posterior_samples"]["p_p1"] ** 2, [50, 16, 84])
    return j, float(d[0]), float(0.5 * (d[2] - d[1]))


def fit(root: Path, out: Path, slug: str, visit: str, detector: str, config: str,
        cpus: int, force: bool) -> None:
    from multiprocessing import Pool
    p = survey_paths(root, slug, visit, detector)
    d = task_dir(out, slug, visit, detector)
    inp = np.load(d / "inputs.npz")
    white = json.load(open(p["white"]))
    comp, injected = CONFIGS[config]
    cdir = d / config
    # juliet reloads posteriors it finds instead of refitting.
    if cdir.exists():
        if not force:
            raise SystemExit(f"{cdir} exists; juliet would reload it. Pass --force.")
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True)

    pca_cols = list(inp["pca_cols"])
    n_names = int(inp["n_names"])
    noise = white.get("noise_model") or {}
    gp_rho = (float(white[f"GP_rho_{detector}"]["median"])
              if noise.get("kind") == GP_KERNEL else None)
    origin = noise.get("gp_time_origin")
    oot_window = transit_window_from_summary(white)

    jobs = []
    for j, b in enumerate(sorted(p["spectro"].glob("bin[0-9][0-9][0-9]"))):
        lc = np.loadtxt(b / "lc.dat", usecols=[0, 1, 2] + list(range(4, 4 + n_names)))
        t, f, e, X = lc[:, 0], lc[:, 1], lc[:, 2], lc[:, 3:]
        if comp is None:
            X = np.delete(X, pca_cols, axis=1)
        elif comp != "survey":
            X = X.copy()
            X[:, pca_cols] = inp[f"pcs_{comp}"]
        if injected:
            f = f * (1.0 - inp["dd_chan"][j] * inp["T"])
        priors = {k: v for k, v in read_priors(b / "priors.dat").items()
                  if not k.startswith(("theta", "GP_"))}
        theta = read_priors(b / "priors.dat")[f"theta0_{detector}"]
        priors.update({f"theta{k}_{detector}": dict(theta) for k in range(X.shape[1])})
        gp = None
        if gp_rho is not None:
            trained = train_gp_out_of_transit(t, f, e, X, out_of_transit_mask(t, *oot_window),
                                              float(origin), rho=gp_rho)
            if trained is not None:
                priors[f"GP_sigma_{detector}"] = {"distribution": "fixed",
                                                  "hyperparameters": float(trained["GP_sigma"])}
                priors[f"GP_rho_{detector}"] = {"distribution": "fixed",
                                                "hyperparameters": float(trained["GP_rho"])}
                gp = {"origin": float(origin)}
        jobs.append((j, str(b), str(cdir / b.name), detector, X, f, priors, gp))

    with Pool(cpus) as pool:
        results = sorted(pool.map(_fit_channel, jobs))
    with open(cdir / "spectrum.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["wave_um", "wave_err_um", "depth_ppm", "depth_err_ppm", "injected_ppm"])
        for j, depth, err in results:
            w.writerow([inp["wave"][j], inp["wave_err"][j], depth * 1e6, err * 1e6,
                        inp["dd_chan"][j] * 1e6 if injected else 0.0])
    print(f"{slug} {visit} {detector} {config}: {len(results)} channels -> {cdir}")


# -------------------- report --------------------


def report(out: Path) -> None:
    rows = []
    for prep in sorted(out.glob("*/*/*/prepare.json")):
        d = prep.parent
        meta = json.load(open(prep))
        inp = np.load(d / "inputs.npz")
        sp = {c: read_spectrum(d / c / "spectrum.csv") for c in CONFIGS
              if (d / c / "spectrum.csv").exists()}
        row = {"slug": meta["slug"], "visit": meta["visit"], "detector": meta["detector"],
               "amplitude_ppm": round(meta["amplitude_ppm"], 1)}
        err = inp["survey_err_ppm"]
        if "survey" in sp:   # harness check: refit with stored inputs vs the survey
            row["survey_refit_rms_sigma"] = float(np.sqrt(np.mean(
                ((sp["survey"]["depth_ppm"] - inp["survey_depth_ppm"]) / err) ** 2)))
        truth = inp["dd_chan"] * 1e6
        w = 1.0 / err ** 2
        for inj, clean in PAIRS:
            if inj in sp and clean in sp:
                rec = sp[inj]["depth_ppm"] - sp[clean]["depth_ppm"]
                # Recovered fraction of the band, and its residual shape.
                frac = float(np.sum(w * rec * truth) / np.sum(w * truth ** 2))
                row[f"recovered_{clean}"] = round(frac, 3)
                row[f"resid_rms_sigma_{clean}"] = round(float(np.sqrt(np.mean(
                    ((rec - frac * truth) / err) ** 2))), 3)
        if "oot" in sp and "survey" in sp:
            dz = (sp["oot"]["depth_ppm"] - sp["survey"]["depth_ppm"]) / err
            row["oot_minus_survey_rms_sigma"] = round(float(np.sqrt(np.mean(dz ** 2))), 3)
            row["oot_minus_survey_max_sigma"] = round(float(np.max(np.abs(dz))), 3)
        rows.append(row)
    if not rows:
        raise SystemExit(f"No prepared tasks under {out}.")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                  if k in rows[0] else 99)
    with open(out / "pca_muting_report.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r)


# -------------------- sbatch --------------------

SBATCH = """\
#!/bin/bash
#SBATCH --account={account}
#SBATCH --job-name=pca_muting
#SBATCH --time={time}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --array=1-{n}
#SBATCH --output=%x-%A_%a.out

# PCA muting test (scripts/patchwork/pca_muting_test.py). Reads the survey
# products under {root} read-only; writes only under {out}, one directory
# per array task, so no two tasks share an output directory.
module load StdEnv/2023 python/3.13.2
source {aster_env}/bin/activate
export PYTHONPATH={aster_repo}${{PYTHONPATH:+:$PYTHONPATH}}
export ASTER_EXOTIC_LD_DATA={exotic_ld_data}
export OMP_NUM_THREADS=1

read SLUG VISIT DET < <(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {tasks})
S={aster_repo}/scripts/patchwork/pca_muting_test.py
python $S prepare --root {root} --out {out} --slug $SLUG --visit $VISIT --detector $DET || exit 1
for C in {configs}; do
    python $S fit --root {root} --out {out} --slug $SLUG --visit $VISIT --detector $DET \\
        --config $C --cpus $SLURM_CPUS_PER_TASK ${{FORCE:+--force}} || exit 1
done
"""


def write_sbatch(root: Path, out: Path, targets: list[str], *, account: str, time: str,
                 cpus: int, mem: str, aster_env: str, aster_repo: str,
                 exotic_ld_data: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for t in targets:
        slug, visit = t.split(":")
        for det in ("NRS1", "NRS2"):
            if not survey_paths(root, slug, visit, det)["white"].exists():
                print(f"skip {slug} {visit} {det}: no survey fit", file=sys.stderr)
                continue
            lines.append(f"{slug} {visit} {det}")
    tasks = out / "tasks.txt"
    tasks.write_text("\n".join(lines) + "\n")
    script = out / "pca_muting.sbatch"
    script.write_text(SBATCH.format(account=account, time=time, cpus=cpus, mem=mem,
                                    n=len(lines), root=root, out=out, tasks=tasks,
                                    aster_env=aster_env, aster_repo=aster_repo,
                                    exotic_ld_data=exotic_ld_data,
                                    configs=" ".join(CONFIGS)))
    print(f"{len(lines)} tasks -> {tasks}\nsubmit (no venv active): sbatch {script}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "fit"):
        s = sub.add_parser(name)
        s.add_argument("--root", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--slug", required=True)
        s.add_argument("--visit", required=True)
        s.add_argument("--detector", required=True, choices=("NRS1", "NRS2"))
        if name == "prepare":
            s.add_argument("--amp-sigma", type=float, default=DEFAULT_AMP_SIGMA)
        else:
            s.add_argument("--config", required=True, choices=list(CONFIGS))
            s.add_argument("--cpus", type=int, default=1)
            s.add_argument("--force", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    b = sub.add_parser("sbatch")
    b.add_argument("--root", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("targets", nargs="+", help="SLUG:visit, e.g. K2_18_b:o004")
    b.add_argument("--account", default="def-ncowan")
    b.add_argument("--time", default="12:00:00")
    b.add_argument("--cpus", type=int, default=8)
    b.add_argument("--mem", default="32G")
    b.add_argument("--aster-env", default="~/aster/aster-env")
    b.add_argument("--aster-repo", default="~/aster/maiea")
    b.add_argument("--exotic-ld-data", default="~/scratch/exotic_ld_data")
    a = ap.parse_args()
    x = lambda s: Path(os.path.expanduser(s))  # noqa: E731
    if a.cmd == "prepare":
        prepare(x(a.root), x(a.out), a.slug, a.visit, a.detector, a.amp_sigma)
    elif a.cmd == "fit":
        fit(x(a.root), x(a.out), a.slug, a.visit, a.detector, a.config, a.cpus, a.force)
    elif a.cmd == "report":
        report(x(a.out))
    else:
        write_sbatch(x(a.root), x(a.out), a.targets, account=a.account, time=a.time,
                     cpus=a.cpus, mem=a.mem, aster_env=a.aster_env,
                     aster_repo=a.aster_repo, exotic_ld_data=a.exotic_ld_data)


if __name__ == "__main__":
    main()
