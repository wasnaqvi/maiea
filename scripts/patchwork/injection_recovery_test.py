#!/usr/bin/env python
"""Injection-recovery of the Patchwork channel fits: bias, coverage, false positives.

Synthetic channel lightcurves with a KNOWN spectrum and the survey's own
noise, refitted exactly as the survey fits them (juliet, stored priors,
GP amplitude retrained out of transit).

For each channel j of one visit x detector, ``prepare`` rebuilds the
survey best fit from the posterior medians (juliet's model: transit /
(1 + mflux) + sum theta x) and keeps the residuals r_j. Realisation k is

    flux_jk = transit(depth_j + Delta_j) / (1 + mflux_j) + X_j theta_j + roll(r_j, s_k)

with depth_j the survey depth, Delta the injected signal, and one shift
s_k shared by every channel, so the red noise and the correlation between
channels are the real ones. Signals:

  flat  Delta_j = A (a grey offset; adds no band contrast, so its band
        indices give the false-positive rate)
  band  Delta_j = A exp(-(lambda - lambda_c)^2 / 2 sigma^2), CH4 3.32 um on
        NRS1, CO2 4.30 um on NRS2 (the bands the survey indices measure)

A = --amp-sigma x the visit's median channel error.

  prepare  best fit, residuals and truth per channel
  fit      refit realisations (juliet, every channel)
  report   bias, 68/95% interval coverage, band-index bias, coverage and
           false-positive rate, recovered band fraction
  sbatch   SLURM array, one task per visit x detector x signal

Read-only on the survey products; writes only under --out.

    python scripts/patchwork/injection_recovery_test.py sbatch --root ~/scratch/patchwork \\
        --out ~/scratch/patchwork_tests/injection K2_18_b:o004 TOI_776_c:o003
    python scripts/patchwork/injection_recovery_test.py report --out ~/scratch/patchwork_tests/injection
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aster_toolkit.data_reduction.juliet import (  # noqa: E402
    GP_KERNEL,
    _repair_batman_namespace,
    out_of_transit_mask,
    train_gp_out_of_transit,
    transit_window_from_summary,
)
from pca_muting_test import (  # noqa: E402
    _fit_channel,
    band_profile,
    read_priors,
    read_spectrum,
    survey_paths,
)

SIGNALS = ("flat", "band")
DEFAULT_AMP_SIGMA = 3.0
DEFAULT_N_REAL = 20
CH4 = (3.17, 3.45)
CO2 = (4.20, 4.42)


def read_medians(path: Path) -> dict[str, float]:
    out = {}
    for line in open(path):
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = float(parts[1])
    return out


def channel_transit(t, pri, post, det, depth):
    """batman transit with the channel's fixed orbit and limb darkening."""
    _repair_batman_namespace()
    import batman
    val = lambda k: post[k] if k in post else float(pri[k]["hyperparameters"])  # noqa: E731
    params = batman.TransitParams()
    params.t0, params.per = val("t0_p1"), val("P_p1")
    params.a, params.rp = val("a_p1"), np.sqrt(depth)
    params.inc = np.degrees(np.arccos(val("b_p1") / params.a))
    params.ecc, params.w = 0.0, 90.0
    q1, q2 = val(f"q1_{det}"), val(f"q2_{det}")
    params.u = [2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)]
    params.limb_dark = "quadratic"
    return batman.TransitModel(params, t).light_curve(params)


def task_dir(out: Path, slug: str, visit: str, det: str, signal: str) -> Path:
    return out / slug / visit / det.lower() / signal


# -------------------- prepare --------------------


def prepare(root, out, slug, visit, det, signal, amp_sigma, n_real):
    p = survey_paths(root, slug, visit, det)
    white = json.load(open(p["white"]))
    names = list(white["regressor_names"])
    bins = sorted(p["spectro"].glob("bin[0-9][0-9][0-9]"))
    spec = read_spectrum(p["spectro"] / "transmission_spectrum.csv")
    if len(bins) != spec["wave_um"].size:
        raise SystemExit(f"{len(bins)} channel dirs but {spec['wave_um'].size} spectrum rows.")
    amp = amp_sigma * float(np.median(spec["depth_err_ppm"])) * 1e-6
    delta = (np.full(len(bins), amp) if signal == "flat"
             else band_profile(spec["wave_um"], det, amp))

    d = task_dir(out, slug, visit, det, signal)
    d.mkdir(parents=True, exist_ok=True)
    n_int = None
    store = {}
    for j, b in enumerate(bins):
        lc = np.loadtxt(b / "lc.dat", usecols=[0, 1, 2] + list(range(4, 4 + len(names))))
        t, f, X = lc[:, 0], lc[:, 1], lc[:, 3:]
        pri, post = read_priors(b / "priors.dat"), read_medians(b / "posteriors.dat")
        theta = np.array([post.get(f"theta{i}_{det}", 0.0) for i in range(X.shape[1])])
        mflux = post[f"mflux_{det}"]
        depth = post["p_p1"] ** 2
        sys_lin = X @ theta
        best = channel_transit(t, pri, post, det, depth) / (1.0 + mflux) + sys_lin
        truth = depth + delta[j]
        store[f"resid_{j}"] = f - best
        store[f"clean_{j}"] = channel_transit(t, pri, post, det, truth) / (1.0 + mflux) + sys_lin
        store[f"truth_{j}"] = truth
        n_int = t.size if n_int is None else min(n_int, t.size)
    # One cyclic shift per realisation, shared by every channel; spaced so
    # no two realisations reuse the residuals at the same offset.
    shifts = (np.arange(1, n_real + 1) * n_int // (n_real + 1)).astype(int)
    np.savez(d / "inputs.npz", wave=spec["wave_um"], wave_err=spec["wave_err_um"],
             survey_depth_ppm=spec["depth_ppm"], survey_err_ppm=spec["depth_err_ppm"],
             delta_ppm=delta * 1e6, truth_ppm=np.array([store[f"truth_{j}"] for j in range(len(bins))]) * 1e6,
             shifts=shifts, n_bins=len(bins), **{k: v for k, v in store.items() if not k.startswith("truth")})
    json.dump({"slug": slug, "visit": visit, "detector": det, "signal": signal,
               "amplitude_ppm": amp * 1e6, "amp_sigma": amp_sigma, "n_realisations": n_real,
               "shifts": shifts.tolist(), "survey_fit_dir": str(p["fit"])},
              open(d / "prepare.json", "w"), indent=1)
    print(f"{slug} {visit} {det} {signal}: {len(bins)} channels, A={amp * 1e6:.1f} ppm, "
          f"{n_real} realisations -> {d}")


# -------------------- fit --------------------


def fit(root, out, slug, visit, det, signal, realisations, cpus, force):
    from multiprocessing import Pool
    p = survey_paths(root, slug, visit, det)
    d = task_dir(out, slug, visit, det, signal)
    inp = np.load(d / "inputs.npz")
    white = json.load(open(p["white"]))
    names = list(white["regressor_names"])
    noise = white.get("noise_model") or {}
    gp_rho = (float(white[f"GP_rho_{det}"]["median"]) if noise.get("kind") == GP_KERNEL else None)
    origin = noise.get("gp_time_origin")
    window = transit_window_from_summary(white)
    bins = sorted(p["spectro"].glob("bin[0-9][0-9][0-9]"))
    ks = range(len(inp["shifts"])) if realisations is None else realisations

    for k in ks:
        rdir = d / f"r{k:03d}"
        if rdir.exists():   # juliet would reload old posteriors instead of refitting
            if not force:
                print(f"skip {rdir}: exists (use --force to refit)")
                continue
            shutil.rmtree(rdir)
        rdir.mkdir(parents=True)
        shift = int(inp["shifts"][k])
        jobs = []
        for j, b in enumerate(bins):
            lc = np.loadtxt(b / "lc.dat", usecols=[0, 2] + list(range(4, 4 + len(names))))
            t, e, X = lc[:, 0], lc[:, 1], lc[:, 2:]
            f = inp[f"clean_{j}"] + np.roll(inp[f"resid_{j}"], shift)
            priors = {kk: v for kk, v in read_priors(b / "priors.dat").items()
                      if not kk.startswith("GP_")}
            gp = None
            if gp_rho is not None:
                tr = train_gp_out_of_transit(t, f, e, X, out_of_transit_mask(t, *window),
                                             float(origin), rho=gp_rho)
                if tr is not None:
                    priors[f"GP_sigma_{det}"] = {"distribution": "fixed",
                                                 "hyperparameters": float(tr["GP_sigma"])}
                    priors[f"GP_rho_{det}"] = {"distribution": "fixed",
                                               "hyperparameters": float(tr["GP_rho"])}
                    gp = {"origin": float(origin)}
            jobs.append((j, str(b), str(rdir / b.name), det, X, f, priors, gp))
        with Pool(cpus) as pool:
            results = sorted(pool.map(_fit_channel, jobs))
        with open(rdir / "spectrum.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["wave_um", "depth_ppm", "depth_err_ppm", "truth_ppm"])
            for j, depth, err in results:
                w.writerow([inp["wave"][j], depth * 1e6, err * 1e6, inp["truth_ppm"][j]])
        print(f"{slug} {visit} {det} {signal} r{k:03d}: {len(results)} channels")


# -------------------- report --------------------


def _index(wave, d, e, band):
    inb = (wave >= band[0]) & (wave <= band[1])
    wi, wo = 1 / e[inb] ** 2, 1 / e[~inb] ** 2
    val = np.sum(wi * d[inb]) / wi.sum() - np.sum(wo * d[~inb]) / wo.sum()
    return val, float(np.hypot(1 / np.sqrt(wi.sum()), 1 / np.sqrt(wo.sum())))


def report(out: Path) -> None:
    rows, pooled = [], {s: {"z": [], "iz": []} for s in SIGNALS}
    for prep in sorted(out.glob("*/*/*/*/prepare.json")):
        d = prep.parent
        meta = json.load(open(prep))
        inp = np.load(d / "inputs.npz")
        band = CH4 if meta["detector"] == "NRS1" else CO2
        wave, truth = inp["wave"], inp["truth_ppm"]
        it_true, _ = _index(wave, truth, inp["survey_err_ppm"], band)
        z, dz, iz, frac = [], [], [], []
        for s in sorted(d.glob("r[0-9][0-9][0-9]/spectrum.csv")):
            r = read_spectrum(s)
            z.append((r["depth_ppm"] - truth) / r["depth_err_ppm"])
            dz.append(r["depth_ppm"] - truth)
            iv, ie = _index(wave, r["depth_ppm"], r["depth_err_ppm"], band)
            iz.append((iv - it_true) / ie)
            if meta["signal"] == "band":
                # Recovered fraction of the injected band, against the survey spectrum.
                rec = r["depth_ppm"] - inp["survey_depth_ppm"]
                w = 1 / r["depth_err_ppm"] ** 2
                frac.append(np.sum(w * rec * inp["delta_ppm"]) / np.sum(w * inp["delta_ppm"] ** 2))
        if not z:
            continue
        z, iz = np.array(z), np.array(iz)
        pooled[meta["signal"]]["z"].append(z.ravel())
        pooled[meta["signal"]]["iz"].append(iz)
        rows.append({"slug": meta["slug"], "visit": meta["visit"], "detector": meta["detector"],
                     "signal": meta["signal"], "amplitude_ppm": round(meta["amplitude_ppm"], 1),
                     "n_real": len(iz),
                     "bias_sigma": round(float(np.mean(z)), 3),
                     "bias_ppm": round(float(np.mean(dz)), 1),
                     "cover_1sigma": round(float(np.mean(np.abs(z) < 1)), 3),
                     "cover_2sigma": round(float(np.mean(np.abs(z) < 2)), 3),
                     "z_std": round(float(np.std(z)), 3),
                     "index_bias_sigma": round(float(np.mean(iz)), 3),
                     "index_z_std": round(float(np.std(iz)), 3),
                     "index_fp_2sigma": round(float(np.mean(np.abs(iz) > 2)), 3),
                     "index_fp_3sigma": round(float(np.mean(np.abs(iz) > 3)), 3),
                     "band_recovered_fraction": (round(float(np.mean(frac)), 3) if frac else "")})
    if not rows:
        raise SystemExit(f"No fitted realisations under {out}.")
    with open(out / "injection_recovery_report.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    for s, v in pooled.items():
        if v["z"]:
            z, iz = np.concatenate(v["z"]), np.concatenate(v["iz"])
            print(f"POOLED {s}: channels n={z.size} bias {z.mean():+.3f} sigma, "
                  f"cover 1s {np.mean(np.abs(z) < 1):.3f} (0.683) 2s {np.mean(np.abs(z) < 2):.3f} (0.954); "
                  f"index n={iz.size} bias {iz.mean():+.2f}, std {iz.std():.2f}, "
                  f"|z|>2 {np.mean(np.abs(iz) > 2):.3f} (0.046), |z|>3 {np.mean(np.abs(iz) > 3):.3f} (0.003)")


# -------------------- sbatch --------------------

SBATCH = """\
#!/bin/bash
#SBATCH --account={account}
#SBATCH --job-name=inj_recovery
#SBATCH --time={time}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --array=1-{n}
#SBATCH --output=%x-%A_%a.out

# Injection-recovery (scripts/patchwork/injection_recovery_test.py). Reads the
# survey products under {root} read-only; each array task writes only its own
# {out}/<slug>/<visit>/<det>/<signal> directory.
module load StdEnv/2023 python/3.13.2
source {aster_env}/bin/activate
export PYTHONPATH={aster_repo}${{PYTHONPATH:+:$PYTHONPATH}}
export OMP_NUM_THREADS=1

read SLUG VISIT DET SIGNAL < <(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {tasks})
S={aster_repo}/scripts/patchwork/injection_recovery_test.py
python $S prepare --root {root} --out {out} --slug $SLUG --visit $VISIT --detector $DET \\
    --signal $SIGNAL --n-real {n_real} --amp-sigma {amp_sigma} || exit 1
# Restartable: finished realisations are skipped unless FORCE=1.
python $S fit --root {root} --out {out} --slug $SLUG --visit $VISIT --detector $DET \\
    --signal $SIGNAL --cpus $SLURM_CPUS_PER_TASK ${{FORCE:+--force}}
"""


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
        s.add_argument("--signal", required=True, choices=SIGNALS)
        if name == "prepare":
            s.add_argument("--amp-sigma", type=float, default=DEFAULT_AMP_SIGMA)
            s.add_argument("--n-real", type=int, default=DEFAULT_N_REAL)
        else:
            s.add_argument("--realisations", type=int, nargs="*", default=None)
            s.add_argument("--cpus", type=int, default=1)
            s.add_argument("--force", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    b = sub.add_parser("sbatch")
    b.add_argument("--root", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("targets", nargs="+", help="SLUG:visit, e.g. K2_18_b:o004")
    b.add_argument("--n-real", type=int, default=DEFAULT_N_REAL)
    b.add_argument("--amp-sigma", type=float, default=DEFAULT_AMP_SIGMA)
    b.add_argument("--account", default="def-ncowan")
    b.add_argument("--time", default="24:00:00")
    b.add_argument("--cpus", type=int, default=8)
    b.add_argument("--mem", default="8G")
    b.add_argument("--aster-env", default="~/aster/aster-env")
    b.add_argument("--aster-repo", default="~/aster/maiea")
    a = ap.parse_args()
    x = lambda s: Path(os.path.expanduser(s))  # noqa: E731
    if a.cmd == "prepare":
        prepare(x(a.root), x(a.out), a.slug, a.visit, a.detector, a.signal, a.amp_sigma, a.n_real)
    elif a.cmd == "fit":
        fit(x(a.root), x(a.out), a.slug, a.visit, a.detector, a.signal, a.realisations,
            a.cpus, a.force)
    elif a.cmd == "report":
        report(x(a.out))
    else:
        root, out = x(a.root), x(a.out)
        out.mkdir(parents=True, exist_ok=True)
        lines = []
        for t in a.targets:
            slug, visit = t.split(":")
            for det in ("NRS1", "NRS2"):
                if not survey_paths(root, slug, visit, det)["white"].exists():
                    print(f"skip {slug} {visit} {det}: no survey fit", file=sys.stderr)
                    continue
                lines += [f"{slug} {visit} {det} {sig}" for sig in SIGNALS]
        tasks = out / "tasks.txt"
        tasks.write_text("\n".join(lines) + "\n")
        script = out / "inj_recovery.sbatch"
        script.write_text(SBATCH.format(account=a.account, time=a.time, cpus=a.cpus, mem=a.mem,
                                        n=len(lines), root=root, out=out, tasks=tasks,
                                        aster_env=a.aster_env, aster_repo=a.aster_repo,
                                        n_real=a.n_real, amp_sigma=a.amp_sigma))
        print(f"{len(lines)} tasks -> {tasks}\nsubmit (no venv active): sbatch {script}")


if __name__ == "__main__":
    main()
