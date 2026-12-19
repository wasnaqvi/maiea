#!/usr/bin/env python
"""How much transit is in the PCA regressors, and what it does to each channel.

The PCA regressors are built from the relative pixel flux F_ij / sum F
over ALL integrations, in transit included. Dividing by the total cancels
the grey part of the transit but not the chromatic part: a pixel whose
wavelength sits in an absorption band dims by (delta_lambda - mean delta)
x T(t) relative to the rest, so a component can carry a copy of the
transit's spectral structure.

If component k contains A_k * T(t) (T = transit shape, 1 at full depth),
a channel fit with a free coefficient theta_jk absorbs theta_jk * A_k of
depth: with data = 1 - delta T + sum c S and PC_k = A_k T + S_k, the
least-squares solution is theta = c and delta_hat = delta + sum theta A.
That bias is chromatic whenever theta_jk varies with wavelength, and it
mutes a feature when it anti-correlates with the spectrum.

This script measures A_k on the stored components of every fitted visit
(regression on [1, t, t^2, T]; error by cyclic residual shifts, which
keeps the red noise), then forms each channel's implied bias
sum_k theta_jk A_k from its posterior medians. No refit, read-only.

    python scripts/patchwork/pca_transit_leakage.py ~/Patchwork_v17_products OUTDIR

Writes OUTDIR/pca_leakage_components.csv (one row per visit x detector x
component) and OUTDIR/pca_leakage_channels.csv (one row per channel).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aster_toolkit.data_reduction.juliet import _repair_batman_namespace  # noqa: E402

_repair_batman_namespace()
import batman  # noqa: E402

N_SHIFTS = 400


def read_priors(path: Path) -> dict[str, str]:
    out = {}
    for line in open(path):
        parts = line.split()
        if len(parts) >= 3:
            out[parts[0]] = parts[2]
    return out


def read_posteriors(path: Path) -> dict[str, float]:
    out = {}
    for line in open(path):
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = float(parts[1])
    return out


def read_spectrum(path: Path) -> dict[str, np.ndarray]:
    lines = [l for l in open(path) if not l.lstrip('"').startswith("#")]
    rows = list(csv.DictReader(lines))
    return {k: np.array([float(r[k]) for r in rows])
            for k in ("wave_um", "depth_ppm", "depth_err_ppm")}


def transit_shape(time, pri, det, depth):
    """Transit dip divided by the depth: ~1 at mid-transit, 0 outside."""
    params = batman.TransitParams()
    params.t0 = float(pri["t0_p1"])
    params.per = float(pri["P_p1"])
    params.rp = np.sqrt(depth)
    params.a = float(pri["a_p1"])
    params.inc = np.degrees(np.arccos(float(pri["b_p1"]) / params.a))
    params.ecc, params.w = 0.0, 90.0
    q1, q2 = (float(pri[f"q{i}_{det}"].split(",")[0]) for i in (1, 2))
    params.u = [2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)]
    params.limb_dark = "quadratic"
    m = batman.TransitModel(params, time)
    return (1.0 - m.light_curve(params)) / depth


def transit_content(pc, T, tt):
    """Coefficient of T in pc ~ 1 + t + t^2 + T, with a cyclic-shift error."""
    base = np.c_[np.ones_like(tt), tt, tt ** 2]
    A = np.c_[base, T]
    coef, *_ = np.linalg.lstsq(A, pc, rcond=None)
    # Null: residuals of the T-free fit, cyclically shifted, refitted with T.
    c0, *_ = np.linalg.lstsq(base, pc, rcond=None)
    fit0 = base @ c0
    r0 = pc - fit0
    shifts = np.linspace(0, r0.size, N_SHIFTS, endpoint=False).astype(int)[1:]
    null = np.array([np.linalg.lstsq(A, fit0 + np.roll(r0, s), rcond=None)[0][3]
                     for s in shifts])
    return coef[3], np.std(null)


def main(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    comp_rows, chan_rows = [], []
    for summary in sorted(root.glob("*/patchwork_summary.json")):
        slug = summary.parent.name
        planet = json.load(open(summary))["planet_name"]
        for vdir in sorted(p for p in (summary.parent / "fits").iterdir() if p.is_dir()):
            for det in ("NRS1", "NRS2"):
                sdir = vdir / det.lower() / "spectro"
                bins = sorted(sdir.glob("bin[0-9][0-9][0-9]"))
                if not bins:
                    continue
                white = json.load(open(vdir / det.lower() / "white_fit_summary.json"))
                names = white["regressor_names"]
                pcs = [i for i, n in enumerate(names) if n.startswith("pca_")]
                if not pcs:
                    continue
                lc = np.loadtxt(bins[0] / "lc.dat", usecols=range(4, 4 + len(names)))
                time = np.loadtxt(bins[0] / "lc.dat", usecols=0)
                pri = read_priors(bins[0] / "priors.dat")
                depth = white["depth_ppm"]["median"] * 1e-6
                T = transit_shape(time, pri, det, depth)
                tt = (time - time.mean()) / np.ptp(time)
                A, Ae = {}, {}
                for i in pcs:
                    a, ae = transit_content(lc[:, i], T, tt)
                    A[i], Ae[i] = a, ae
                    comp_rows.append(dict(planet=planet, slug=slug, visit=vdir.name, detector=det,
                                          component=names[i], A=a, A_err=ae, z=a / ae,
                                          pc_rms=float(np.std(lc[:, i]))))
                spec = read_spectrum(sdir / "transmission_spectrum.csv")
                if spec["wave_um"].size != len(bins):
                    print(f"skip {slug} {vdir.name} {det}: {len(bins)} bins vs "
                          f"{spec['wave_um'].size} spectrum rows", file=sys.stderr)
                    continue
                for j, b in enumerate(bins):
                    post = read_posteriors(b / "posteriors.dat")
                    bias = sum(post.get(f"theta{i}_{det}", 0.0) * A[i] for i in pcs) * 1e6
                    bias_err = np.sqrt(sum((post.get(f"theta{i}_{det}", 0.0) * Ae[i]) ** 2
                                           for i in pcs)) * 1e6
                    chan_rows.append(dict(planet=planet, slug=slug, visit=vdir.name, detector=det,
                                          wave_um=spec["wave_um"][j], depth_ppm=spec["depth_ppm"][j],
                                          depth_err_ppm=spec["depth_err_ppm"][j],
                                          bias_ppm=bias, bias_err_ppm=bias_err))
    for name, rows in (("pca_leakage_components.csv", comp_rows),
                       ("pca_leakage_channels.csv", chan_rows)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(comp_rows)} components, {len(chan_rows)} channels -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
