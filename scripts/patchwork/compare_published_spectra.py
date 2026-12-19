#!/usr/bin/env python
"""Channel-by-channel comparison of the Patchwork spectra with published ones.

Every published G395H spectrum of the same exposures that its authors
deposited is rebinned onto the Patchwork R=100 channels of the matching
visit and detector: each published point goes to the channel containing
its centre, inverse-variance weighted, and a channel is compared only if
the published points assigned to it cover at least half its width.

Per visit x detector x published reduction:
  offset     inverse-variance mean of (Patchwork - published)
  chi2_shape sum (d_j - offset)^2 / (sig_pw^2 + sig_pub^2), dof n - 1
  CH4 / CO2  the survey band indices (diagnostics.py definitions) on both

Both reductions are made from the same photons, so their noise is shared
and chi2_shape with summed variances sits BELOW its dof for two reductions
that agree. It is therefore calibrated against the same statistic between
two published reductions of the same visit (rows with ``ours=False``),
which is what "agrees as well as the literature agrees with itself" means.

    python scripts/patchwork/compare_published_spectra.py \\
        ~/Patchwork_v17_products ~/Patchwork_v17_products/literature_spectra OUTDIR

Read-only on both inputs; writes OUTDIR/published_comparison.csv.
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

DETECTOR_SPLIT_UM = 3.78           # NRS1 / NRS2 boundary for combined files
MIN_COVERAGE = 0.5
CH4 = (3.17, 3.45)
CO2 = (4.20, 4.42)


# -------------------- readers --------------------
# Each returns {"wave", "half", "depth_ppm", "err_ppm"} over both detectors.


def _h5(path, depth_key="transit_depth", err_key="transit_depth_error", scale=1e6):
    import h5py
    with h5py.File(path, "r") as h:
        w = np.asarray(h["central_wavelength"] if "central_wavelength" in h else h["wavelength"])
        d = np.asarray(h[depth_key], dtype=float) * scale
        e = np.asarray(h[err_key], dtype=float) * scale
        half = (np.asarray(h["bin_half_width"]) if "bin_half_width" in h else None)
    return _finish(w, half, d, e)


def _tiberius_h5(path):
    return _h5(path, "dppm", "dppm_error", 1.0)


def _netcdf3(path):
    from scipy.io import netcdf_file
    f = netcdf_file(path, "r", mmap=False)
    v = f.variables
    out = _finish(np.array(v["wavelength"][:]), None,
                  np.array(v["transit_depth"][:]) * 1e6, np.array(v["transit_depth_error"][:]) * 1e6)
    f.close()
    return out


def _table(path, cols, *, scale=1.0, half_scale=1.0, err_cols=None, delimiter=None):
    """Plain table; ``cols`` = (wave, half/width, depth, err) column indices."""
    with open(path) as fh:   # skip any header line that is not a number
        lines = [l for l in fh if l.strip() and not l.lstrip().startswith("#")]
    while lines and not lines[0].lstrip()[0] in "0123456789.-+":
        lines.pop(0)
    a = np.genfromtxt(lines, delimiter=delimiter)
    a = a[np.all(np.isfinite(a), axis=1)]
    w, h, d = a[:, cols[0]], a[:, cols[1]] * half_scale, a[:, cols[2]] * scale
    e = (np.mean([a[:, c] for c in err_cols], axis=0) if err_cols else a[:, cols[3]]) * scale
    return _finish(w, h, d, e)


def _finish(w, half, d, e):
    """Sort, drop non-finite points, and set each bin's half-width.

    The half-width is taken from the point spacing, not from the file:
    three of the deposits label a half-width as a full width or quote a
    quarter of the spacing (Luque+2025 ``bin_width``, Ahrer+2025 Eureka!
    ``wvl_fullwidth``, Teske+2025 Tiberius ``bin_half_width``), and the
    spacing is what the coverage test needs. ``half`` is accepted for
    the call signature only.
    """
    w = np.asarray(w, dtype=float)
    order = np.argsort(w)
    w = w[order]
    d, e = np.asarray(d, float)[order], np.asarray(e, float)[order]
    keep = np.isfinite(w) & np.isfinite(d) & np.isfinite(e) & (e > 0)
    w, d, e = w[keep], d[keep], e[keep]
    gap = np.diff(w)
    left = np.r_[np.inf, gap]
    right = np.r_[gap, np.inf]
    spacing = np.minimum(left, right)          # the smaller side skips the detector gap
    spacing[~np.isfinite(spacing)] = np.median(gap)
    return {"wave": w, "half": 0.5 * spacing, "depth_ppm": d, "err_ppm": e}


def _concat(*specs):
    return _finish(np.concatenate([s["wave"] for s in specs]),
                   np.concatenate([s["half"] for s in specs]),
                   np.concatenate([s["depth_ppm"] for s in specs]),
                   np.concatenate([s["err_ppm"] for s in specs]))


# -------------------- the published spectra --------------------
# (planet slug, our visit) -> {label: loader}. Visit matching is by the
# published mid-transit time; MAST observation numbers are not
# chronological (TOI-776 b: published visit 1 is o006).

def catalogue(lit: Path) -> dict[tuple[str, str], dict[str, tuple[str, callable]]]:
    z, o = lit / "zenodo", lit / "osf"
    k218 = lambda p, **kw: _concat(*(_table(z / "15685551" / f"{p}_K2-18b_NIRSpec_G395H_NRS{n}_R200.csv",  # noqa: E731
                                            (0, 1, 2, 3), half_scale=0.5, delimiter=",", **kw)
                                     for n in (1, 2)))
    gj_e = lambda v: _table(z / "15273592" / f"GJ3090b_visit{v}_NIRSpec_transmission_spectrum_Eureka.txt",  # noqa: E731
                            (0, 1, 2, 3), scale=1e6, half_scale=0.5, err_cols=(3, 4))
    gj_x = lambda v: _table(z / "15273592" / f"GJ3090b_visit{v}_NIRSpec_transmission_spectrum_exoTEDRF.csv",  # noqa: E731
                            (0, 1, 2, 3), delimiter=",")
    tib776c = lambda v: _concat(*(_tiberius_h5(z / "14841601" / f"Tiberius-TOI-776p01-spectrum_n{n}v{v}.h5")  # noqa: E731
                                  for n in (1, 2)))
    jexo = lambda f: _table(f, (0, 1, 2, 3), scale=1e6)  # noqa: E731
    src = {
        ("TOI_776_b", "o006"): {
            "Alderson+2025 ExoTiC-JEDI": ("Alderson et al. 2025, Zenodo 14720057", lambda: _h5(
                z / "14720057" / "transit-spectrum-TOI_776_02_v1-G395H-30pix-least-sqs-x_y-LA_final.nc")),
            "Alderson+2025 Eureka!": ("Alderson et al. 2025, Zenodo 14720057", lambda: _h5(
                z / "14720057" / "Spectrum-TOI776b-visit1-G395H-30pix-MCMC-NW.nc"))},
        ("TOI_776_b", "o005"): {
            "Alderson+2025 ExoTiC-JEDI": ("Alderson et al. 2025, Zenodo 14720057", lambda: _h5(
                z / "14720057" / "transit-spectrum-TOI_776_02_v2-G395H-30pix-least-sqs-x_y-LA_final.nc")),
            "Alderson+2025 Eureka!": ("Alderson et al. 2025, Zenodo 14720057", lambda: _h5(
                z / "14720057" / "Spectrum-TOI776b-visit2-G395H-30pix-MCMC-NW.nc"))},
        ("TOI_776_c", "o003"): {
            "Teske+2025 Eureka!": ("Teske et al. 2025, Zenodo 14841601", lambda: _h5(
                z / "14841601" / "Eureka-Spectrum-TOI776c-visit1-G395H-30pix.nc")),
            "Teske+2025 Tiberius": ("Teske et al. 2025, Zenodo 14841601", lambda: tib776c(1))},
        ("TOI_776_c", "o004"): {
            "Teske+2025 Eureka!": ("Teske et al. 2025, Zenodo 14841601", lambda: _h5(
                z / "14841601" / "Eureka-Spectrum-TOI776c-visit2-G395H-30pix.nc")),
            "Teske+2025 Tiberius": ("Teske et al. 2025, Zenodo 14841601", lambda: tib776c(2))},
        ("HD_15337_c", "o018"): {
            "Wallack+2026 Eureka!": ("Wallack et al. 2026, Zenodo 15360236", lambda: _h5(
                z / "15360236" / "Spectrum-HD15337c-Visit1-G395H-30pix-MCMC-Eureka.nc")),
            "Wallack+2026 Tiberius": ("Wallack et al. 2026, Zenodo 15360236", lambda: _netcdf3(
                z / "15360236" / "Spectrum-HD15337c-Visit1-G395H-30pix-MCMC-Tiberius.nc"))},
        ("HD_15337_c", "o019"): {
            "Wallack+2026 Eureka!": ("Wallack et al. 2026, Zenodo 15360236", lambda: _h5(
                z / "15360236" / "Spectrum-HD15337c-Visit2-G395H-30pix-MCMC-Eureka.nc")),
            "Wallack+2026 Tiberius": ("Wallack et al. 2026, Zenodo 15360236", lambda: _netcdf3(
                z / "15360236" / "Spectrum-HD15337c-Visit2-G395H-30pix-MCMC-Tiberius.nc"))},
        ("GJ_3090_b", "o013"): {
            "Ahrer+2025 exoTEDRF": ("Ahrer et al. 2025, Zenodo 15273592", lambda: gj_x(1)),
            "Ahrer+2025 Eureka!": ("Ahrer et al. 2025, Zenodo 15273592", lambda: gj_e(1))},
        ("GJ_3090_b", "o014"): {
            "Ahrer+2025 exoTEDRF": ("Ahrer et al. 2025, Zenodo 15273592", lambda: gj_x(2)),
            "Ahrer+2025 Eureka!": ("Ahrer et al. 2025, Zenodo 15273592", lambda: gj_e(2))},
        ("K2_18_b", "o001"): {
            "Luque+2025 exoTEDRF": ("Luque et al. 2025, Zenodo 15685551", lambda: k218("exoTEDRF")),
            "Luque+2025 Eureka!": ("Luque et al. 2025, Zenodo 15685551", lambda: k218("Eureka")),
            "Luque+2025 SPARTA": ("Luque et al. 2025, Zenodo 15685551",
                                  lambda: _concat(*(_table(
                                      z / "15685551" / f"SPARTA_K2-18b_NIRSpec_G395H_NRS{n}_R200.csv",
                                      (0, 1, 2, 3), half_scale=0.5, delimiter=",", err_cols=(3, 4))
                                      for n in (1, 2))))},
        ("LTT_3780_c", "o005"): {
            "Rigby+2025 JExoRES": ("Rigby et al. 2025, OSF wsjmu", lambda: _concat(*(jexo(
                o / "wsjmu" / f"TOI-732c_nirspec_g395h_nrs{n}.txt") for n in (1, 2))))},
        ("TOI_1231_b", "o002"): {
            "Sarkar+2026 JExoRES": ("Sarkar et al. 2026, OSF mryd6", lambda: _concat(*(jexo(
                o / "mryd6" / f"TOI-1231b_nirspec_g395h_nrs{n}_JexoRes.txt") for n in (1, 2)))),
            "Sarkar+2026 JexoPipe": ("Sarkar et al. 2026, OSF mryd6", lambda: _concat(*(jexo(
                o / "mryd6" / f"TOI-1231b_nirspec_g395h_nrs{n}_JexoPipe.txt") for n in (1, 2))))},
    }
    return src


# -------------------- comparison --------------------


def read_patchwork(path: Path) -> dict[str, np.ndarray]:
    lines = [l for l in open(path) if not l.lstrip('"').startswith("#")]
    rows = list(csv.DictReader(lines))
    return {k: np.array([float(r[k]) for r in rows])
            for k in ("wave_um", "wave_err_um", "depth_ppm", "depth_err_ppm")}


def rebin(pub: dict, wave: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Published points onto channels [wave-half, wave+half) by centre."""
    d = np.full(wave.size, np.nan)
    e = np.full(wave.size, np.nan)
    for j, (c, h) in enumerate(zip(wave, half)):
        m = (pub["wave"] >= c - h) & (pub["wave"] < c + h)
        if not m.any() or np.sum(2 * pub["half"][m]) < MIN_COVERAGE * 2 * h:
            continue
        w = 1.0 / pub["err_ppm"][m] ** 2
        d[j] = np.sum(w * pub["depth_ppm"][m]) / w.sum()
        e[j] = 1.0 / np.sqrt(w.sum())
    return d, e


def band_index(wave, d, e, band):
    inb = (wave >= band[0]) & (wave <= band[1])
    if inb.sum() < 2 or (~inb).sum() < 3:
        return np.nan, np.nan
    wi, wo = 1 / e[inb] ** 2, 1 / e[~inb] ** 2
    mi, mo = np.sum(wi * d[inb]) / wi.sum(), np.sum(wo * d[~inb]) / wo.sum()
    return mi - mo, float(np.hypot(1 / np.sqrt(wi.sum()), 1 / np.sqrt(wo.sum())))


def compare(a, ae, b, be, wave, det):
    from scipy import stats
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 4:
        return None
    dd, ee = a[ok] - b[ok], np.hypot(ae[ok], be[ok])
    w = 1 / ee ** 2
    off = float(np.sum(w * dd) / w.sum())
    chi = float(np.sum(((dd - off) / ee) ** 2))
    band = CH4 if det == "NRS1" else CO2
    ia, iae = band_index(wave[ok], a[ok], ae[ok], band)
    ib, ibe = band_index(wave[ok], b[ok], be[ok], band)
    return {"n": n, "offset_ppm": off, "offset_err_ppm": float(1 / np.sqrt(w.sum())),
            "chi2_shape": chi, "dof": n - 1, "chi2_nu": chi / (n - 1),
            "p": float(stats.chi2.sf(chi, n - 1)),
            "corr": float(np.corrcoef(a[ok] - np.average(a[ok], weights=1 / ae[ok] ** 2),
                                      b[ok] - np.average(b[ok], weights=1 / be[ok] ** 2))[0, 1]),
            "band": "CH4" if det == "NRS1" else "CO2",
            "index_a_ppm": ia, "index_a_err": iae, "index_b_ppm": ib, "index_b_err": ibe,
            "err_ratio_median": float(np.median(ae[ok] / be[ok]))}


def main(products: Path, lit: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (slug, visit), sources in catalogue(lit).items():
        planet = json.load(open(products / slug / "patchwork_summary.json"))["planet_name"]
        for det in ("NRS1", "NRS2"):
            pw = read_patchwork(products / slug / "fits" / visit / det.lower()
                                / "spectro" / "transmission_spectrum.csv")
            binned = {}
            for label, (ref, load) in sources.items():
                binned[label] = (ref, *rebin(load(), pw["wave_um"], pw["wave_err_um"]))
            # Patchwork against each published reduction ...
            pairs = [("Patchwork v1.7", label, pw["depth_ppm"], pw["depth_err_ppm"],
                      binned[label][1], binned[label][2], binned[label][0], True)
                     for label in binned]
            # ... and the published reductions against each other (calibration).
            pairs += [(la, lb, binned[la][1], binned[la][2], binned[lb][1], binned[lb][2],
                       binned[la][0], False)
                      for la, lb in itertools.combinations(binned, 2)]
            for la, lb, a, ae, b, be, ref, ours in pairs:
                r = compare(a, ae, b, be, pw["wave_um"], det)
                if r is None:
                    print(f"skip {planet} {visit} {det} {la} vs {lb}: <4 shared channels",
                          file=sys.stderr)
                    continue
                rows.append({"planet": planet, "visit": visit, "detector": det,
                             "a": la, "b": lb, "ours": ours, "reference": ref, **r})
    with open(out / "published_comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['planet']:11s} {r['visit']} {r['detector']} {r['a'][:22]:22s} vs {r['b'][:26]:26s} "
              f"n={r['n']:2d} off={r['offset_ppm']:+6.0f}±{r['offset_err_ppm']:3.0f} "
              f"chi2={r['chi2_shape']:5.1f}/{r['dof']:2d} corr={r['corr']:+.2f} "
              f"{r['band']} {r['index_a_ppm']:+5.0f}±{r['index_a_err']:3.0f} vs "
              f"{r['index_b_ppm']:+5.0f}±{r['index_b_err']:3.0f} errratio={r['err_ratio_median']:.2f}")


if __name__ == "__main__":
    main(*(Path(a).expanduser() for a in sys.argv[1:4]))
