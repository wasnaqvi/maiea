#!/usr/bin/env python3
"""Build the Patchwork I Zenodo data release from the v1.7 products.

Usage:
    python build_zenodo_release.py PRODUCTS_DIR OUT_DIR [--doi 10.5281/zenodo.NNNN]

Writes one zip per planet plus summary tables, README, licence, CITATION.cff
and SHA256 checksums into OUT_DIR. The products directory is only read.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile

import numpy as np

# Folder on disk -> (release slug, display name). Order = Table 1 (by Teq).
SAMPLE = [
    ("K2_18_b", "K2_18_b", "K2-18 b"),
    ("TOI_4336_A_b", "TOI_4336_A_b", "TOI-4336 A b"),
    ("TOI_1231_b", "TOI_1231_b", "TOI-1231 b"),
    ("TOI_1468_c", "TOI_1468_c", "TOI-1468 c"),
    ("LTT_3780_c", "LTT_3780_c", "LTT 3780 c"),
    ("TOI_270_d", "TOI_270_d", "TOI-270 d"),
    ("TOI_776_c", "TOI_776_c", "TOI-776 c"),
    ("TOI_270_c", "TOI_270_c", "TOI-270 c"),
    ("TOI_776_b", "TOI_776_b", "TOI-776 b"),
    ("GJ_1214_b", "GJ_1214_b", "GJ 1214 b"),
    ("HD_15337_c", "HD_15337_c", "HD 15337 c"),
    ("TOI_836_01", "TOI_836_c", "TOI-836 c"),
    ("GJ_9827_d", "GJ_9827_d", "GJ 9827 d"),
    ("HIP_9618_b", "HIP_9618_b", "HIP 9618 b"),
    ("TOI_451_d", "TOI_451_d", "TOI-451 d"),
    ("GJ_3090_b", "GJ_3090_b", "GJ 3090 b"),
    ("TOI_451_c", "TOI_451_c", "TOI-451 c"),
    ("HD_15337_b", "HD_15337_b", "HD 15337 b"),
    ("TOI_125_b", "TOI_125_b", "TOI-125 b"),
]
# Not a survey planet (below the radius cut) but its exposure holds the
# second TOI-270 d transit, fitted with two planets.
COMPANIONS = [("TOI_270_b", "TOI_270_b", "TOI-270 b")]

RENAMES = [("TOI_836_01", "TOI_836_c"), ("TOI-836.01", "TOI-836 c"),
           # "fit version" is obsolete terminology: the release says "Patchwork v1.7"
           ("juliet fit v1.7", "juliet fit, Patchwork v1.7"), ("fit v1.7", "Patchwork v1.7"),
           ("fit_versions", "patchwork_versions"), ("fit_version", "patchwork_version")]
SKIP_EXT = {".svg", ".npz", ".png"}
SKIP_NAMES = {".DS_Store"}
TEXT_EXT = {".json", ".csv", ".dat", ".tsv", ".txt", ".md"}

DATE = dt.date.today().isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def renamed_text(data: bytes) -> bytes:
    s = data.decode("utf-8")
    for a, b in RENAMES:
        s = s.replace(a, b)
    return s.encode("utf-8")


def npz_to_csv(path):
    d = np.load(path)
    cols = ["index", "time", "flux", "flux_err", "model", "residual", "gp", "oot_mask"]
    cols = [c for c in cols if c in d.files]
    out = io.StringIO()
    det = str(d["detector"]) if "detector" in d.files else ""
    out.write(f"# Patchwork v1.7 white light curve, detector={det}; time is BJD_TDB; "
              "model = transit x systematics; gp = GP component (trained out of transit, "
              "then fixed); oot_mask = 1 for out-of-transit integrations used to train the GP\n")
    out.write(",".join("time_bjd_tdb" if c == "time" else c for c in cols) + "\n")
    arrs = [np.asarray(d[c]) for c in cols]
    for row in zip(*arrs):
        vals = []
        for c, v in zip(cols, row):
            if c in ("index",):
                vals.append(str(int(v)))
            elif c == "oot_mask":
                vals.append(str(int(bool(v))))
            elif c == "time":
                vals.append(f"{float(v):.8f}")
            else:
                vals.append(f"{float(v):.10g}")
        out.write(",".join(vals) + "\n")
    return out.getvalue().encode()


def csv_to_taurex(csv_bytes, header):
    """Combined spectrum csv (ppm) -> TauREx observed-spectrum .dat."""
    lines = [l for l in csv_bytes.decode().splitlines() if l and not l.startswith('"#')
             and not l.startswith("#")]
    rdr = csv.DictReader(lines)
    out = io.StringIO()
    out.write("# wavelength_um  transit_depth  depth_err  bin_width_um\n")
    out.write(f"# {header}\n")
    for r in rdr:
        w = float(r["wave_um"]); we = float(r["wave_err_um"])
        out.write(f"{w:.6f}  {float(r['depth_ppm'])*1e-6:.8f}  "
                  f"{float(r['depth_err_ppm'])*1e-6:.8f}  {2*we:.6f}\n")
    return out.getvalue().encode()


def build_planet_zip(products, out_dir, folder, slug, name, notes):
    src = os.path.join(products, folder)
    zpath = os.path.join(out_dir, f"patchwork_v1_{slug}.zip")
    n = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for root, dirs, files in os.walk(src):
            dirs.sort()
            for fn in sorted(files):
                if fn in SKIP_NAMES:
                    continue
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, src)
                arc = os.path.join(slug, rel)
                ext = os.path.splitext(fn)[1].lower()
                if ext == ".npz" and fn == "white_lightcurve_residuals.npz":
                    z.writestr(os.path.join(os.path.dirname(arc), "white_lightcurve.csv"),
                               npz_to_csv(full))
                    n += 1
                    continue
                if ext in SKIP_EXT:
                    continue
                data = open(full, "rb").read()
                if ext in TEXT_EXT:
                    data = renamed_text(data)
                z.writestr(arc, data)
                n += 1
                # TauREx versions of the combined spectra
                if rel.startswith("combined") and fn.endswith("_transmission_spectrum.csv"):
                    det = "NRS1" if "nrs1" in fn else "NRS2"
                    z.writestr(arc.replace(".csv", "_taurex.dat"),
                               csv_to_taurex(data, f"{name} {det} combined, Patchwork v1.7, R=100"))
                    n += 1
    notes.append((slug, n, os.path.getsize(zpath)))
    return zpath


def long_spectra_table(products, out_dir):
    path = os.path.join(out_dir, "patchwork_spectra_R100.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["planet", "detector", "spectrum", "wave_um", "wave_err_um",
                    "depth_ppm", "depth_err_ppm", "resid_rms_ppm"])
        for folder, slug, name in SAMPLE:
            for det in ("nrs1", "nrs2"):
                for kind, p in (("combined", f"{folder}/combined/combined_{det}_transmission_spectrum.csv"),):
                    fp = os.path.join(products, p)
                    if not os.path.exists(fp):
                        continue
                    lines = [l for l in open(fp).read().splitlines()
                             if l and not l.startswith('"#') and not l.startswith("#")]
                    for r in csv.DictReader(lines):
                        w.writerow([name, det.upper(), kind, r["wave_um"], r["wave_err_um"],
                                    r["depth_ppm"], r["depth_err_ppm"], r.get("resid_rms_ppm", "")])
    return path


def med(d, key):
    v = d.get(key)
    if isinstance(v, dict) and "median" in v:
        return v["median"], v.get("minus"), v.get("plus")
    return None, None, None


def white_fits_table(products, out_dir):
    path = os.path.join(out_dir, "patchwork_white_fits.csv")
    cols = ["planet", "visit", "program", "detector", "patchwork_version",
            "depth_ppm", "depth_minus_ppm", "depth_plus_ppm",
            "depth_initial_ppm", "depth_initial_minus_ppm", "depth_initial_plus_ppm",
            "t0_bjd_tdb", "t0_minus", "t0_plus", "a_rstar", "a_minus", "a_plus",
            "b", "b_minus", "b_plus", "white_rms_ppm",
            "beta_median_before_gp", "beta_median_after_gp",
            "gp_kernel", "gp_sigma_ppm", "gp_rho_min", "gp_n_oot",
            "n_channels", "median_depth_err_ppm", "ld_source",
            "anomaly_events", "anomaly_confirmed", "masked_integrations",
            "two_planet_fit_with"]
    rows = []
    for folder, slug, name in SAMPLE + COMPANIONS:
        s = json.load(open(os.path.join(products, folder, "patchwork_summary.json")))
        for visit, vd in sorted(s["visits"].items()):
            an = vd.get("anomaly_scan", {}) or {}
            for det, d in sorted(vd.get("fits", {}).items()):
                dep = med(d, "white_depth_ppm")
                dep1 = med(d, "white_depth_ppm_pass1")
                t0 = med(d, "t0_p1") if d.get("t0_p1") else med(d, "t0")
                a = med(d, "a_p1") if d.get("a_p1") else med(d, "a")
                b = med(d, "b_p1") if d.get("b_p1") else med(d, "b")
                nm = d.get("noise_model", {}) or {}
                tr = nm.get("gp_training", {}) or {}
                comp = d.get("companions") or d.get("shared_light_curve_with") or ""
                if isinstance(comp, (list, dict)):
                    comp = json.dumps(comp)
                masked = (an.get("masked_integrations") or {}).get(det, "")
                rows.append([name, visit, s.get("program", ""), det, d.get("fit_version", ""),
                             *dep, *dep1, *t0, *a, *b, d.get("white_rms_ppm"),
                             (d.get("rednoise") or {}).get("beta_median"),
                             (d.get("rednoise_after_gp") or {}).get("beta_median"),
                             nm.get("kind"), nm.get("GP_sigma_ppm"), nm.get("GP_rho_min"),
                             tr.get("n_oot"), d.get("n_channels"), d.get("median_depth_err_ppm"),
                             d.get("ld_source"), an.get("n_events"), an.get("n_confirmed"),
                             masked, comp])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if v is None else renamed_text(str(v).encode()).decode() for v in r])
    return path, len(rows)


def copy_renamed(src, dst):
    with open(src, "rb") as f:
        data = renamed_text(f.read())
    with open(dst, "wb") as f:
        f.write(data)


def figures_zip(products, out_dir):
    zpath = os.path.join(out_dir, "patchwork_v1_figures.zip")
    figdir = os.path.join(products, "manuscript_v17", "figures_2026-11-28")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(figdir):
            for fn in sorted(files):
                if fn.endswith(".pdf") or fn.endswith(".csv"):
                    full = os.path.join(root, fn)
                    z.write(full, os.path.join("figures", os.path.relpath(full, figdir)))
        for fn in sorted(os.listdir(os.path.join(products, "figures_sing_2026-11-28"))):
            if fn.endswith((".pdf", ".csv")):
                z.write(os.path.join(products, "figures_sing_2026-11-28", fn),
                        os.path.join("figures", "sing_stack", fn))
    return zpath


def provenance_zip(products, maia, out_dir):
    zpath = os.path.join(out_dir, "patchwork_v1_provenance.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in ("MANIFEST.tsv", "fit_versions.tsv"):
            z.writestr(os.path.join("provenance", renamed_text(fn.encode()).decode()),
                       renamed_text(open(os.path.join(products, fn), "rb").read()))
        sd = os.path.join(products, "manuscript_v17", "scripts")
        for fn in sorted(os.listdir(sd)):
            if fn.endswith((".py", ".sh")):
                z.write(os.path.join(sd, fn), os.path.join("provenance", "figure_scripts", fn))
        try:
            commit = subprocess.check_output(["git", "-C", maia, "rev-parse", "HEAD"],
                                             text=True).strip()
            dirty = subprocess.check_output(["git", "-C", maia, "status", "--short"], text=True)
        except Exception as e:  # noqa: BLE001
            commit, dirty = f"unavailable ({e})", ""
        z.writestr("provenance/code_version.txt",
                   f"MAIA/ASTER repository: https://github.com/wasnaqvi/maiea\n"
                   f"commit at packaging ({DATE}): {commit}\n"
                   f"uncommitted changes at packaging:\n{dirty}")
    return zpath


README = """# A Patchwork of Worlds I: data release (Patchwork v1.7)

Uniform reduction of {ntransits} JWST NIRSpec/G395H transits of {nplanets} sub-Neptunes,
from uncalibrated ramps to R = 100 transmission spectra with one frozen configuration.

Paper: Naqvi, Cowan, Panek & Matcheva, "A Patchwork of Worlds: A Uniform, Homogeneous
JWST NIRSpec/G395H Survey of Sub-Neptunes", submitted to PASP.
Data DOI: {doi}

## Files

| File | Contents |
|---|---|
| `patchwork_spectra_R100.csv` | Combined R = 100 spectra of every planet, NRS1 and NRS2, in one long table (ppm) |
| `patchwork_white_fits.csv` | One row per visit and detector: initial and final white-light depth, t0, a/R*, b, red-noise factor before and after the GP, GP hyper-parameters, systematics events, two-planet fits |
| `patchwork_planet_diagnostics.csv` | The per-planet diagnostics of Table 2 of the paper |
| `patchwork_repeat_visits.csv`, `patchwork_repeat_pairs.csv` | Repeat-visit consistency tests |
| `patchwork_v1_<planet>.zip` | Everything for one planet (layout below) |
| `patchwork_v1_figures.zip` | The paper figures (PDF) and the tables behind them |
| `patchwork_v1_provenance.zip` | SHA256 manifest of the products as staged from the cluster, version log of every product, figure scripts and code commit |
| `checksums.sha256` | SHA256 of every file in this record |

## Layout of a planet archive

```
<planet>/
  patchwork_summary.json                 every number the pipeline reported for this planet
  combined/combined_nrs{{1,2}}_transmission_spectrum.csv        R = 100, ppm, all visits combined
  combined/combined_nrs{{1,2}}_transmission_spectrum_taurex.dat  same, TauREx observed-spectrum format
  combined/combined_transmission_spectrum.pdf
  contamination/                          unocculted-spot check and, where applied, corrected spectrum
  fits/<visit>/
    joint/            final joint NRS1+NRS2 white-light fit (juliet lc.dat, priors.dat, posteriors.dat,
                      GP_lc_regressors.dat, summary)
    joint/pass1/      initial white-light fit, before the GP was trained and frozen
    anomalies/        accepted and rejected systematics events with the reason for each
    nrs{{1,2}}/white_lightcurve.csv          time (BJD_TDB), flux, error, model, residual, GP, out-of-transit mask
    nrs{{1,2}}/white_lightcurve_series.csv   time, flux, error, model
    nrs{{1,2}}/white_fit_summary.json, white_lightcurve_fit.pdf
    nrs{{1,2}}/spectro/transmission_spectrum.csv   per-visit R = 100 spectrum, ppm
    nrs{{1,2}}/spectro/transmission_spectrum.dat   same, TauREx format
    nrs{{1,2}}/spectro/binNNN/                     per-channel fit: lc.dat, GP_lc_regressors.dat
                                                (time, trace x/y position, trace FWHM, PCA components),
                                                priors.dat, posteriors.dat
```

Visit labels (`oNNN`) are the pipeline's directory labels. Identify a transit by its
programme and fitted mid-transit time (`t0_bjd_tdb` in `patchwork_white_fits.csv`), which
match the dates in Table 1 of the paper.

## Notes on individual planets

* TOI-270: the exposure of 2024 Aug 29 (`o016`) holds transits of c and d, and that of
  2023 Oct 4 (`o017`) holds b and d. Both are fitted with two planets. The white-light and
  per-channel fits live in `TOI_270_c/fits/o016` and `TOI_270_b/fits/o017` (planet 2 is d);
  `TOI_270_d` holds d's spectra built from them. TOI-270 b is below the radius cut and is
  included only for that reason.
* TOI-836 c is TOI-836.01 in the NASA Exoplanet Archive composite table.
* HIP 9618 b, HD 15337 c and TOI-451 c: the first two or three NRS1 channels (from 2.99 um)
  carry an unexplained excess and are excluded from the paper's statistics (Section 4).
* HD 15337 b and TOI-270 b are shallow (< 400 ppm); treat their spectra accordingly.

## Not in this version

The Stage 3 spectral time series (one-dimensional spectra of every integration, with the
trace position and width) and the observation log with MAST product names and checksums
are produced on the cluster and are added in a later version of this record.

## Software

exoTEDRF (Radica 2024), juliet (Espinoza et al. 2019), batman, dynesty, celerite,
ExoTiC-LD, scikit-learn, ASTER (Panek et al. 2026). Every product is Patchwork v1.7.

## Licence and citation

CC BY 4.0. If you use these data, cite the paper and this record (see `CITATION.cff`).
Built {date}.
"""

CFF = """cff-version: 1.2.0
message: "If you use these data, please cite the paper and this record."
title: "A Patchwork of Worlds I: uniform JWST NIRSpec/G395H transmission spectra of sub-Neptunes (data release, Patchwork v1.7)"
type: dataset
license: CC-BY-4.0
version: "1.7"
date-released: "{date}"
doi: "{doi}"
authors:
  - family-names: Naqvi
    given-names: "Wasi M. F."
    orcid: "https://orcid.org/0009-0001-9895-7593"
    affiliation: "McGill University"
  - family-names: Cowan
    given-names: "Nicolas B."
    orcid: "https://orcid.org/0000-0001-6129-5699"
    affiliation: "McGill University"
  - family-names: Panek
    given-names: Emilie
    orcid: "https://orcid.org/0009-0000-8050-5348"
    affiliation: "University of Alabama"
  - family-names: Matcheva
    given-names: Katia
    orcid: "https://orcid.org/0000-0003-3074-998X"
    affiliation: "University of Alabama"
keywords: [exoplanets, sub-Neptunes, transmission spectroscopy, JWST, NIRSpec, G395H]
"""

LICENSE = """Creative Commons Attribution 4.0 International (CC BY 4.0)

Copyright (c) 2026 Wasi M. F. Naqvi, Nicolas B. Cowan, Emilie Panek, Katia Matcheva

You are free to share and adapt this material for any purpose, provided you give
appropriate credit, link to the licence and indicate if changes were made.
Full legal code: https://creativecommons.org/licenses/by/4.0/legalcode
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("products")
    ap.add_argument("out")
    ap.add_argument("--maia", default=os.path.expanduser("~/mnt/MAIA/aster"))
    ap.add_argument("--doi", default="10.5281/zenodo.TBD")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    notes = []
    for folder, slug, name in SAMPLE + COMPANIONS:
        build_planet_zip(a.products, a.out, folder, slug, name, notes)
        print(f"  {slug}: {notes[-1][1]} files, {notes[-1][2]/1e6:.1f} MB", flush=True)
    long_spectra_table(a.products, a.out)
    _, nrows = white_fits_table(a.products, a.out)
    diag = os.path.join(a.products, "manuscript_v17", "diagnostics_2026-11-28")
    copy_renamed(os.path.join(diag, "planet_diagnostics.csv"),
                 os.path.join(a.out, "patchwork_planet_diagnostics.csv"))
    copy_renamed(os.path.join(diag, "repeat_joint.csv"),
                 os.path.join(a.out, "patchwork_repeat_visits.csv"))
    copy_renamed(os.path.join(diag, "repeat_pairs.csv"),
                 os.path.join(a.out, "patchwork_repeat_pairs.csv"))
    figures_zip(a.products, a.out)
    provenance_zip(a.products, a.maia, a.out)
    ntr = sum(len(json.load(open(os.path.join(a.products, f, "patchwork_summary.json")))["visits"])
              for f, _, _ in SAMPLE)
    open(os.path.join(a.out, "README.md"), "w").write(
        README.format(ntransits=ntr, nplanets=len(SAMPLE), doi=a.doi, date=DATE))
    open(os.path.join(a.out, "CITATION.cff"), "w").write(CFF.format(doi=a.doi, date=DATE))
    open(os.path.join(a.out, "LICENSE.txt"), "w").write(LICENSE)
    with open(os.path.join(a.out, "checksums.sha256"), "w") as f:
        for fn in sorted(os.listdir(a.out)):
            if fn != "checksums.sha256":
                f.write(f"{sha256(os.path.join(a.out, fn))}  {fn}\n")
    print(f"white-fit rows: {nrows}; transits in sample: {ntr}")
    for fn in sorted(os.listdir(a.out)):
        print(f"{os.path.getsize(os.path.join(a.out, fn))/1e6:9.2f} MB  {fn}")


if __name__ == "__main__":
    main()
