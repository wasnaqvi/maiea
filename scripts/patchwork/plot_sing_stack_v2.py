#!/usr/bin/env python
"""Patchwork survey figure in the style of Sing et al. (2016, Nature 529, 59), Fig. 1.

Every planet's NIRSpec/G395H transmission spectrum as relative altitude in
equilibrium scale heights, z(lambda)/H_eq, one row per planet, ordered and
coloured by T_eq. Data only: no model curves.

    python plot_sing_stack_v2.py ~/Patchwork_v17_products \
        --params planet_params_v17.csv -o ~/Patchwork_v17_products/figures_sing \
        --exclude TOI_270_c

Conventions (unchanged from plot_sing_library.py so the numbers agree):
  * z = R* (sqrt(D) - sqrt(<D>)) / H_eq, <D> the planet's inverse-variance
    mean depth over both detectors (after binning).
  * H_eq = k T_eq / (mu m_u g), mu = 2.3, g = G M_p / R_p^2: a REFERENCE unit
    in which a clear H2/He atmosphere's features span a few H.
  * T_eq = T_eff sqrt(R*/2a) for every planet (A_B = 0, full redistribution).
  * Each detector is binned on its own fixed log-lambda grid (the same edges
    for every planet, so columns line up down the page); a bin is the
    inverse-variance mean of the fitted R~100 channels whose centres fall in
    it, and needs >= 2 channels.
  * --align shifts NRS2 by the NRS1-NRS2 offset measured on the CONTINUUM
    only (the CH4, SO2, CO2 and CO windows drawn on the figure are left
    out). Fitting the whole spectrum instead let the CH4 band raise NRS1's
    level, so the offset absorbed up to ~1 H_eq of the band and pushed the
    NRS1 continuum below the row baseline (LTT 3780 c 1.05 H, K2-18 b
    0.98 H; 2026-11-25), which made real CH4 bands read as scatter.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

R_SUN, R_EARTH, M_EARTH, AU = 6.957e8, 6.371e6, 5.972e24, 1.495978707e11
G, K_B, AMU, MU = 6.674e-11, 1.380649e-23, 1.66053907e-27, 2.3

NRS1_RANGE, NRS2_RANGE = (2.86, 3.72), (3.82, 5.20)
GAP = (3.72, 3.82)
# Band centres / extents drawn as columns (um).
FEATURES = [(r"CH$_4$", 3.17, 3.45), (r"SO$_2$", 3.98, 4.10), (r"CO$_2$", 4.20, 4.42), ("CO", 4.52, 4.82)]
# Publication names where the pipeline slug/archive name differs.
DISPLAY_NAME = {"TOI-836.01": "TOI-836 c"}
DISPLAY_ERR_CLIP = 3.0   # drop a bin whose error > 3x the planet's median (under-filled edge bin)
DISPLAY_ERR_MAX_H = 3.0  # ...or > 3 H_eq outright (it would cross two rows); kept in the table
TEQ_COLORS = ["#1b3a8a", "#3f6fc4", "#7b4fb3", "#b8338c", "#e04848", "#f08a24"]
TEQ_LIM = (270.0, 1050.0)


# ---------------------------------------------------------------- data
def load_params(path):
    out = {}
    for r in csv.DictReader(open(path)):
        rp, mp, rs, teff, a = (float(r[k]) for k in ("rp_rearth", "mp_mearth", "rstar_rsun", "teff_k", "a_au"))
        rs_m, rp_m = rs * R_SUN, rp * R_EARTH
        teq = teff * np.sqrt(rs_m / (2 * a * AU))
        g = G * mp * M_EARTH / rp_m**2
        h = K_B * teq / (MU * AMU * g)
        out[r["pl_name"]] = dict(rp=rp, mp=mp, rs_m=rs_m, teq=teq, g=g, H_km=h / 1e3,
                                 ppm_per_H=2 * rp_m * h / rs_m**2 * 1e6, source=r.get("source", ""))
    return out


def read_spec(f):
    lines = [l for l in open(f) if not l.lstrip('"').startswith("#")]
    rows = list(csv.DictReader(lines))
    return {k: np.array([float(x[k]) for x in rows])
            for k in ("wave_um", "wave_err_um", "depth_ppm", "depth_err_ppm")}


def log_edges(lo, hi, R):
    n = max(1, int(round(np.log(hi / lo) * R)))
    return np.exp(np.linspace(np.log(lo), np.log(hi), n + 1))


def rebin(s, edges):
    w, we, d, de = s["wave_um"], s["wave_err_um"], s["depth_ppm"], s["depth_err_ppm"]
    ok = np.isfinite(w) & np.isfinite(d) & np.isfinite(de) & (de > 0)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ok & (w >= lo) & (w < hi)
        if m.sum() < 2:
            continue
        wt = 1 / de[m] ** 2
        rows.append((np.sum(w[m] * wt) / wt.sum(), (w[m] - we[m]).min(), (w[m] + we[m]).max(),
                     np.sum(d[m] * wt) / wt.sum(), 1 / np.sqrt(wt.sum()), m.sum()))
    a = np.array(rows)
    return dict(wave=a[:, 0], wlo=a[:, 1], whi=a[:, 2], depth=a[:, 3], err=a[:, 4], n=a[:, 5])


def flat_offset_fit(sp):
    d = np.r_[sp["NRS1"]["depth_ppm"], sp["NRS2"]["depth_ppm"]]
    e = np.r_[sp["NRS1"]["depth_err_ppm"], sp["NRS2"]["depth_err_ppm"]]
    is2 = np.r_[np.zeros(sp["NRS1"]["depth_ppm"].size), np.ones(sp["NRS2"]["depth_ppm"].size)]
    ok = np.isfinite(d) & np.isfinite(e) & (e > 0)
    d, e, is2 = d[ok], e[ok], is2[ok]
    wt = 1 / e**2
    chi2_flat = float(np.sum(((d - np.sum(d * wt) / wt.sum()) / e) ** 2))
    A = np.c_[np.ones_like(d), is2] / e[:, None]
    coef, *_ = np.linalg.lstsq(A, d / e, rcond=None)
    chi2_off = float(np.sum((d / e - A @ coef) ** 2))
    cov = np.linalg.inv(A.T @ A)
    # The display alignment uses the continuum only: a feature confined to
    # one detector (CH4 lies wholly on NRS1) would otherwise leak into it.
    w = np.r_[sp["NRS1"]["wave_um"], sp["NRS2"]["wave_um"]][ok]
    cont = np.ones_like(d, bool)
    for _, lo, hi in FEATURES:
        cont &= ~((w >= lo) & (w <= hi))
    Ac = A[cont]
    cc, *_ = np.linalg.lstsq(Ac, (d / e)[cont], rcond=None)
    covc = np.linalg.inv(Ac.T @ Ac)
    return dict(n=int(d.size), chi2_flat=chi2_flat, chi2_off=chi2_off,
                off_ppm=float(-coef[1]), off_err_ppm=float(np.sqrt(cov[1, 1])),
                cont_off_ppm=float(-cc[1]), cont_off_err_ppm=float(np.sqrt(covc[1, 1])))


def load_items(root: Path, params, R, align=False, exclude=()):
    items, skipped = [], []
    for f in sorted(glob.glob(str(root / "*" / "patchwork_summary.json"))):
        slug = Path(f).parent.name
        summ = json.load(open(f))
        name = summ["planet_name"]
        if slug in exclude or name not in params:
            skipped.append((slug, "excluded" if slug in exclude else "no parameters"))
            continue
        p = params[name]
        sp = {det: read_spec(root / slug / "combined" / f"combined_{det.lower()}_transmission_spectrum.csv")
              for det in ("NRS1", "NRS2")}
        stats = flat_offset_fit(sp)
        bins = {}
        for det, rng in (("NRS1", NRS1_RANGE), ("NRS2", NRS2_RANGE)):
            s = dict(sp[det])
            if align and det == "NRS2":
                s["depth_ppm"] = s["depth_ppm"] + stats["cont_off_ppm"]
            bins[det] = rebin(s, log_edges(*rng, R))
        dd = np.r_[bins["NRS1"]["depth"], bins["NRS2"]["depth"]]
        ee = np.r_[bins["NRS1"]["err"], bins["NRS2"]["err"]]
        ref = float(np.sum(dd / ee**2) / np.sum(1 / ee**2))
        h_m = p["H_km"] * 1e3
        for b in bins.values():
            D = np.clip(b["depth"], 1.0, None) * 1e-6
            b["z"] = p["rs_m"] * (np.sqrt(D) - np.sqrt(ref * 1e-6)) / h_m
            b["zerr"] = p["rs_m"] * b["err"] * 1e-6 / (2 * np.sqrt(D)) / h_m
        med = float(np.median(np.r_[bins["NRS1"]["zerr"], bins["NRS2"]["zerr"]]))
        n_hidden = 0
        for b in bins.values():
            b["show"] = (b["zerr"] <= DISPLAY_ERR_CLIP * med) & (b["zerr"] <= DISPLAY_ERR_MAX_H)
            n_hidden += int((~b["show"]).sum())
        items.append(dict(slug=slug, name=name, label=DISPLAY_NAME.get(name, name), p=p, bins=bins,
                          ref_ppm=ref, med_zerr=med, n_hidden=n_hidden, stats=stats,
                          n_visits=len(summ.get("visits", {})), program=summ.get("program", "")))
    items.sort(key=lambda it: it["p"]["teq"])
    return items, skipped


# ---------------------------------------------------------------- figure
def style():
    return {
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "xtick.major.size": 3.5, "xtick.minor.size": 2.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    }


def teq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("teq", TEQ_COLORS)


def row_layout(rows, spacing):
    """Baselines (top row at 0, going down). Constant spacing, widened only
    where the 90th-percentile extents of two neighbouring rows would touch."""
    def ext(it):
        lo, hi = [0.0], [0.0]
        for b in it["bins"].values():
            k = b["show"]
            lo += list(b["z"][k] - b["zerr"][k]); hi += list(b["z"][k] + b["zerr"][k])
        return -np.percentile(lo, 10), np.percentile(hi, 90)
    base, y = [], 0.0
    for i, it in enumerate(rows):
        if i:
            need = ext(rows[i - 1])[0] + ext(it)[1] + 0.6
            y -= max(spacing, need)
        base.append(y)
    return base


def plot(items, out: Path, stem: str, R: float, spacing=5.0, ncols=2, title_note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import MultipleLocator, FixedLocator

    cmap, norm = teq_cmap(), Normalize(*TEQ_LIM)
    per = int(np.ceil(len(items) / ncols))
    cols = [items[i * per:(i + 1) * per] for i in range(ncols)]
    layouts = [row_layout(c, spacing) for c in cols]
    span = max(-min(b) for b in layouts) + spacing        # rows' full height in H
    with plt.rc_context(style()):
        W = 7.1
        H = min(9.3, 0.95 + 0.14 * span)                   # fits a PASP page
        fig = plt.figure(figsize=(W, H))
        top, bot = 1 - 0.62 / H, 0.42 / H
        left, label_w, gapw = 0.075, 0.115, 0.045
        pw = (1 - left - 0.005 - ncols * label_w - (ncols - 1) * gapw) / ncols
        axes = []
        for c in range(ncols):
            x0 = left + c * (pw + label_w + gapw)
            axes.append(fig.add_axes([x0, bot, pw, top - bot]))
        ymax, ymin = 0.95 * spacing, -span + 0.2 * spacing
        for ax, rows, base in zip(axes, cols, layouts):
            # feature columns and detector gap
            for lab, lo, hi in FEATURES:
                ax.axvspan(lo, hi, color="#eceef2", lw=0, zorder=0)
                ax.text(0.5 * (lo + hi), ymax - 0.06 * spacing, lab, ha="center", va="top",
                        fontsize=7.5, color="#3b3f46", zorder=5)
            ax.axvspan(*GAP, facecolor="white", edgecolor="#c4c8cf", hatch="/////", lw=0, zorder=0.5)
            for it, y0 in zip(rows, base):
                col = cmap(norm(it["p"]["teq"]))
                ax.axhline(y0, color="#9aa0a8", lw=0.45, ls=(0, (1.2, 1.8)), zorder=1)
                for det, b in it["bins"].items():
                    k = b["show"]
                    x, z, ze = b["wave"][k], y0 + b["z"][k], b["zerr"][k]
                    xerr = np.vstack([x - b["wlo"][k], b["whi"][k] - x])
                    ax.errorbar(x, z, yerr=ze, xerr=xerr, fmt="none", ecolor="#3d4148",
                                elinewidth=0.5, capsize=0, zorder=2)
                    ax.plot(x, z, "o", ms=3.3, mfc=col, mec="#15171a", mew=0.35, zorder=3)
                # right-hand label, outside the data
                ax.text(1.025, y0 + 0.17 * spacing, it["label"], transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=8.6, color=col, fontweight="bold",
                        clip_on=False)
                sub = f"{it['p']['teq']:.0f} K, {it['p']['rp']:.2f} $R_\\oplus$"
                ax.text(1.025, y0 - 0.17 * spacing, sub, transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=6.6, color="#555b63", clip_on=False)
            ax.set_xlim(2.84, 5.22)
            ax.set_ylim(ymin, ymax)
            ax.xaxis.set_major_locator(FixedLocator([3.0, 3.5, 4.0, 4.5, 5.0]))
            ax.xaxis.set_minor_locator(MultipleLocator(0.1))
            ax.set_yticks([])
            ax.set_xlabel(r"Wavelength ($\mu$m)", fontsize=9)
        # one scale bar (both panels share the y scale) in the shorter column's free space
        short = int(np.argmax([min(b) for b in layouts]))
        ax = axes[short]
        sb_y = layouts[short][-1] - 0.45 * spacing - 2.0
        if sb_y < ymin + 0.1 * spacing:          # no room: put it in the label column instead
            ax, sb_y = axes[0], layouts[0][-1] - 0.45 * spacing - 2.0
        sb_x = 2.97
        ax.plot([sb_x, sb_x], [sb_y, sb_y + 2.0], color="#15171a", lw=1.1, solid_capstyle="butt", zorder=6)
        for yy in (sb_y, sb_y + 2.0):
            ax.plot([sb_x - 0.03, sb_x + 0.03], [yy, yy], color="#15171a", lw=0.9, zorder=6)
        ax.text(sb_x + 0.06, sb_y + 1.45, r"$2\,H_{\rm eq}$ ($\mu=2.3$)", va="center", ha="left",
                fontsize=7.5, zorder=6)
        if title_note:
            ax.text(sb_x + 0.06, sb_y + 0.45, title_note,
                    fontsize=6.8, ha="left", va="center", color="#555b63", zorder=6)
        axes[0].set_ylabel(r"Relative altitude, $z(\lambda)/H_{\rm eq}$ + offset", fontsize=9)
        # T_eq colour bar across the top, with a tick for every planet
        x_end = axes[-1].get_position().x1
        cax = fig.add_axes([left, 1 - 0.36 / H, x_end - left, 0.09 / H])
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.outline.set_linewidth(0.5)
        cax.xaxis.set_ticks_position("top"); cax.xaxis.set_label_position("top")
        cax.tick_params(labelsize=7, length=2.5, width=0.5, direction="out")
        cax.set_xticks([300, 400, 500, 600, 700, 800, 900, 1000])
        for it in items:
            cax.plot([it["p"]["teq"]] * 2, [0, 1], color="#15171a", lw=0.6, transform=cax.get_xaxis_transform())
        fig.text(x_end + 0.012, 1 - 0.315 / H, r"$T_{\rm eq}$ (K)", fontsize=8.5, ha="left", va="center")
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for ext in ("pdf",):   # PDF only unless PNG/SVG are asked for
            pth = out / f"{stem}.{ext}"
            fig.savefig(pth)
            paths.append(str(pth))
        plt.close(fig)
    return paths


def write_table(items, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["planet", "label", "program", "n_visits", "teq_K", "rp_Re", "mp_Me", "H_km_mu2.3",
                    "ppm_per_H", "ref_depth_ppm", "median_bin_err_H", "n_native_channels",
                    "chi2r_flat", "chi2r_flat_plus_offset", "nrs1_minus_nrs2_flat_ppm", "offset_err_ppm",
                    "nrs1_minus_nrs2_continuum_ppm", "continuum_offset_err_ppm",
                    "offset_H", "bins_hidden"])
        for it in items:
            s, p = it["stats"], it["p"]
            w.writerow([it["name"], it["label"], it["program"], it["n_visits"], f"{p['teq']:.0f}",
                        f"{p['rp']:.3f}", f"{p['mp']:.2f}", f"{p['H_km']:.1f}", f"{p['ppm_per_H']:.1f}",
                        f"{it['ref_ppm']:.1f}", f"{it['med_zerr']:.2f}", s["n"],
                        f"{s['chi2_flat'] / (s['n'] - 1):.2f}", f"{s['chi2_off'] / (s['n'] - 2):.2f}",
                        f"{s['off_ppm']:.1f}", f"{s['off_err_ppm']:.1f}",
                        f"{s['cont_off_ppm']:.1f}", f"{s['cont_off_err_ppm']:.1f}",
                        f"{s['off_ppm'] / p['ppm_per_H']:.2f}", it["n_hidden"]])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("--params", required=True, help="planet_params CSV (pl_name, rp_rearth, mp_mearth, rstar_rsun, teff_k, a_au)")
    ap.add_argument("-o", "--out-dir", default="figures_sing")
    ap.add_argument("-R", "--resolution", type=float, default=40.0)
    ap.add_argument("--spacing", type=float, default=6.0, help="row offset in H_eq")
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args(argv)
    root, out = Path(os.path.expanduser(args.root)), Path(os.path.expanduser(args.out_dir))
    params = load_params(args.params)
    for align in (False, True):
        items, skipped = load_items(root, params, args.resolution, align, set(args.exclude))
        stem = f"patchwork_sing_stack_R{args.resolution:g}" + ("_nrs2aligned" if align else "")
        note = (f"$R\\approx{args.resolution:g}$; " + ("NRS2 shifted by the continuum offset" if align
                else "as measured, no detector offset"))
        for pth in plot(items, out, stem, args.resolution, args.spacing, title_note=note):
            print(pth)
    write_table(items, out / "patchwork_sing_stack_table.csv")
    for s, why in skipped:
        print(f"skipped {s}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
