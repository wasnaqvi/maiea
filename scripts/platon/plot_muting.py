"""Figures for the clouds-or-mu question (figures4astro house style, PDF).

    python plot_muting.py <muting dir> [--fingerprints <dir>] [--png-to <dir>]

Reads muting_diagnosis.json (muting_diagnosis.py) and, if given, the
muting_fingerprints.py npz files. Writes into <muting dir>:

  muting_plane.pdf       per planet, the equilibrium posterior in
                         (log10 P_top, log Z) as 68/95% regions, with mu at
                         1 mbar on the right axis; the condensate reach
                         (highest cloud top any condensate reaches, best
                         base and K_zz) for each f_sed floor; the region
                         above the f_sed = 0.1 reach shaded (no condensate
                         cloud sits there); the line mu = 3.8
  muting_population.pdf  (a) the Bayes factor B_mu for mu >= 3.8 from the
                         equilibrium and free retrievals; (b) B_mu of the
                         equilibrium retrieval when the deck may be any
                         grey deck, or only a condensate cloud with
                         f_sed >= 0.1 or >= 1 (muting_diagnosis item 5)
  muting_fingerprints.pdf  (with --fingerprints) the clear reference and
                         every mechanism matched to the same G395H
                         amplitude, 0.6-5.2 um, per planet given
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import exoplot as xp  # noqa: E402

FORMATS = ("pdf",)
EQ_COLOR = "#2c7bb6"
EQ_LIGHT = "#a6cde8"
CLOUD_COLOR = "#8c564b"
FREE_COLOR = "#d7301f"
REACH_COLOR = "0.35"
FSED_REF = 0.1
MECH_STYLE = {  # name: (label, colour, linestyle)
    "mu_dilution": (r"$\mu$ (N$_2$ dilution)", "#1b7837", "-"),
    "metallicity": ("Metallicity", "#5aae61", "--"),
    "grey_deck": ("Grey deck", "#2c3e91", "-"),
    "patchy": ("Patchy deck", "#6a51a3", "--"),
    "haze": (r"Haze ($\lambda^{-4}$)", "#e66101", "-"),
    "mie_KCl": ("KCl cloud (AM01)", "#8c564b", "-."),
    "tholin": ("Tholin haze", "#b35806", ":"),
    "water_ice": ("Water ice", "#4393c3", ":"),
}
def density_levels(x, y, xr, yr, nx=72, ny=48, sx=0.6, sy=0.2):
    """Smoothed 2D histogram on the prior box (reflected at its edges, so
    draws piled against a prior bound are not smeared outside it) and the
    density thresholds enclosing 68% and 95% of the draws."""
    from scipy.ndimage import gaussian_filter
    H, xe, ye = np.histogram2d(x, y, bins=(nx, ny), range=(xr, yr))
    H = gaussian_filter(H, (sx / (xe[1] - xe[0]), sy / (ye[1] - ye[0])), mode="reflect")
    H /= H.sum()
    hs = np.sort(H.ravel())[::-1]
    c = np.cumsum(hs)
    levels = [hs[np.searchsorted(c, q)] for q in (0.95, 0.68)]
    X, Y = np.meshgrid(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]))
    return X, Y, H.T, levels


def mu_axis(ax, d, side_ticks=(2.5, 4, 10)):
    """mu at 1 mbar on the right, through the pooled median mu(log Z)."""
    zc, mu = np.array(d["pooled_logZ"]), np.array(d["pooled_mu_median"])
    mu = np.maximum.accumulate(mu)  # monotone for the inverse
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ticks = [np.interp(m, mu, zc) for m in side_ticks if mu[0] < m < mu[-1]]
    ax2.set_yticks(ticks)
    ax2.set_yticklabels([f"{m:g}" for m in side_ticks if mu[0] < m < mu[-1]])
    ax2.minorticks_off()
    ax2.tick_params(direction="in")
    return ax2


def logz_at_mu(d, mu_target):
    zc, mu = np.array(d["pooled_logZ"]), np.array(d["pooled_mu_median"])
    return float(np.interp(mu_target, np.maximum.accumulate(mu), zc))


def muting_plane(d, out):
    """Equilibrium posterior in (log10 P_top, log Z) per planet, with the
    condensate reach for each f_sed hypothesis."""
    rows = sorted(d["rows"], key=lambda r: r["Teq_K"])
    ncol = 4
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=xp.figsize("aas", "double", 1.12),
                             sharex=True, sharey=True)
    xr, yr = (-6.0, 3.0), (-1.0, 3.0)           # the prior box, log bar and log Z
    z_split = logz_at_mu(d, d["mu_split"])
    f_lo, f_hi = min(d["fsed_hypotheses"]), max(d["fsed_hypotheses"])
    for k, (ax, r) in enumerate(zip(axes.flat, rows)):
        a = d["arrays"][r["slug"]]
        x = np.array(a["eq_logP_all"]) - 5.0
        y = np.array(a["eq_logZ_all"])
        X, Y, H, lev = density_levels(x, y, xr, yr)
        ax.contourf(X, Y, H, levels=[lev[0], lev[1], H.max() * 1.01],
                    colors=[EQ_LIGHT, EQ_COLOR], zorder=1)
        zg = np.array(a["reach_logZ"])
        r_lo = np.array(a[f"reach_logP_fsed{f_lo:g}"]) - 5.0
        r_hi = np.array(a[f"reach_logP_fsed{f_hi:g}"]) - 5.0
        ax.fill_betweenx(zg, xr[0], r_lo, facecolor="none", edgecolor="0.3",
                         hatch="////", lw=0, zorder=2)
        ax.plot(r_lo, zg, color=REACH_COLOR, lw=1.2, zorder=3)
        ax.plot(r_hi, zg, color=REACH_COLOR, lw=1.2, ls="--", zorder=3)
        ax.axhline(z_split, color="k", lw=0.8, ls=":", zorder=3)
        ax.set_xlim(*xr)
        ax.set_ylim(*yr)
        ax.set_title(f"{r['planet']}, {r['Teq_K']:.0f} K", fontsize=10, pad=2.5)
        if k % ncol == ncol - 1:
            mu_axis(ax, d)
    for ax in axes.flat[len(rows):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xticks([-6, -4, -2, 0, 2])
    for ax in axes[:, 0]:
        ax.set_yticks([-1, 0, 1, 2, 3])
    fig.supxlabel(xp.label(r"$\log_{10} P_{\rm top}$", "bar"), y=0.005)
    fig.supylabel(r"$\log_{10}\,(Z/Z_\odot)$", x=0.005)
    fig.text(0.997, 0.55, r"$\mu$ at 1 mbar", rotation=90, ha="right", va="center")
    from matplotlib.patches import Patch
    handles = [Patch(color=EQ_COLOR, label="Posterior, 68%"),
               Patch(color=EQ_LIGHT, label="Posterior, 95%"),
               Patch(facecolor="none", edgecolor="0.3", hatch="////",
                     label=rf"Above any cloud, $f_{{\rm sed}} \geq {f_lo:g}$"),
               plt.Line2D([], [], color=REACH_COLOR, lw=1.2,
                          label=rf"Condensate reach, $f_{{\rm sed}} = {f_lo:g}$"),
               plt.Line2D([], [], color=REACH_COLOR, lw=1.2, ls="--",
                          label=rf"Condensate reach, $f_{{\rm sed}} = {f_hi:g}$"),
               plt.Line2D([], [], color="k", lw=0.8, ls=":", label=r"$\mu = 3.8$")]
    fig.subplots_adjust(left=0.075, right=0.915, bottom=0.06, top=0.977,
                        wspace=0.07, hspace=0.25)
    slot = axes.flat[len(rows)].get_position()
    fig.legend(handles=handles, loc="upper left", borderaxespad=0.0,
               bbox_to_anchor=(slot.x0 + 0.01, slot.y1 + 0.01),
               frameon=False, fontsize=9.5, handlelength=1.8, labelspacing=0.35)
    return xp.finalize(fig, str(out / "muting_plane"), formats=FORMATS, close=False), fig


def population(d, out):
    """(a) B_mu for the equilibrium and free retrievals; (b) B_mu of the
    equilibrium retrieval when the deck may be any grey deck or only a
    condensate cloud with f_sed above each floor. Planets are categories,
    ordered by T_eq."""
    rows = sorted(d["rows"], key=lambda r: r["Teq_K"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=xp.figsize("aas", "double", 0.66),
                                 sharex=True, sharey=True)
    x = np.arange(len(rows))
    feat = np.array([r["lnB_eq_flat"] > 3 for r in rows])
    val = lambda k: np.array([r.get(k) if r.get(k) is not None else np.nan for r in rows],
                             float)
    for ax in (a1, a2):
        ax.axhspan(1 / 3, 3, color="0.9", lw=0, zorder=0)
        ax.axhline(1, color="0.55", lw=0.6, zorder=0)
        ax.set_yscale("log")
        ax.set_ylabel(r"Bayes factor $B_\mu$")
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    dx = 0.2
    b_eq = val("B_mu_eq")
    a1.plot(x - dx / 2, b_eq, "o", ms=6, color=EQ_COLOR, mec="k", mew=0.5, label="Equilibrium")
    a1.plot(x + dx / 2, val("B_mu_free"), "s", ms=5.5, mfc="white", mec=FREE_COLOR,
            mew=1.2, label="Free")
    a1.plot(x[feat] - dx / 2, b_eq[feat], "o", ms=11, mfc="none", mec="k", mew=0.7,
            label=r"Features, ln $B_{\rm eq/flat} > 3$")
    a1.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3, handletextpad=0.3,
              columnspacing=1.2)
    xp.panel_label(a1, "a", style="nature", loc="upper right")

    f_lo, f_hi = min(d["fsed_hypotheses"]), max(d["fsed_hypotheses"])
    a2.plot(x - dx, val("B_mu_any"), "o", ms=5.5, color="0.65", mec="0.3", mew=0.5,
            label="Any grey deck")
    a2.plot(x, val(f"B_mu_cond_fsed{f_lo:g}"), "D", ms=5.5, mfc="white", mec=CLOUD_COLOR,
            mew=1.3, label=rf"Condensate cloud, $f_{{\rm sed}} \geq {f_lo:g}$")
    a2.plot(x + dx, val(f"B_mu_cond_fsed{f_hi:g}"), "D", ms=5.5, color=CLOUD_COLOR, mec="k",
            mew=0.5, label=rf"Condensate cloud, $f_{{\rm sed}} \geq {f_hi:g}$")
    a2.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3, handletextpad=0.3,
              columnspacing=1.2)
    xp.panel_label(a2, "b", style="nature", loc="upper right")
    lo = np.nanmin([np.nanmin(b_eq), np.nanmin(val("B_mu_free")),
                    np.nanmin(val(f"B_mu_cond_fsed{f_hi:g}"))]) / 2.5
    hi = np.nanmax(val(f"B_mu_cond_fsed{f_hi:g}")) * 40
    a1.set_ylim(min(lo, 0.02), max(hi, 100))
    a2.set_xlim(-0.6, len(rows) - 0.4)
    a2.set_xticks(x)
    a2.set_xticklabels([f"{r['planet']} ({r['Teq_K']:.0f} K)" for r in rows],
                       rotation=55, ha="right", rotation_mode="anchor", fontsize=9.5)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.99, bottom=0.25, hspace=0.06)
    return xp.finalize(fig, str(out / "muting_population"), formats=FORMATS, close=False), fig


def fingerprints(fp_dir, slugs, out):
    files = [Path(fp_dir) / f"{s}.npz" for s in slugs] if slugs else \
        sorted(Path(fp_dir).glob("*.npz"))
    files = [f for f in files if f.exists()]
    if not files:
        print(f"no fingerprint files in {fp_dir}")
        return None, None
    fig, axes = plt.subplots(len(files), 1, sharex=True, squeeze=False,
                             figsize=xp.figsize("aas", "double", 0.36 * len(files) + 0.12))
    for ax, f in zip(axes[:, 0], files):
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        wl = 1e6 * z["wavelength_m"]
        band = (wl >= 2.87) & (wl <= 5.18)
        floor = lambda y: y - y[band].min()  # every curve on its G395H floor
        clear = 1e6 * z["clear"]
        ax.plot(wl, floor(clear), color="0.6", lw=0.9, label="Clear, H$_2$-rich")
        for name, (lab, col, ls) in MECH_STYLE.items():
            if name not in z.files:
                continue
            y = 1e6 * z[name]
            ax.plot(wl, floor(y), color=col, ls=ls, lw=1.0, label=lab)
        ax.axvspan(2.87, 5.18, color="0.95", lw=0, zorder=0)
        ax.text(0.01, 0.94, f"{meta['planet']}  {meta['Teq_K']:.0f} K", transform=ax.transAxes,
                va="top", fontsize=9)
        ax.set_ylabel(xp.label(r"$\Delta$ depth", "ppm"))
    xp.log_wavelength_axis(axes[-1, 0], lim=(0.6, 5.2))
    axes[-1, 0].set_xlabel(xp.label("Wavelength", r"$\mu$m"))
    axes[0, 0].legend(ncol=3, frameon=False, fontsize=8.5, loc="upper right")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.99, bottom=0.08, hspace=0.05)
    return xp.finalize(fig, str(out / "muting_fingerprints"), formats=FORMATS, close=False), fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("muting_dir")
    ap.add_argument("--fingerprints", default=None)
    ap.add_argument("--slugs", default="", help="fingerprint planets, comma-separated")
    ap.add_argument("--png-to", default=None, help="also write PNG previews here")
    args = ap.parse_args()
    out = Path(args.muting_dir)
    d = json.loads((out / "muting_diagnosis.json").read_text())
    xp.use_style(fontsize=10.5)
    figs = [muting_plane(d, out), population(d, out)]
    if args.fingerprints:
        figs.append(fingerprints(args.fingerprints,
                                 [s for s in args.slugs.split(",") if s], out))
    for paths, fig in figs:
        if fig is None:
            continue
        print(*paths)
        if args.png_to:
            Path(args.png_to).mkdir(parents=True, exist_ok=True)
            fig.savefig(Path(args.png_to) / (Path(paths[0]).stem + ".png"), dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
