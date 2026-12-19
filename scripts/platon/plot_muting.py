"""Figures for the clouds-or-mu question (figures4astro house style, PDF).

    python plot_muting.py <muting dir> [--fingerprints <dir>] [--png-to <dir>]

Reads muting_diagnosis.json (muting_diagnosis.py) and, if given, the
muting_fingerprints.py npz files. Writes into <muting dir>:

  muting_plane.pdf       per planet, the equilibrium posterior in
                         (cloud-top pressure, mu at 1 mbar), the gas-dwarf
                         line mu = 3.8, and the highest cloud top any
                         condensate (KCl, ZnS, Na2S, water ice) reaches at
                         f_sed = 0.1 with K_zz scanned: draws left of that
                         curve need a haze, f_sed < 0.1, or more mu
  muting_population.pdf  (a) B_mu, the posterior/prior odds of mu >= 3.8,
                         for eq and free against T_eq; (b) the cloud top
                         an H2-rich envelope needs (median to the lenient
                         97.5% limit) with the f_sed = 0.1 condensate reach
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
import cloud_physics as cp  # noqa: E402
import exoplot as xp  # noqa: E402

FORMATS = ("pdf",)
EQ_COLOR = "#2c7bb6"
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
# PLATON eq: median mu at 1 mbar per logZ (pooled survey draws, 2026-11-25)
MU_OF_LOGZ = (np.array([-1.0, 0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]),
              np.array([2.30, 2.32, 2.36, 2.50, 2.64, 2.93, 3.45, 4.41, 6.27, 9.82, 12.38, 14.5]))


def logz_of_mu(mu):
    return np.interp(mu, MU_OF_LOGZ[1], MU_OF_LOGZ[0])


def condensate_reach(row, mus, f_sed=FSED_REF):
    """Highest cloud top (lowest pressure, Pa) over condensates and K_zz at
    each mu (logZ from the PLATON mu-logZ relation)."""
    out = []
    for mu in mus:
        best = np.inf
        for sp in ("KCl", "ZnS", "Na2S", "H2O_s"):
            for kzz in cp.KZZ_SCAN_CGS:
                cl = cp.am01_cloud(sp, row["Teq_K"], row["mp_mearth"], row["rp_rearth"],
                                   mu, float(logz_of_mu(mu)), f_sed, kzz)
                if np.isfinite(cl.P_top):
                    best = min(best, cl.P_top)
        out.append(best)
    return np.array(out)


def kde_levels(x, y, xr, yr, n=80):
    """68 and 95% highest-density contours of a 2D sample (Gaussian KDE)."""
    from scipy.stats import gaussian_kde
    k = gaussian_kde(np.vstack([x, y]))
    X, Y = np.meshgrid(np.linspace(*xr, n), np.linspace(*yr, n))
    Z = k(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    zs = np.sort(Z.ravel())[::-1]
    c = np.cumsum(zs) / zs.sum()
    return X, Y, Z, [zs[np.searchsorted(c, q)] for q in (0.95, 0.68)]


def muting_plane(d, out):
    rows = sorted(d["rows"], key=lambda r: r["Teq_K"])
    ncol = 5
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=xp.figsize("aas", "double", 1.18),
                             sharex=True, sharey=True)
    mus = np.geomspace(2.31, 30, 14)
    xr, yr = (-6.0, 3.0), (np.log10(2.2), np.log10(40))
    for ax, r in zip(axes.flat, rows):
        a = d["arrays"][r["slug"]]
        x = np.array(a["eq_logP"]) - 5.0   # log10 bar
        y = np.log10(np.array(a["eq_mu"]))
        ax.plot(x, 10 ** y, ".", ms=1.6, color=EQ_COLOR, alpha=0.35, rasterized=True)
        try:
            X, Y, Z, lev = kde_levels(np.clip(x, *xr), y, xr, yr)
            ax.contour(X, 10 ** Y, Z, levels=sorted(lev), colors=EQ_COLOR, linewidths=0.8)
        except Exception:
            pass
        reach = condensate_reach(r, mus)
        ok = np.isfinite(reach)
        if ok.any():
            ax.plot(np.log10(reach[ok]) - 5.0, mus[ok], color=REACH_COLOR, lw=1.1)
            ax.fill_betweenx(mus[ok], xr[0], np.log10(reach[ok]) - 5.0,
                             color="0.85", lw=0, zorder=0)
        ax.axhline(cp_mu_split(d), color="k", lw=0.7, ls="--")
        ax.set_yscale("log")
        ax.set_xlim(*xr)
        ax.set_ylim(10 ** yr[0], 10 ** yr[1])
        ax.text(0.04, 0.95, f"{r['planet']}\n{r['Teq_K']:.0f} K", transform=ax.transAxes,
                va="top", ha="left", fontsize=9,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))
    for ax in axes.flat[len(rows):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xticks([-6, -4, -2, 0, 2])
    for ax in axes[:, 0]:
        ax.set_yticks([3, 10, 30])
        ax.set_yticklabels(["3", "10", "30"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.supxlabel(xp.label(r"log$_{10}$ cloud-top pressure", "bar"), y=0.01)
    fig.supylabel(r"$\mu$ at 1 mbar", x=0.01)
    handles = [plt.Line2D([], [], color=EQ_COLOR, marker=".", ls="", ms=5,
                          label="Equilibrium posterior"),
               plt.Line2D([], [], color=REACH_COLOR, lw=1.1,
                          label=rf"Condensate reach, $f_{{\rm sed}}$ = {FSED_REF}"),
               plt.Line2D([], [], color="k", lw=0.7, ls="--", label=r"$\mu$ = 3.8")]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.985, 0.03),
               frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.07, top=0.99, wspace=0.06, hspace=0.06)
    return xp.finalize(fig, str(out / "muting_plane"), formats=FORMATS, close=False), fig


def cp_mu_split(d):
    return d.get("mu_split", 3.8)


def population(d, out):
    rows = sorted(d["rows"], key=lambda r: r["Teq_K"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=xp.figsize("aas", "single", 1.55), sharex=True)
    T = np.array([r["Teq_K"] for r in rows])
    feat = np.array([r["lnB_eq_flat"] > 3 for r in rows])
    b_eq = np.array([r["B_mu_eq"] for r in rows])
    b_fr = np.array([r.get("B_mu_free") or np.nan for r in rows])
    a1.axhspan(1 / 3, 3, color="0.9", lw=0, zorder=0)
    a1.axhline(1, color="0.5", lw=0.6)
    a1.plot(T, b_eq, "o", ms=5, color=EQ_COLOR, label="Equilibrium")
    a1.plot(T, b_fr, "s", ms=4.5, mfc="white", mec=FREE_COLOR, mew=1.0, label="Free")
    a1.plot(T[feat], b_eq[feat], "o", ms=9, mfc="none", mec="k", mew=0.7,
            label=r"Features (ln $B$ > 3)")
    a1.set_yscale("log")
    a1.set_ylim(0.012, 80)
    a1.set_ylabel(r"$B_\mu$, odds of $\mu \geq 3.8$")
    a1.legend(frameon=False, fontsize=9, loc="lower right", ncol=1, handletextpad=0.3)
    xp.panel_label(a1, "a", style="nature")

    lp_t = np.array([r["logP_deck_typ_Pa"] for r in rows]) - 5
    lp_r = np.array([r["logP_deck_req_Pa"] for r in rows]) - 5
    reach = []
    for r in rows:
        mu_arm = 3.0
        reach.append(np.log10(condensate_reach(r, [mu_arm])[0]) - 5)
    reach = np.array(reach)
    for t, lo, hi, f in zip(T, lp_t, lp_r, feat):
        if np.isfinite(lo):
            a2.plot([t, t], [lo, min(hi, 3.0)], color=EQ_COLOR, lw=1.2, alpha=0.7)
    a2.plot(T, lp_t, "o", ms=5, mfc="white", mec="k", mew=0.9, label="H$_2$-rich: deck needed")
    for t, rr in zip(T, reach):
        if np.isfinite(rr):
            a2.plot([t - 12, t + 12], [rr, rr], color=REACH_COLOR, lw=1.6)
    a2.plot([], [], color=REACH_COLOR, lw=1.6, label=rf"Condensate reach, $f_{{\rm sed}}$ = {FSED_REF}")
    a2.set_ylim(3.2, -9.0)
    a2.set_ylabel(xp.label(r"log$_{10}$ cloud top", "bar"))
    a2.set_xlabel(xp.label(r"$T_{\rm eq}$", "K"))
    a2.legend(frameon=False, fontsize=9, loc="upper center", handletextpad=0.4)
    xp.panel_label(a2, "b", style="nature")
    fig.subplots_adjust(left=0.2, right=0.97, top=0.985, bottom=0.09, hspace=0.05)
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
