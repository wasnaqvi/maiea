#!/usr/bin/env python3
"""Fig. 1 -- Patchwork sample in radius vs. equilibrium-temperature space.

Reproduces the style of workspace/patchwork/figures/fig1_radius_vs_teq.pdf
(the "Observed by JWST (60 planets)" version) with the Patchwork v1.7 sample
as the highlighted population:

  * grey dots     : known sub-Neptunes (NASA Exoplanet Archive, 1.75-4 R_E),
                    excluding the Patchwork planets
  * marker colour : stellar T_eff (truncated Blues)
  * marker size   : system K magnitude (diameter linear in K)
  * orange edge   : >= 2 NIRSpec/G395H transit visits

Usage
  python plot_fig1_radius_teq.py \
      --params   scripts/patchwork/planet_params_v17.csv \
      --archive  workspace/mast/subneptunes_jwst.csv \
      --background workspace/patchwork/archive_subneptunes_background.csv \
      --products ~/Patchwork_v17_products \
      -o workspace/patchwork/figures/fig1_radius_vs_teq_patchwork
"""
import argparse
import glob
import math
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

# ---------------------------------------------------------------- style ----
GREY_BG = "#d1d1d1"      # known sub-Neptunes
ORANGE = "#c2681c"       # >= 2 visits ring
EDGE = "#4d4d4d"         # marker edges
LABEL = "#333333"        # planet labels
LEADER = "#737373"       # leader lines / 1.75 R_E line
RSUN_AU = 0.00465047

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 11,
    "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 5, "ytick.major.size": 5,
    "xtick.minor.visible": False, "ytick.minor.visible": False,
    "pdf.fonttype": 42,
})

# truncated Blues, matched to the original colour bar end points
CMAP = LinearSegmentedColormap.from_list(
    "blues_trunc", mpl.colormaps["Blues"](np.linspace(0.227, 0.961, 256)))

# Values not in the archive table, with sources (K = 2MASS Ks).
# T_eq for these three is computed from planet_params_v17 (A = 0, full
# redistribution) and agrees with the discovery papers to < 5 K.
FALLBACK = {
    "GJ 357 b":   {"kmag": 6.475},
    "L 98-59 d":  {"kmag": 7.101},
    "TOI-836 b":  {"kmag": 6.804},
    "TOI-270 b":  {"kmag": 8.251},
    "TOI-270 d":  {"kmag": 8.251},
}
RENAME = {"TOI-836.01": "TOI-836 c"}

# label offsets in points (dx, dy) and horizontal alignment; tuned by eye
LABELS = {
    "K2-18 b":      (-14, 18, "right"),
    "TOI-4336 A b": (-12, -2, "right"),
    "TOI-1231 b":   (-6, 18, "right"),
    "TOI-1468 c":   (-8, -26, "right"),
    "LTT 3780 c":   (-2, 24, "center"),
    "TOI-776 c":    (0, 20, "center"),
    "TOI-270 c":    (12, -20, "left"),
    "TOI-270 d":    (-4, -24, "center"),
    "TOI-776 b":    (-6, -24, "right"),
    "GJ 357 b":     (16, 12, "left"),
    "L 98-59 d":    (-14, 12, "right"),
    "GJ 1214 b":    (-14, 18, "right"),
    "HIP 9618 b":   (-16, 14, "right"),
    "HD 15337 c":   (30, -12, "left"),
    "TOI-836 c":    (30, 16, "left"),
    "GJ 9827 d":    (-2, -34, "right"),
    "GJ 3090 b":    (18, -14, "left"),
    "TOI-451 d":    (16, 8, "left"),
    "TOI-451 c":    (16, 10, "left"),
    "HD 15337 b":   (8, 22, "left"),
    "TOI-125 b":    (16, 10, "left"),
    "TOI-836 b":    (16, -16, "left"),
}


def k_to_size(k):
    """Marker area (pt^2); diameter is linear in K (12 pt at K=5, 4.6 pt at K=11)."""
    d = np.clip(12.0 - 1.24 * (np.asarray(k, float) - 5.0), 3.5, 14.0)
    return d ** 2


def slug(name):
    return name.replace(" ", "_").replace("-", "_").replace(".", "_")


def load_sample(params, archive, products):
    pp = pd.read_csv(params)
    ar = pd.read_csv(archive).drop_duplicates("pl_name").set_index("pl_name")
    rows = []
    for _, r in pp.iterrows():
        name = r.pl_name
        teq_calc = r.teff_k * math.sqrt(r.rstar_rsun * RSUN_AU / (2.0 * r.a_au))
        if name in ar.index and np.isfinite(ar.loc[name, "pl_eqt"]):
            teq, kmag = ar.loc[name, "pl_eqt"], ar.loc[name, "sy_kmag"]
        else:
            teq, kmag = teq_calc, FALLBACK[name]["kmag"]
        nvis = len(glob.glob(os.path.join(products, slug(name), "fits", "o*")))
        rows.append(dict(pl_name=RENAME.get(name, name), raw_name=name,
                         rade=r.rp_rearth, teq=teq, teff=r.teff_k,
                         kmag=kmag, nvis=nvis))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--background", required=True)
    ap.add_argument("--products", required=True)
    ap.add_argument("-o", "--out", default="fig1_radius_vs_teq_patchwork")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--no-labels", action="store_true")
    a = ap.parse_args()

    s = load_sample(a.params, a.archive, os.path.expanduser(a.products))
    s = s[~s.pl_name.isin(a.exclude)]
    s.to_csv(a.out + "_table.csv", index=False)

    bg = pd.read_csv(a.background)
    bg = bg[bg.pl_rade.between(1.75, 4.0) & bg.pl_eqt.notna()
            & ~bg.pl_name.isin(s.raw_name)]

    fig = plt.figure(figsize=(8.19, 5.60))
    ax = fig.add_axes([38.9 / 589.68, 1 - 368.9 / 403.2,
                       (521.8 - 38.9) / 589.68, (368.9 - 2.9) / 403.2])
    cax = fig.add_axes([527.5 / 589.68, 1 - 368.9 / 403.2,
                        11.5 / 589.68, (368.9 - 2.9) / 403.2])
    ax.set_xscale("log")
    ax.set_xlim(140, 2600)
    ax.set_ylim(1.0, 4.535)
    ax.set_xticks([200, 300, 500, 1000, 2000])
    ax.set_xticklabels(["200", "300", "500", "1000", "2000"])
    ax.set_yticks(np.arange(1.0, 4.51, 0.5))
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())

    ax.scatter(bg.pl_eqt, bg.pl_rade, s=8, c=GREY_BG, lw=0, zorder=1,
               rasterized=True)
    ax.axhline(1.75, color=LEADER, ls="--", lw=1.0, zorder=1.5)
    ax.text(150, 1.705, r"1.75 $R_\oplus$", color="#595959", fontsize=8.5,
            va="top", ha="left")

    norm = Normalize(2880, 6380)          # same scale as the original Fig. 1
    multi = s.nvis >= 2
    order = np.argsort(-k_to_size(s.kmag))          # big markers underneath
    s = s.iloc[order]
    multi = multi.iloc[order]
    ax.scatter(s.teq, s.rade, s=k_to_size(s.kmag), c=s.teff, cmap=CMAP,
               norm=norm, marker="o",
               edgecolors=np.where(multi, ORANGE, EDGE),
               linewidths=np.where(multi, 1.8, 0.8), zorder=3)

    if not a.no_labels:
        for _, r in s.iterrows():
            dx, dy, ha = LABELS.get(r.pl_name, (12, 10, "left"))
            ax.annotate(r.pl_name, (r.teq, r.rade), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va="center",
                        fontsize=8.5, style="italic", color=LABEL, zorder=4,
                        arrowprops=dict(arrowstyle="-", color=LEADER, lw=0.7,
                                        shrinkA=1.5, shrinkB=4))

    ax.set_xlabel(r"Planet equilibrium temperature $T_{\rm eq}$ (K)")
    ax.set_ylabel(r"Planet radius ($R_\oplus$)")

    # --- legend 1: sample ---------------------------------------------------
    mid = CMAP(0.52)
    n1, n2 = int((~multi).sum()), int(multi.sum())
    h = [Line2D([], [], ls="", marker="o", ms=6.7, mfc=mid, mec=EDGE, mew=0.8),
         Line2D([], [], ls="", marker="o", ms=7.0, mfc=mid, mec=ORANGE, mew=1.8),
         Line2D([], [], ls="", marker="o", ms=3.4, mfc=GREY_BG, mec="none")]
    lab = [f"Single transit visit ({n1})",
           rf"$\geq 2$ transit visits ({n2})",
           f"Known sub-Neptunes ({len(bg)})"]
    leg1 = ax.legend(h, lab, loc="upper left", frameon=False, fontsize=8.5,
                     title=f"Patchwork NIRSpec/G395H sample ({len(s)} planets)",
                     title_fontsize=9, borderaxespad=0.6, handletextpad=1.2)
    leg1._legend_box.align = "left"
    ax.add_artist(leg1)

    # --- legend 2: brightness ----------------------------------------------
    hk = [Line2D([], [], ls="", marker="o", ms=math.sqrt(k_to_size(k)),
                 mfc="none", mec=EDGE, mew=0.8) for k in (5, 8, 11)]
    leg2 = ax.legend(hk, [rf"$K = {k}$ mag" for k in (5, 8, 11)],
                     loc="upper right", frameon=False, fontsize=8.5,
                     title="System brightness", title_fontsize=9,
                     borderaxespad=0.6, handletextpad=1.2, labelspacing=0.9)

    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cb.set_label(r"Stellar effective temperature $T_{\rm eff}$ (K)")
    cb.outline.set_linewidth(1.0)

    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=300 if ext == "png" else None)
    print("wrote", a.out + ".pdf/.png;", len(s), "planets,", len(bg), "background")


if __name__ == "__main__":
    main()
