"""Report figures for one Patchwork planet's PLATON retrievals (figures4astro
house style, printed AAS size, PDF only).

    python plot_target_report.py ~/Patchwork_v17_products/platon_survey_2026-11-25/platon \
        TOI_4336_A_b -o <report_dir>/figures

Writes, from <root>/<slug>/{flat,eq,free_9gas}/ (free_9gas falls back to free):
  <slug>_spectrum.pdf        spectrum + equilibrium (1/2 sigma) + free median +
                             flat model, residuals against the equilibrium median
  <slug>_eq_corner.pdf       equilibrium posterior, physical units
  <slug>_free_corner.pdf     free-chemistry posterior: key gases, T, P_cloud, R_p
  <slug>_free_marginals.pdf  every free-run gas, Savage-Dickey ln B (and the
                             nested-sampling ln B from <free>_no<GAS> runs if any)
  <slug>_mu.pdf              mean molecular weight at 1 mbar, eq and free
  <slug>_robustness.pdf      red edge with and without OCS / channels > --cut um
                             (only if the robustness runs exist)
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
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import exoplot as xp  # noqa: E402
from plot_platon_planets import savage_dickey  # noqa: E402

R_EARTH = 6.371e6
EQ_COLOR, FREE_COLOR = "#2c7bb6", "#d7301f"
MODEL_R = 200
FMT = ("pdf",)
BANDS = {"CH4": [(3.17, 3.45)], "SO2": [(3.98, 4.10)], "CO2": [(4.20, 4.42)],
         "CO": [(4.52, 4.82)], "OCS": [(4.82, 4.98)]}
GAS_ORDER = ["CH4", "CO", "H2O", "SO2", "CO2", "OCS", "NH3", "C2H2", "H2S"]


def load_run(d):
    if not (d / "summary.json").exists():
        return None
    out = dict(summary=json.loads((d / "summary.json").read_text()), dir=d)
    out["names"], out["samples"], out["mu"] = [], None, np.array([])
    if (d / "posterior.npz").exists():   # robustness figures need only models
        z = np.load(d / "posterior.npz")
        out["names"], out["samples"], out["mu"] = list(z["names"]), z["samples"], z["mu_1mbar"]
    out["models"] = np.load(d / "models.npz") if (d / "models.npz").exists() else None
    return out


def smooth(mw, y, lo, hi):
    e = xp.constant_r_edges(lo, hi, MODEL_R)
    sel = (mw >= lo) & (mw <= hi)
    idx = np.digitize(mw[sel], e) - 1
    ok = (idx >= 0) & (idx < len(e) - 1)
    cnt = np.bincount(idx[ok], minlength=len(e) - 1)
    val = np.bincount(idx[ok], y[sel][ok], minlength=len(e) - 1)
    good = cnt > 0
    return np.sqrt(e[1:] * e[:-1])[good], val[good] / cnt[good]


def segments(m, key, n1, edges, shift2=0.0):
    if m is None or key not in m.files or not len(m[key]):
        return []
    mw, y = 1e6 * m["wavelength_m"], 1e6 * m[key]
    out = []
    for k, (lo, hi) in enumerate(((edges[:n1, 0].min(), edges[:n1, 1].max()),
                                  (edges[n1:, 0].min(), edges[n1:, 1].max()))):
        x, v = smooth(mw, y, lo, hi)
        out.append((x, v + (shift2 if k else 0.0)))
    return out


def data(eqm):
    n1 = int(eqm["n_nrs1"])
    edges = 1e6 * eqm["bins_m"]
    w, hw = edges.mean(1), 0.5 * (edges[:, 1] - edges[:, 0])
    off = 1e6 * float(eqm["offset_nrs2_median"])
    d = 1e6 * eqm["depth"].copy()
    d[n1:] -= off
    return n1, edges, w, hw, d, 1e6 * eqm["depth_err"], off


def spectrum(eq, free, flat, out, stem):
    m = eq["models"]
    n1, edges, w, hw, d, e, off = data(m)
    W, _ = xp.figsize("aas", "double")
    fig, (a, r) = plt.subplots(2, 1, figsize=(W, W * 0.62), sharex=True,
                               gridspec_kw=dict(height_ratios=(3, 1), hspace=0))
    xp.shade_bands(a, BANDS, alpha=0.12, text=False)
    xp.shade_bands(r, BANDS, alpha=0.12, text=False)
    med = segments(m, "band_p50", n1, edges)
    l1, h1 = segments(m, "band_p16", n1, edges), segments(m, "band_p84", n1, edges)
    l2, h2 = segments(m, "band_p2", n1, edges), segments(m, "band_p97", n1, edges)
    for i, (x, y) in enumerate(med):
        xp.model_band(a, x, y, l1[i][1], h1[i][1], *((l2[i][1], h2[i][1]) if l2 else (None, None)),
                      color=EQ_COLOR, lw=1.1)
    if free and free["models"] is not None:
        sh = 1e6 * float(free["models"]["offset_nrs2_median"]) - off
        for x, y in segments(free["models"], "band_p50", n1, edges, sh):
            a.plot(x, y, color=FREE_COLOR, lw=0.9, zorder=4)
    flat_level = 1e6 * np.median(flat["models"]["best_fit_binned"][:int(flat["models"]["n_nrs1"])])
    a.axhline(flat_level, color=xp.MODEL_GREY, ls="--", lw=0.8, zorder=1)
    xp.data_points(a, w, d, e, xerr=hw, ms=3.4)
    # residuals against the equilibrium median binned onto the channels
    mw, y50 = 1e6 * m["wavelength_m"], 1e6 * m["band_p50"]
    modc = np.array([y50[(mw >= lo) & (mw < hi)].mean() for lo, hi in edges])
    xp.zero_line(r)
    xp.data_points(r, w, d - modc, e, xerr=hw, ms=3.0)
    good = e <= 2 * np.median(e)
    lo, hi = np.percentile((d - e)[good], 3), np.percentile((d + e)[good], 97)
    a.set_ylim(lo - 0.12 * (hi - lo), hi + 0.35 * (hi - lo))
    rr = np.percentile(np.abs((d - modc)[good]) + e[good], 95)
    r.set_ylim(-1.15 * rr, 1.15 * rr)
    a.set_ylabel(xp.label("Transit depth", "ppm"))
    r.set_ylabel(xp.label("O $-$ C", "ppm"))
    r.set_xlabel(xp.label("Wavelength", "μm"))
    r.set_xlim(2.82, 5.22)
    hand = [(Patch(fc=EQ_COLOR, alpha=0.45, lw=0), Line2D([], [], color=EQ_COLOR, lw=1.1)),
            Line2D([], [], color=FREE_COLOR, lw=1.4), Line2D([], [], color=xp.MODEL_GREY, ls="--", lw=0.8),
            Line2D([], [], marker="o", ls="none", mfc="white", mec="k", ms=4)]
    lab = ["equilibrium retrieval", "free retrieval", "flat model", "Patchwork"]
    hand += [Patch(fc=xp.MOLECULE_COLORS[g], alpha=0.3, lw=0) for g in BANDS]
    lab += [xp.mol(g) for g in BANDS]
    a.legend(hand, lab, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, ncol=5,
             loc="upper left", fontsize=9.5, columnspacing=1.0, handlelength=1.5)
    xp.panel_label(a, "a", loc="upper right"); xp.panel_label(r, "b", loc="upper right")
    xp.finalize(fig, str(out / f"{stem}_spectrum"), formats=FMT)


def corner_plot(run, params, out, name, color):
    """figures4astro corner recipe: 1 and 2 sigma filled contours and
    filled-step marginals in the retrieval's colour, no in-figure titles
    (values go in the report's table), physical units on every axis."""
    import corner
    cols, labels, ranges = [], [], []
    priors = run["summary"].get("priors", {})
    for key, lab, conv in params:
        if key not in run["names"]:
            continue
        x = conv(run["samples"][:, run["names"].index(key)])
        cols.append(x)
        labels.append(lab)
        # Gas abundances span their whole prior, so a posterior piled
        # against the prior edge shows as such instead of being cut off.
        if key.startswith("log_") and key != "log_cloudtop_P" and key in priors:
            ranges.append(tuple(priors[key]))
        else:
            lo, hi = np.percentile(x, [0.3, 99.7])
            ranges.append((lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)))
    X = np.array(cols).T
    idx = np.random.default_rng(1).choice(len(X), min(len(X), 40000), replace=False)
    W, _ = xp.figsize("aas", "double")
    side = W if len(labels) > 5 else 0.85 * W
    fig = plt.figure(figsize=(side, side))
    corner.corner(X[idx], labels=labels, fig=fig, color=color, plot_datapoints=False, range=ranges,
                  plot_density=False, fill_contours=True, levels=(0.393, 0.865), smooth=1.2,
                  bins=28, max_n_ticks=3, labelpad=0.12,
                  hist_kwargs=dict(histtype="stepfilled", alpha=0.45, edgecolor=color, lw=1.0),
                  contour_kwargs=dict(linewidths=0.8), label_kwargs=dict(fontsize=10.5))
    n = len(labels)
    axes = np.array(fig.axes).reshape(n, n)
    for ax in fig.axes:
        ax.tick_params(labelsize=9.5, direction="in", top=True, right=True, labelrotation=0)
    # Every marginal names its parameter (the top-left one has no axis label).
    for i in range(n):
        axes[i, i].set_title(labels[i], fontsize=10.5, pad=3)
    fig.subplots_adjust(left=0.12, bottom=0.11, right=0.98, top=0.95, wspace=0.08, hspace=0.12)
    xp.finalize(fig, str(out / name), formats=FMT)


def marginals(free, loo, out, stem):
    s = free["summary"]
    gases = [g for g in GAS_ORDER if g in s["gases"]]
    n_eff = s.get("n_eff_target") or 5000
    W, _ = xp.figsize("aas", "double")
    nc = 3
    nr = int(np.ceil(len(gases) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(W, 1.75 * nr + 0.5), sharex=True)
    for ax, g in zip(axes.flat, gases):
        x = free["samples"][:, free["names"].index("log_" + g)]
        lo, hi = s["priors"]["log_" + g]
        v, lim = savage_dickey(x, lo, hi, n_eff)
        lab = f"ln $B_{{\\rm SD}}$ {'>' if lim else '='} {v:.1f}"
        if g in loo:
            lab += f"\nnested ln $B$ = {loo[g]:.1f}"
        xp.plot_posterior(ax, x, color=xp.MOLECULE_COLORS.get(g, "0.4"), label_=lab, range_=(lo, hi),
                          bins=30)
        ax.set_xlim(lo, hi)
        ax.set_title(xp.mol(g), loc="left", fontsize=10.5, pad=2)
        ax.legend(loc="upper left", fontsize=9, handlelength=0, handletextpad=0, frameon=False)
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.45)
    for ax in axes.flat[len(gases):]:
        ax.set_visible(False)
    for c in range(nc):
        col = [ax for ax in axes[:, c] if ax.get_visible()]
        col[-1].set_xlabel(r"log$_{10}$ volume mixing ratio")
        col[-1].xaxis.set_tick_params(labelbottom=True)
    fig.subplots_adjust(hspace=0.45, wspace=0.08)
    xp.finalize(fig, str(out / f"{stem}_free_marginals"), formats=FMT)


def mu_figure(eq, free, out, stem):
    W, _ = xp.figsize("aas", "single")
    fig, ax = plt.subplots(figsize=(W, W * 0.75))
    bins = np.linspace(np.log10(2.2), np.log10(40), 40)
    for run, col, lab in ((eq, EQ_COLOR, "equilibrium"), (free, FREE_COLOR, "free chemistry")):
        if run is None or not len(run["mu"]):
            continue
        xp.plot_posterior(ax, np.log10(run["mu"]), color=col, label_=lab, range_=(bins[0], bins[-1]),
                          bins=bins)
    ax.axvline(np.log10(2.3), color=xp.MODEL_GREY, ls="--", lw=0.8)
    t = [2.3, 3, 5, 10, 20]
    ax.set_xticks(np.log10(t)); ax.set_xticklabels([f"{v:g}" for v in t])
    ax.minorticks_off()
    ax.set_xlabel(r"$\mu$ at 1 mbar (amu)")
    ax.legend(loc="upper right", fontsize=9.5)
    xp.finalize(fig, str(out / f"{stem}_mu"), formats=FMT)


def robustness(eq, free, d, out, stem, cut):
    """Red edge: data with the free model fitted to all channels, the free
    model without OCS, and the free model fitted with channels > cut removed."""
    noocs = load_run(d / "free_9gas_noOCS")
    blue = load_run(d / "free_9gas_blue48")
    if not (noocs or blue):
        return None
    n1, edges, w, hw, dd, e, off = data(eq["models"])
    W, _ = xp.figsize("aas", "double")
    fig, ax = plt.subplots(figsize=(W, W * 0.42))
    xp.shade_bands(ax, {"CO2": BANDS["CO2"], "CO": BANDS["CO"], "OCS": BANDS["OCS"]}, alpha=0.12,
                   text=False)
    ax.axvspan(cut, 5.25, facecolor="none", edgecolor="0.6", hatch="////", lw=0, zorder=0)
    for run, col, ls, lw, z, lab in ((free, FREE_COLOR, "-", 1.3, 3, "free, all channels"),
                                     (noocs, "#2e7d32", "--", 1.3, 3, "free, no OCS"),
                                     (blue, "#7b1fa2", ":", 2.2, 4, f"free, channels < {cut:g} μm")):
        if run is None or run["models"] is None:
            continue
        sh = 1e6 * float(run["models"]["offset_nrs2_median"]) - off
        mm = run["models"]
        rn1 = int(mm["n_nrs1"])
        redges = 1e6 * mm["bins_m"]
        segs = segments(mm, "band_p50", rn1, redges, sh)
        if segs:
            ax.plot(*segs[-1], color=col, ls=ls, lw=lw, label=lab, zorder=z)
    sel = w > 3.8
    xp.data_points(ax, w[sel], dd[sel], e[sel], xerr=hw[sel], ms=3.4, label="Patchwork")
    ax.set_xlim(3.8, 5.22)
    good = sel & (e <= 2 * np.median(e[sel]))
    lo, hi = np.percentile((dd - e)[good], 3), np.percentile((dd + e)[good], 97)
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.55 * (hi - lo))
    ax.set_xlabel(xp.label("Wavelength", "μm"))
    ax.set_ylabel(xp.label("Transit depth", "ppm"))
    h, l = ax.get_legend_handles_labels()
    for g in ("CO2", "CO", "OCS"):
        h.append(Patch(fc=xp.MOLECULE_COLORS[g], alpha=0.3, lw=0)); l.append(xp.mol(g))
    h.append(Patch(fc="none", ec="0.6", hatch="////", lw=0)); l.append("excluded")
    ax.legend(h, l, loc="upper left", fontsize=9, ncol=3, columnspacing=1.0)
    xp.finalize(fig, str(out / f"{stem}_robustness"), formats=FMT)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("slug")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--cut", type=float, default=4.8)
    args = ap.parse_args()
    d = Path(args.root).expanduser() / args.slug
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    xp.use_style(fontsize=10.5, family="serif")
    eq, flat = load_run(d / "eq"), load_run(d / "flat")
    free = load_run(d / "free_9gas") or load_run(d / "free")
    loo = {}
    for p in d.glob("free_9gas_no*"):
        r = load_run(p)
        g = p.name.split("_no", 1)[1]
        if r and g in (free["summary"]["gases"] or []):
            loo[g] = free["summary"]["ln_evidence"] - r["summary"]["ln_evidence"]
    stem = args.slug
    spectrum(eq, free, flat, out, stem)
    corner_plot(eq, [("Rp", r"$R_{\rm p}$ ($R_\oplus$)", lambda v: v / R_EARTH),
                     ("T", r"$T$ (K)", lambda v: v),
                     ("logZ", r"log $Z/Z_\odot$", lambda v: v),
                     ("CO_ratio", "C/O", lambda v: v),
                     ("log_cloudtop_P", r"log $P_{\rm cloud}$ (bar)", lambda v: v - 5)],
                out, f"{stem}_eq_corner", EQ_COLOR)
    corner_plot(free, [("log_CH4", r"log CH$_4$", lambda v: v),
                       ("log_OCS", r"log OCS", lambda v: v),
                       ("log_CO2", r"log CO$_2$", lambda v: v),
                       ("T", r"$T$ (K)", lambda v: v),
                       ("log_cloudtop_P", r"log $P_{\rm cloud}$ (bar)", lambda v: v - 5),
                       ("Rp", r"$R_{\rm p}$ ($R_\oplus$)", lambda v: v / R_EARTH)],
                out, f"{stem}_free_corner", FREE_COLOR)
    marginals(free, loo, out, stem)
    mu_figure(eq, free, out, stem)
    rb = robustness(eq, free, d, out, stem, args.cut)
    print("figures ->", out, "| robustness", "yes" if rb else "pending", "| nested ln B:", loo)


if __name__ == "__main__":
    main()
