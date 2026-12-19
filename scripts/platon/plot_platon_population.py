"""Survey-level science from the Patchwork PLATON retrievals.

    python plot_platon_population.py ~/Patchwork_v17_products/platon_survey_2026-11-25/platon \
        -o ~/Patchwork_v17_products/platon_survey_2026-11-25/platon/population

Reads <root>/<slug>/{flat,eq,free}/{summary.json,posterior.npz} (written by
retrieve_patchwork.py; ln_like_max backfilled by write_priors.py). numpy,
scipy and matplotlib only.

Figures (PDF + PNG + SVG, figures4astro house style via exoplot.py):
  platon_detection_teq   ln B (eq, free vs flat) and Delta BIC against T_eq:
                         where in the population an atmosphere is detected.
  platon_trend_grid      Dang et al. (2025, AJ) style grid: each retrieved
                         quantity against each system parameter, Pearson r
                         from posterior resampling printed per panel,
                         background shaded by |r|, grey linear fit. Panels
                         with no trend are shown the same way.
Tables (CSV + Markdown + LaTeX):
  platon_trend_table     Pearson r (median and 16-84% over posterior draws),
                         Spearman rho and p (medians over the same draws)
  platon_setup_table     retrieval parameters and priors per model
  platon_evidence_table  ln Z, ln B, sigma, Delta BIC, chi2 per planet
  platon_abundance_table log VMR of the key molecules and mu per planet

Sample: correlations use the Patchwork I sample (R_p >= 1.75 R_E); planets
below the cut are drawn as open squares and left out of the statistics.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from scipy import stats  # noqa: E402

import exoplot as xp  # noqa: E402
from collect_platon_survey import (FORMATS, KEY_GASES, RADIUS_CUT_REARTH,  # noqa: E402
                                   bayes_sigma, classify, load, violin)  # noqa: F401

R_SUN, R_EARTH, M_EARTH, AU = 6.957e8, 6.371e6, 5.972e24, 1.495978707e11
G_SI = 6.674e-11
DISPLAY_NAME = {"TOI-836.01": "TOI-836 c"}  # publication names
EQ_COLOR, FREE_COLOR = "#2c7bb6", "#d7301f"
N_MC = 2000
RNG = np.random.default_rng(20261125)
# Benneke & Seager (2013) Bayes-factor scale and Kass & Raftery (1995) BIC scale.
LNB_LINES = (2.5, 5.0)
CENSORED_ROWS = ("logCH4",)
CH4_FLOOR = -6.5   # log CH4 axis floor in the trend grid
DBIC_LINES = (6.0, 10.0)


def name(n):
    return DISPLAY_NAME.get(n, n)


def bic(summary, n):
    return summary["n_params"] * np.log(n) - 2.0 * summary["ln_like_max"]


def planets_table(root):
    """One record per planet with system parameters and retrieval outputs."""
    out = []
    for pl in load(root):
        runs = pl["runs"]
        if not {"flat", "eq"} <= set(runs):
            continue
        s0 = runs["eq"]["summary"]
        p = s0["planet_params"]
        rp, mp = float(p["rp_rearth"]), float(p["mp_mearth"])
        g = G_SI * mp * M_EARTH / (rp * R_EARTH) ** 2
        n = s0["n_data"]
        rec = dict(slug=pl["slug"], planet=name(s0["planet"]), Teq=s0["Teq_K"], Rp=rp, Mp=mp,
                   g=g, Tstar=float(p["teff_k"]), in_sample=rp >= RADIUS_CUT_REARTH,
                   n=n, runs=runs)
        lnz_flat = runs["flat"]["summary"]["ln_evidence"]
        bic_flat = bic(runs["flat"]["summary"], n)
        for m in ("eq", "free"):
            if m not in runs:
                continue
            s = runs[m]["summary"]
            rec[f"lnB_{m}"] = s["ln_evidence"] - lnz_flat
            rec[f"sigma_{m}"] = bayes_sigma(rec[f"lnB_{m}"])
            rec[f"dBIC_{m}"] = bic_flat - bic(s, n)       # > 0: model preferred
        out.append(rec)
    out.sort(key=lambda r: r["Teq"])
    return out


def samples(rec, quantity):
    """Posterior draws (or a fixed value) for one planet's quantity."""
    runs = rec["runs"]
    if quantity in ("lnB_eq", "lnB_free", "dBIC_eq", "dBIC_free"):
        return None if quantity not in rec else np.full(N_MC, rec[quantity])
    mode, par = {"logCH4": ("free", "log_CH4"), "logCO2": ("free", "log_CO2"),
                 "mu": ("eq", "mu_1mbar"), "logP": ("eq", "log_cloudtop_P"),
                 "logZ": ("eq", "logZ")}[quantity]
    if mode not in runs:
        return None
    z = np.load(runs[mode]["dir"] / "posterior.npz")
    if par == "mu_1mbar":
        x = np.log10(z["mu_1mbar"])
    else:
        names = list(z["names"])
        x = z["samples"][:, names.index(par)]
        if par == "log_cloudtop_P":
            x = x - 5.0   # Pa -> bar
    return RNG.choice(x, N_MC)


ROWS = [("lnB_eq", r"ln $B$ (eq vs flat)"),
        ("dBIC_eq", r"$\Delta$BIC (flat $-$ eq)"),
        ("logCH4", r"log CH$_4$ (free)"),
        ("mu", r"log $\mu$ (1 mbar)"),
        ("logP", r"log $P_{\rm cloud}$ (bar)")]
COLS = [("Teq", r"$T_{\rm eq}$ (K)", False),
        ("Rp", r"$R_{\rm p}$ ($R_\oplus$)", False),
        ("Mp", r"$M_{\rm p}$ ($M_\oplus$)", True),
        ("g", r"$g$ (m s$^{-2}$)", True),
        ("Tstar", r"$T_\star$ (K)", False)]


def trend_stats(recs, row, col, logx):
    """Pearson r over Monte Carlo draws of the posteriors (Dang+2025), plus
    Spearman rho and its p on the medians. Sample planets only."""
    use = [r for r in recs if r["in_sample"]]
    draws = [samples(r, row) for r in use]
    keep = [i for i, d in enumerate(draws) if d is not None]
    if len(keep) < 5:
        return None
    x = np.array([use[i][col] for i in keep], float)
    if logx:
        x = np.log10(x)
    Y = np.array([draws[i] for i in keep])          # (planets, N_MC)
    ks = range(0, N_MC, 4)
    rs = np.array([stats.pearsonr(x, Y[:, k])[0] for k in ks])
    # Spearman per draw too: an unconstrained posterior's median is only the
    # prior's, so a rank test on medians would invent order among limits.
    sp = np.array([stats.spearmanr(x, Y[:, k]) for k in ks])
    med = np.median(Y, axis=1)
    slope, icpt = np.polyfit(x, med, 1)
    return dict(n=len(keep), r=float(np.median(rs)), r16=float(np.percentile(rs, 16)),
                r84=float(np.percentile(rs, 84)), rho=float(np.median(sp[:, 0])),
                p=float(np.median(sp[:, 1])), slope=float(slope), icpt=float(icpt))


def detection_figure(recs, out):
    """(a) ln B of eq and free against flat; (b) Delta BIC of eq against flat.
    BIC charges the free model for its seven extra gases, so its Delta BIC
    is strongly negative for every planet and says nothing planet-specific;
    it stays in the evidence table, not in the figure."""
    w, _ = xp.figsize("aas", "single")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(w, w * 1.45), sharex=True)
    for m, col, dx, lab in (("eq", EQ_COLOR, -6, "equilibrium"),
                            ("free", FREE_COLOR, 6, "free chemistry")):
        for r in recs:
            if f"lnB_{m}" not in r:
                continue
            kw = dict(color=col, ms=6, mec=col, mfc=col if r["in_sample"] else "white",
                      marker="o" if r["in_sample"] else "s", ls="none", zorder=3)
            a1.plot(r["Teq"] + dx, r[f"lnB_{m}"], **kw)
            if m == "eq":
                a2.plot(r["Teq"], r["dBIC_eq"], **kw)
        a1.plot([], [], "o", color=col, ms=6, label=lab)
    if not all(r["in_sample"] for r in recs):
        a1.plot([], [], "s", mfc="white", mec="0.3", ms=6, label=r"$R_{\rm p} < 1.75\,R_\oplus$")
    for ax, lines in ((a1, LNB_LINES), (a2, DBIC_LINES)):
        xp.zero_line(ax)
        for y in lines:
            ax.axhline(y, color="0.55", ls=":", lw=0.9, zorder=1)
    a1.set_ylim(-2.0, 10.5)
    top = max([r["dBIC_eq"] for r in recs if "dBIC_eq" in r] + [11.5])
    a2.set_ylim(None, max(13.5, top + 2.0))   # never clip the strongest planet
    # Planets with ln B >= 2.5 in either model, named in a column at right
    # of the cluster with leader lines, sorted by height so none cross.
    det = sorted([r for r in recs if max(r.get("lnB_eq", -9), r.get("lnB_free", -9)) >= LNB_LINES[0]],
                 key=lambda r: -max(r.get("lnB_eq", -9), r.get("lnB_free", -9)))
    for k, r in enumerate(det):
        best = max(r.get("lnB_eq", -9), r.get("lnB_free", -9))
        ylab = 9.6 - 1.25 * k
        a1.annotate(r["planet"], (r["Teq"] + 8, best), xytext=(470, ylab), textcoords="data",
                    va="center", ha="left", fontsize=9.5,
                    arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6, shrinkA=1, shrinkB=4))
    a1.set_ylabel(r"ln $B$ (model vs flat)")
    a2.set_ylabel(r"$\Delta$BIC (flat $-$ eq)")
    a2.set_xlabel(xp.label(r"$T_{\rm eq}$", "K"))
    sec = a1.twinx()                                  # Benneke & Seager (2013)
    sec.set_ylim(a1.get_ylim())
    ticks = [1.0, 2.5, 5.0, 8.0]
    sec.set_yticks(ticks)
    sec.set_yticklabels([f"{bayes_sigma(t):.1f}$\\sigma$" for t in ticks])
    sec.tick_params(axis="y", which="minor", right=False)
    a1.tick_params(axis="y", which="both", right=False)
    a1.legend(loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=9.5, handletextpad=0.3)
    fig.subplots_adjust(hspace=0.06)
    xp.panel_label(a1, "a"); xp.panel_label(a2, "b")
    return xp.finalize(fig, str(out / "platon_detection_teq"), formats=FORMATS)


def trend_grid(recs, out):
    rows_out = []
    cmap = matplotlib.colormaps[xp.CMAPS["teq_stack"]]
    norm = Normalize(min(r["Teq"] for r in recs), max(r["Teq"] for r in recs))
    w, _ = xp.figsize("aas", "double")
    fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(w, 1.5 * len(ROWS) + 0.8),
                             sharex="col", sharey="row")
    for i, (row, ylab) in enumerate(ROWS):
        for j, (col, xlab, logx) in enumerate(COLS):
            ax = axes[i, j]
            st = trend_stats(recs, row, col, logx)
            xvals = [np.log10(r[col]) if logx else r[col] for r in recs]
            for r in recs:
                d = samples(r, row)
                if d is None:
                    continue
                x = np.log10(r[col]) if logx else r[col]
                q = np.percentile(d, [15.865, 50, 84.135])
                c = cmap(norm(r["Teq"]))
                if row in CENSORED_ROWS:
                    kind, p = classify(d, -0.3)
                    if kind == "unconstrained":
                        continue    # posterior ~ prior: nothing to plot (still in r)
                    if kind == "upper limit":
                        # 95% upper limit: a translucent bar from the axis
                        # floor to the limit, capped there; no arrowhead.
                        cc = c if r["in_sample"] else "0.55"
                        ax.plot([x, x], [CH4_FLOOR, p[4]], color=cc, lw=3.5, alpha=0.35,
                                solid_capstyle="butt", zorder=2)
                        ax.plot([x - 0.012 * (max(xvals) - min(xvals)),
                                 x + 0.012 * (max(xvals) - min(xvals))], [p[4], p[4]],
                                color=cc, lw=1.3, zorder=3)
                        continue
                kw = dict(fmt="o" if r["in_sample"] else "s", ms=4.2, color=c,
                          mfc=c if r["in_sample"] else "white", mec=c if r["in_sample"] else "0.5",
                          ecolor=c if r["in_sample"] else "0.6", elinewidth=0.8, capsize=0, zorder=3)
                if q[2] - q[0] > 1e-9:
                    ax.errorbar(x, q[1], yerr=[[q[1] - q[0]], [q[2] - q[1]]], **kw)
                else:
                    ax.errorbar(x, q[1], **kw)
            if st:
                # No fit line where most planets are limits: a line through
                # medians of unconstrained posteriors would only trace the prior.
                if row not in CENSORED_ROWS:
                    xs = np.array(ax.dataLim.intervalx)
                    ax.plot(xs, st["slope"] * xs + st["icpt"], color="0.6", lw=1.2, zorder=2)
                ax.set_facecolor(matplotlib.colors.to_rgba("#e0745a", 0.55 * abs(st["r"])))
                ax.text(0.04, 0.95, f"$r$ = {st['r']:+.2f}", transform=ax.transAxes,
                        ha="left", va="top", fontsize=9.5, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
                rows_out.append(dict(quantity=row, against=col, log_x=logx, n=st["n"],
                                     pearson_r=round(st["r"], 3), r16=round(st["r16"], 3),
                                     r84=round(st["r84"], 3), spearman_rho=round(st["rho"], 3),
                                     spearman_p=float(f"{st['p']:.3g}"),
                                     slope=float(f"{st['slope']:.4g}")))
            if j == 0:
                ax.set_ylabel(ylab)
            if i == len(ROWS) - 1:
                ax.set_xlabel(("log " if logx else "") + xlab)
    # Headroom so the r label clears the data (rows share y).
    for i, (row, _) in enumerate(ROWS):
        lo, hi = axes[i, 0].get_ylim()
        if row in CENSORED_ROWS:
            lo, hi = CH4_FLOOR, 0.0
        axes[i, 0].set_ylim(lo, hi + 0.28 * (hi - lo))
    for j, (col, _, logx) in enumerate(COLS):
        axes[-1, j].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune="both"))
    fig.subplots_adjust(hspace=0.06, wspace=0.2, right=0.88)
    cax = fig.add_axes([0.9, 0.12, 0.015, 0.76])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label(r"$T_{\rm eq}$ (K)")
    cb.outline.set_linewidth(0.5)
    xp.finalize(fig, str(out / "platon_trend_grid"), formats=FORMATS)
    write_table(out / "platon_trend_table", rows_out,
                ["quantity", "against", "log_x", "n", "pearson_r", "r16", "r84",
                 "spearman_rho", "spearman_p", "slope"])
    return rows_out


def write_table(stem, rows, keys, latex_rows=None, caption=""):
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows]
    Path(f"{stem}.md").write_text("\n".join(md) + ("\n\n" + caption if caption else "") + "\n")
    if latex_rows is not None:
        Path(f"{stem}.tex").write_text(latex_rows)


def fmt_par(q, nd=2):
    return f"${q['median']:.{nd}f}^{{+{q['plus']:.{nd}f}}}_{{-{q['minus']:.{nd}f}}}$"


def setup_table(recs, out):
    s_eq = recs[0]["runs"]["eq"]["summary"]
    s_free = recs[0]["runs"]["free"]["summary"]
    gases = s_free.get("gases") or []
    top = (s_free.get("log_vmr_prior") or [-12, -0.3])[1]
    rows = [("$R_{\\rm p}$ (1 bar)", "$\\mathcal{U}(0.4, 1.3)\\,R_{\\rm p,cat}$",
             "$\\mathcal{U}(0.7, 1.3)\\,R_{\\rm p,cat}$", "$\\mathcal{U}(0.7, 1.3)\\,R_{\\rm p,cat}$"),
            ("$T$ (K), isothermal", "--", "$\\mathcal{U}(100, 1.5\\,T_{\\rm eq})$",
             "$\\mathcal{U}(100, 1.5\\,T_{\\rm eq})$"),
            ("$\\log P_{\\rm cloud}$ (Pa)", "$-3.9$ (fixed)", "$\\mathcal{U}(-1, 8)$", "$\\mathcal{U}(-1, 8)$"),
            ("$\\log Z/Z_\\odot$", "0 (fixed)", "$\\mathcal{U}(-1, 3)$", "--"),
            ("C/O", "0.53 (fixed)", "$\\mathcal{U}(0.05, 2)$", "--")]
    rows += [(f"$\\log X_{{\\rm {g}}}$".replace("{\\rm H2O}", "{\\rm H_2O}").replace("{\\rm CH4}", "{\\rm CH_4}")
              .replace("{\\rm CO2}", "{\\rm CO_2}").replace("{\\rm NH3}", "{\\rm NH_3}")
              .replace("{\\rm SO2}", "{\\rm SO_2}").replace("{\\rm H2S}", "{\\rm H_2S}"),
              "--", "--", f"$\\mathcal{{U}}(-12, {top:g})$") for g in gases]
    rows += [("NRS2 offset (ppm)", "$\\mathcal{U}(-300, 300)$", "$\\mathcal{U}(-300, 300)$",
              "$\\mathcal{U}(-300, 300)$"),
             ("Error excess (ppm)", "$\\mathcal{U}(0, 300)$", "$\\mathcal{U}(0, 300)$",
              "$\\mathcal{U}(0, 300)$")]
    tex = ["\\begin{table}", "\\centering",
           "\\caption{Retrieval parameters and priors. $R_{\\rm p,cat}$ and $T_{\\rm eq}$ "
           "are each planet's catalogue radius and equilibrium temperature; $M_{\\rm p}$ is fixed.}",
           "\\label{tab:platon_setup}", "\\begin{tabular}{llll}", "\\hline\\hline",
           "Parameter & Flat & Equilibrium & Free \\\\", "\\hline"]
    tex += [" & ".join(r) + " \\\\" for r in rows]
    tex += ["\\hline", "\\end{tabular}", "\\end{table}"]
    md_rows = [dict(parameter=r[0], flat=r[1], equilibrium=r[2], free=r[3]) for r in rows]
    write_table(out / "platon_setup_table", md_rows, ["parameter", "flat", "equilibrium", "free"],
                "\n".join(tex) + "\n",
                f"PLATON {s_eq['platon_version']}, nautilus, {s_eq['n_live']} live points; "
                f"mu at 1 mbar from {s_eq['mu_1mbar']['n_draws']} posterior draws.")


def evidence_table(recs, out):
    rows, tex = [], ["\\begin{table*}", "\\centering",
                     "\\caption{Bayesian evidence of each retrieval. $\\ln B$ is relative to the "
                     "flat (featureless) model, with the Benneke \\& Seager (2013) significance; "
                     "$\\Delta$BIC $=$ BIC$_{\\rm flat}-$BIC$_{\\rm model}$.}",
                     "\\label{tab:platon_evidence}",
                     "\\begin{tabular}{lrrrrrrrrr}", "\\hline\\hline",
                     "Planet & $T_{\\rm eq}$ & $\\ln Z_{\\rm flat}$ & $\\ln Z_{\\rm eq}$ & $\\ln B_{\\rm eq}$ "
                     "& $\\sigma_{\\rm eq}$ & $\\ln Z_{\\rm free}$ & $\\ln B_{\\rm free}$ & "
                     "$\\sigma_{\\rm free}$ & $\\Delta$BIC$_{\\rm eq}$ \\\\", "\\hline"]
    for r in recs:
        runs = r["runs"]
        lz = {m: runs[m]["summary"]["ln_evidence"] for m in ("flat", "eq", "free") if m in runs}
        row = dict(planet=r["planet"] + ("" if r["in_sample"] else " †"), Teq=f"{r['Teq']:.0f}",
                   lnZ_flat=f"{lz['flat']:.2f}", lnZ_eq=f"{lz['eq']:.2f}",
                   lnB_eq=f"{r['lnB_eq']:.2f}", sigma_eq=f"{r['sigma_eq']:.1f}",
                   lnZ_free=f"{lz.get('free', float('nan')):.2f}",
                   lnB_free=f"{r.get('lnB_free', float('nan')):.2f}",
                   sigma_free=f"{r.get('sigma_free', float('nan')):.1f}",
                   dBIC_eq=f"{r['dBIC_eq']:.1f}",
                   chi2_eq=f"{runs['eq']['summary']['chi2_best']:.1f}/{r['n']}")
        rows.append(row)
        tex.append(" & ".join([row["planet"].replace(" †", "$^\\dagger$")] +
                              [row[k] for k in ("Teq", "lnZ_flat", "lnZ_eq", "lnB_eq", "sigma_eq",
                                                "lnZ_free", "lnB_free", "sigma_free", "dBIC_eq")])
                   + " \\\\")
    tex += ["\\hline", "\\end{tabular}",
            "\\tablecomments{$^\\dagger$ below the $1.75\\,R_\\oplus$ sample cut.}" if False else "",
            "\\end{table*}"]
    write_table(out / "platon_evidence_table", rows,
                ["planet", "Teq", "lnZ_flat", "lnZ_eq", "lnB_eq", "sigma_eq", "lnZ_free",
                 "lnB_free", "sigma_free", "dBIC_eq", "chi2_eq"],
                "\n".join(t for t in tex if t) + "\n",
                "† below the 1.75 R_E sample cut. ln B relative to the flat model; sigma from "
                "Benneke & Seager (2013); Delta BIC = BIC_flat - BIC_model (> 10 very strong).")


def abundance_table(recs, out):
    gases = [g for g in KEY_GASES]
    tex = ["\\begin{table*}", "\\centering",
           "\\caption{Free-chemistry abundances ($\\log_{10}$ volume mixing ratio, constant with "
           "altitude) and the equilibrium-retrieval mean molecular weight at 1\\,mbar. Bounded "
           "values are medians with 68\\% intervals; limits are 95\\%; -- is unconstrained.}",
           "\\label{tab:platon_abundances}",
           "\\begin{tabular}{lr" + "c" * (len(gases) + 1) + "}", "\\hline\\hline",
           "Planet & $T_{\\rm eq}$ & " + " & ".join(
               xp.MOLECULE_TEX.get(g, g) for g in gases) + " & $\\mu_{\\rm eq}$ \\\\", "\\hline"]
    rows = []
    for r in recs:
        runs = r["runs"]
        if "free" not in runs:
            continue
        z = np.load(runs["free"]["dir"] / "posterior.npz")
        names = list(z["names"])
        top = (runs["free"]["summary"].get("log_vmr_prior") or [-12, -0.3])[1]
        row = dict(planet=r["planet"] + ("" if r["in_sample"] else " †"), Teq=f"{r['Teq']:.0f}")
        cells = []
        for g in gases:
            if "log_" + g not in names:
                row[g] = cells.append("") or ""
                continue
            kind, p = classify(z["samples"][:, names.index("log_" + g)], top)
            if kind == "bounded":
                row[g] = f"{p[2]:.1f} -{p[2] - p[1]:.1f} +{p[3] - p[2]:.1f}"
                cells.append(f"${p[2]:.1f}^{{+{p[3] - p[2]:.1f}}}_{{-{p[2] - p[1]:.1f}}}$")
            elif kind == "upper limit":
                row[g] = f"< {p[4]:.1f}"
                cells.append(f"$<{p[4]:.1f}$")
            else:
                row[g] = "--"
                cells.append("--")
        mu = runs["eq"]["summary"]["mu_1mbar"]
        row["mu_eq"] = f"{mu['median']:.1f} [{mu['p16']:.1f}, {mu['p84']:.1f}]"
        cells.append(f"${mu['median']:.1f}^{{+{mu['p84'] - mu['median']:.1f}}}"
                     f"_{{-{mu['median'] - mu['p16']:.1f}}}$")
        rows.append(row)
        tex.append(" & ".join([row["planet"].replace(" †", "$^\\dagger$"), row["Teq"]] + cells)
                   + " \\\\")
    tex += ["\\hline", "\\end{tabular}", "\\end{table*}"]
    write_table(out / "platon_abundance_table", rows, ["planet", "Teq"] + gases + ["mu_eq"],
                "\n".join(tex) + "\n",
                "log10 VMR from the free retrieval: bounded = median -1σ +1σ; < = 95% upper "
                "limit; -- = unconstrained. mu_eq: median [16th, 84th] at 1 mbar. † below the "
                "1.75 R_E cut.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--sample-only", action="store_true",
                    help="drop planets below the 1.75 R_E cut from figures and tables "
                         "(the Patchwork paper figures show the sample only)")
    args = ap.parse_args()
    root, out = Path(args.root).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    xp.use_style(fontsize=10.5, family="serif")
    recs = planets_table(root)
    missing = [r["slug"] for r in recs for m in ("flat", "eq")
               if "ln_like_max" not in r["runs"][m]["summary"]]
    if missing:
        sys.exit(f"no ln_like_max for {sorted(set(missing))}: run write_priors.py on Fir")
    if args.sample_only:
        recs = [r for r in recs if r["in_sample"]]
    detection_figure(recs, out)
    rows = trend_grid(recs, out)
    setup_table(recs, out)
    evidence_table(recs, out)
    abundance_table(recs, out)
    print(f"{len(recs)} planets -> {out}")
    for r in rows:
        if r["spearman_p"] < 0.05:
            print(f"  p<0.05: {r['quantity']} vs {r['against']}: r={r['pearson_r']} "
                  f"rho={r['spearman_rho']} p={r['spearman_p']}")


if __name__ == "__main__":
    main()
