"""Collect the PLATON survey retrievals into a table and survey figures.

    python collect_platon_survey.py ~/scratch/platon -o ~/scratch/platon/survey

Reads <root>/<slug>/{flat,eq,free}/{summary.json,posterior.npz,models.npz}
written by retrieve_patchwork.py. Needs numpy, scipy and matplotlib only,
so it runs on the Mac on copied products as well as on Fir.

Writes:
  platon_survey_table.csv / .md  one row per planet: evidences, Bayes
      factors against the flat null and their Benneke & Seager (2013) sigma,
      logZ, C/O, mu (eq and free), T, cloud top, NRS2 offset, error excess
  platon_spectra_atlas.{pdf,png,svg}   every spectrum with its equilibrium
      retrieval (median, 1 and 2 sigma) and the flat null, coolest first
  platon_posteriors.{pdf,png,svg}  logZ and mu marginals per planet
  platon_mu_teq.{pdf,png,svg}      mu at 1 mbar against T_eq
  platon_abundances.{csv,md}       free-chemistry log VMR of every gas:
      median and 1 sigma when bounded, 95% upper limit, or unconstrained,
      plus ln B and sigma from the leave-one-out runs (free_no<GAS>)
  platon_abundances.{pdf,png,svg}  posteriors of the key molecules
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
import matplotlib.legend_handler  # noqa: E402,F401
import matplotlib.ticker  # noqa: E402,F401
import exoplot as xp  # noqa: E402

MODES = ("flat", "eq", "free")
FORMATS = ("pdf",)  # PDF only, unless PNG/SVG are asked for
DISPLAY_NAME = {"TOI-836.01": "TOI-836 c"}  # publication names
RADIUS_CUT_REARTH = 1.75  # Patchwork I sample definition
DISPLAY_R = 200           # model display resolution in the atlas
EQ_COLOR = "#2c7bb6"
FREE_COLOR = "#d7301f"


def violin(ax, x, s, width, color, alpha=0.6, side=None, edge=None, ls="-", zorder=2):
    """Posterior as a violin at x (full, or one half with side="left"/"right").
    A posterior shows its own limits: compact when bounded, pinned to the
    bottom for an upper limit, prior-wide when unconstrained, so no arrow
    or limit symbol is drawn."""
    v = ax.violinplot(s, positions=[x], widths=width, showextrema=False)
    for b in v["bodies"]:
        if side:
            verts = b.get_paths()[0].vertices
            verts[:, 0] = (np.minimum if side == "left" else np.maximum)(verts[:, 0], x)
        b.set_facecolor(color)
        b.set_edgecolor(edge or color)
        b.set_alpha(alpha)
        b.set_linestyle(ls)
        b.set_linewidth(0.8)
        b.set_zorder(zorder)
    return v


def bayes_sigma(ln_b):
    """Benneke & Seager (2013) / Trotta (2008): B = -1/(e p ln p), p -> sigma."""
    from scipy.optimize import brentq
    from scipy.special import erfcinv
    if ln_b is None or not np.isfinite(ln_b):
        return None
    if ln_b <= 0:
        return 0.0  # no preference; the mapping is only defined for B >= 1
    f = lambda lp: -1.0 - lp - np.log(-lp) - ln_b  # ln of -1/(e p ln p) - ln B
    lp = brentq(f, -745.0, -1.0 - 1e-12)          # ln p in (ln p_min, -1)
    return float(np.sqrt(2) * erfcinv(np.exp(lp)))


def load(root):
    planets = []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir() or d.name in ("logs", "code", "survey"):
            continue
        runs = {}
        for m in list(MODES) + ["free_9gas"] + sorted(p.name for p in d.glob("free_no*")):
            s = d / m / "summary.json"
            if s.exists():
                runs[m] = {"summary": json.loads(s.read_text()), "dir": d / m}
        # The nine-gas free run, where it exists, is THE free run for every
        # product; the earlier seven-gas run stays available as free_7gas.
        if "free_9gas" in runs:
            if "free" in runs:
                runs["free_7gas"] = runs["free"]
            runs["free"] = runs["free_9gas"]
        if runs:
            planets.append({"slug": d.name, "runs": runs})
    return planets


def post(run, name):
    z = np.load(run["dir"] / "posterior.npz")
    names = list(z["names"])
    if name == "mu_1mbar":
        return z["mu_1mbar"]
    return z["samples"][:, names.index(name)] if name in names else None


# Parameters whose posterior should NOT pile against a prior edge. Gas VMRs
# are left out: an upper limit against the lower edge is a normal result.
EDGE_CHECKED = ("logZ", "CO_ratio", "Rp", "T", "offset_nrs2", "error_excess")


def edge_flags(run):
    """Flag checked parameters the prior, not the data, is shaping:
    - "<p> 1σ reaches upper/lower prior edge": the 84th (16th) percentile is
      in the outer 5% of the prior, so the posterior is truncated there
      (logZ at 3 is PLATON's 1000x solar grid limit, not a measurement);
    - "<p> unconstrained": the 68% interval spans >= 55% of the prior range
      (a flat prior gives 68%), so the data barely move it."""
    s = run["summary"]
    pri = s.get("priors")
    if not pri:
        return ["no priors in summary (run write_priors.py)"]
    flags = []
    for name in EDGE_CHECKED:
        if name not in pri or name not in s["params"]:
            continue
        lo, hi = pri[name]
        q = s["params"][name]
        p16 = (q["median"] - q["minus"] - lo) / (hi - lo)
        p84 = (q["median"] + q["plus"] - lo) / (hi - lo)
        if p84 - p16 >= 0.55:
            flags.append(f"{name} unconstrained")
            continue
        if p84 > 0.95:
            flags.append(f"{name} 1σ reaches upper prior edge")
        if p16 < 0.05 and name != "error_excess":
            flags.append(f"{name} 1σ reaches lower prior edge")
    return flags


def describe(planet):
    any_run = next(iter(planet["runs"].values()))["summary"]
    p = any_run["planet_params"]
    return {"planet": DISPLAY_NAME.get(any_run["planet"], any_run["planet"]),
            "slug": planet["slug"],
            "Teq_K": any_run["Teq_K"], "rp_rearth": float(p["rp_rearth"]),
            "mp_mearth": float(p["mp_mearth"]),
            "in_sample": float(p["rp_rearth"]) >= RADIUS_CUT_REARTH}


def fmt(par):
    return (f"{par['median']:.3g} -{par['minus']:.2g} +{par['plus']:.2g}"
            if par else "")


def table(planets, out):
    rows = []
    for pl in planets:
        r = describe(pl)
        runs = pl["runs"]
        lnz = {m: runs[m]["summary"]["ln_evidence"] for m in runs}
        for m in ("eq", "free"):
            if m in lnz and "flat" in lnz:
                lnb = lnz[m] - lnz["flat"]
                r[f"lnB_{m}_vs_flat"] = round(lnb, 2)
                r[f"sigma_{m}"] = round(bayes_sigma(lnb), 2)
            r[f"lnZ_{m}"] = lnz.get(m)
        r["lnZ_flat"] = lnz.get("flat")
        for m in ("eq", "free"):
            if m not in runs:
                continue
            s = runs[m]["summary"]
            P = s["params"]
            if m == "eq":
                r["logZ_eq"] = fmt(P.get("logZ"))
                r["CO_eq"] = fmt(P.get("CO_ratio"))
            mu = s.get("mu_1mbar")
            r[f"mu_{m}"] = (f"{mu['median']:.2f} [{mu['p16']:.2f}, {mu['p84']:.2f}]"
                            if mu else "")
            r[f"T_{m}"] = fmt(P.get("T"))
            r[f"logPcloud_{m}"] = fmt(P.get("log_cloudtop_P"))
            r[f"offset_nrs2_ppm_{m}"] = fmt(P.get("offset_nrs2_ppm"))
            r[f"error_excess_ppm_{m}"] = fmt(P.get("error_excess_ppm"))
            r[f"chi2_{m}"] = round(s["chi2_best"], 1)
            r["n_data"] = s["n_data"]
            r[f"flags_{m}"] = "; ".join(edge_flags(runs[m]))
        rows.append(r)
    rows.sort(key=lambda r: r["Teq_K"])
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "platon_survey_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ["| planet | T_eq | R_p | lnB eq | σ eq | lnB free | σ free | logZ (eq) | C/O (eq) | μ eq | μ free | offset NRS2 (ppm) | err. excess (ppm) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| " + " | ".join(str(x) for x in (
            r["planet"] + ("" if r["in_sample"] else " †"), f"{r['Teq_K']:.0f}",
            f"{r['rp_rearth']:.2f}", r.get("lnB_eq_vs_flat", ""), r.get("sigma_eq", ""),
            r.get("lnB_free_vs_flat", ""), r.get("sigma_free", ""),
            r.get("logZ_eq", ""), r.get("CO_eq", ""), r.get("mu_eq", ""),
            r.get("mu_free", ""), r.get("offset_nrs2_ppm_eq", ""),
            r.get("error_excess_ppm_eq", ""))) + " |")
    md.append("")
    md.append("Checks (prior-shaped parameters; see edge_flags):")
    for r in rows:
        for m in ("eq", "free"):
            if r.get(f"flags_{m}"):
                md.append(f"- {r['planet']} ({m}): {r[f'flags_{m}']}")
    md.append("")
    md.append("† below the 1.75 R_E Patchwork I radius cut. lnB = ln Z(model) − "
              "ln Z(flat); σ from Benneke & Seager (2013). μ at 1 mbar, median "
              "[16th, 84th percentile]. logZ is log10 metallicity relative to solar.")
    (out / "platon_survey_table.md").write_text("\n".join(md) + "\n")
    return rows


KEY_GASES = ("CH4", "CO", "H2O", "SO2", "CO2", "OCS", "NH3", "C2H2", "H2S")
BOUNDED_FLOOR = -10.0  # 2.5th percentile above this: excludes the prior floor (-12)
LIMIT_MARGIN = 1.0     # 97.5th percentile this far below the prior top: upper limit


def classify(x, top):
    """Bounded, upper limit or unconstrained, from the 95% interval."""
    p = np.percentile(x, [2.5, 15.865, 50, 84.135, 97.5])
    if p[0] > BOUNDED_FLOOR:
        return "bounded", p
    if p[4] < top - LIMIT_MARGIN:
        return "upper limit", p
    return "unconstrained", p


def abundances(planets, rows, out):
    """Free-retrieval abundance table, with leave-one-out detection tests."""
    recs = []
    for r in rows:
        runs = next(p for p in planets if p["slug"] == r["slug"])["runs"]
        if "free" not in runs:
            continue
        s = runs["free"]["summary"]
        top = (s.get("log_vmr_prior") or [-12, -0.3])[1]
        z = np.load(runs["free"]["dir"] / "posterior.npz")
        names = list(z["names"])
        rec = {"planet": r["planet"], "slug": r["slug"], "Teq_K": r["Teq_K"],
               "in_sample": r["in_sample"], "gases": s.get("gases"),
               "lnZ_free": s["ln_evidence"]}
        for g in s.get("gases") or []:
            x = z["samples"][:, names.index("log_" + g)]
            kind, p = classify(x, top)
            rec[g] = (f"{p[2]:.2f} -{p[2] - p[1]:.2f} +{p[3] - p[2]:.2f}"
                      if kind == "bounded" else
                      f"< {p[4]:.2f} (95%)" if kind == "upper limit" else "unconstrained")
            rec[g + "_class"] = kind
            loo = runs.get(f"free_no{g}")
            if loo:
                lnb = s["ln_evidence"] - loo["summary"]["ln_evidence"]
                rec[g + "_lnB"] = round(lnb, 2)
                rec[g + "_sigma"] = round(bayes_sigma(lnb), 2)
        recs.append(rec)
    if not recs:
        return None
    gas_cols = [g for g in KEY_GASES if any(g in r for r in recs)]
    gas_cols += sorted({g for r in recs for g in (r["gases"] or [])} - set(gas_cols))
    keys = ["planet", "Teq_K", "in_sample", "lnZ_free"]
    for g in gas_cols:
        keys += [g, g + "_class", g + "_lnB", g + "_sigma"]
    with open(out / "platon_abundances.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    head = [g for g in KEY_GASES if g in gas_cols]
    md = ["| planet | T_eq | " + " | ".join(f"log {g}" for g in head) + " |",
          "|---|---|" + "---|" * len(head)]
    for r in recs:
        cells = []
        for g in head:
            c = r.get(g, "")
            if g + "_lnB" in r:
                c += f" (ln B {r[g + '_lnB']}, {r[g + '_sigma']}σ)"
            cells.append(c)
        md.append(f"| {r['planet']}{'' if r['in_sample'] else ' †'} | "
                  f"{r['Teq_K']:.0f} | " + " | ".join(cells) + " |")
    md += ["", "log10 volume mixing ratio from the free retrieval (prior "
           "[-12, top], constant with altitude). Bounded: median -1σ +1σ, "
           "the 95% interval excludes the prior floor. Upper limit: 97.5th "
           "percentile. ln B = ln Z(free) - ln Z(free without the gas); "
           "σ from Benneke & Seager (2013). † below the 1.75 R_E cut."]
    (out / "platon_abundances.md").write_text("\n".join(md) + "\n")
    return recs, head


def abundance_figure(planets, rows, out, head):
    order = [r for r in rows
             if "free" in next(p for p in planets if p["slug"] == r["slug"])["runs"]]
    w, _ = xp.figsize("aas", "double")
    fig, axes = plt.subplots(len(head), 1, figsize=(w, min(9.4, 0.92 * len(head) + 1.3)),
                             sharex=True)
    for ax, g in zip(np.atleast_1d(axes), head):
        col = xp.MOLECULE_COLORS.get(g, "0.4")
        for i, r in enumerate(order):
            run = next(p for p in planets if p["slug"] == r["slug"])["runs"]["free"]
            x = post(run, "log_" + g)
            if x is None:
                continue
            top = (run["summary"].get("log_vmr_prior") or [-12, -0.3])[1]
            kind, p = classify(x, top)
            # bounded: species colour; 95% upper limit: pale species colour;
            # unconstrained (posterior ~ prior): grey.
            fc, a_, ec = {"bounded": (col, 0.75, col), "upper limit": (col, 0.3, col),
                          "unconstrained": ("0.8", 0.5, "0.6")}[kind]
            violin(ax, i, x, 0.7, fc, alpha=a_, edge=ec)
            if kind == "bounded":
                ax.plot([i, i], [p[1], p[3]], color="k", lw=0.9)
                ax.plot(i, p[2], "o", mfc="white", mec="k", ms=3.2)
        ax.set_ylabel(r"log$_{10}$ " + xp.MOLECULE_TEX.get(g, g))
        ax.set_ylim(-12.5, 0.8)
        ax.set_yticks([-12, -9, -6, -3, 0])
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    last = np.atleast_1d(axes)[-1]
    last.set_xticks(range(len(order)))
    last.set_xticklabels([f"{r['planet']}{'' if r['in_sample'] else ' †'}, "
                          f"{r['Teq_K']:.0f} K" for r in order],
                         rotation=50, ha="right", rotation_mode="anchor", fontsize=9.5)
    last.set_xlim(-1.3, len(order) - 0.4)  # room for the panel tag at left
    fig.subplots_adjust(hspace=0.06)
    for ax, tag in zip(np.atleast_1d(axes), "abcdefghijk"):
        xp.panel_label(ax, tag)
    return xp.finalize(fig, str(out / "platon_abundances"), formats=FORMATS)


def binned_model(wl_um, y, edges):
    idx = np.digitize(wl_um, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    sums = np.bincount(idx[ok], y[ok], minlength=len(edges) - 1)
    cnt = np.bincount(idx[ok], minlength=len(edges) - 1)
    mid = np.sqrt(edges[1:] * edges[:-1])
    good = cnt > 0
    return mid[good], sums[good] / cnt[good]


ATLAS_BANDS = {"CH4": [(3.17, 3.45)], "SO2": [(3.98, 4.10)], "CO2": [(4.20, 4.42)],
               "CO": [(4.52, 4.82)]}


def _model_segments(m, key, n1, bins_um, shift_nrs2=0.0):
    """A models.npz curve (ppm) smoothed to DISPLAY_R per detector, as two
    (x, y) segments so the line breaks across the detector gap."""
    if key not in m.files or not len(m[key]):
        return []
    mwl = 1e6 * m["wavelength_m"]
    y = 1e6 * m[key]
    segs = []
    for k, (lo, hi) in enumerate(((bins_um[:n1, 0].min(), bins_um[:n1, 1].max()),
                                  (bins_um[n1:, 0].min(), bins_um[n1:, 1].max()))):
        edges = xp.constant_r_edges(lo, hi, DISPLAY_R)
        sel = (mwl >= lo) & (mwl <= hi)
        xs, ys = binned_model(mwl[sel], y[sel], edges)
        segs.append((xs, ys + (shift_nrs2 if k == 1 else 0.0)))
    return segs


def atlas(planets, rows, out):
    """Every spectrum with its retrievals (figures4astro transmission-spectrum
    recipe, small multiples at printed size). Depth is shown relative to the
    flat model so every panel shares one y label and short tick labels.
    NRS2 data are shifted by the equilibrium retrieval's median offset; the
    free model's NRS2 half is moved by (its offset - the eq offset) so all
    curves sit in the data's frame."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    order = [next(p for p in planets if p["slug"] == r["slug"]) for r in rows]
    order = [p for p in order if {"eq", "flat"} <= set(p["runs"])]
    n, ncol = len(order), 4
    nrow = int(np.ceil(n / ncol))
    W, _ = xp.figsize("aas", "double")
    fig, axes = plt.subplots(nrow, ncol, figsize=(W, 9.1), sharex=True)
    axes = np.atleast_2d(axes)
    for k, (ax, pl) in enumerate(zip(axes.flat, order)):
        m = np.load(pl["runs"]["eq"]["dir"] / "models.npz")
        f = np.load(pl["runs"]["flat"]["dir"] / "models.npz")
        n1 = int(m["n_nrs1"])
        bins_um = 1e6 * m["bins_m"]
        wl = bins_um.mean(axis=1)
        hw = 0.5 * (bins_um[:, 1] - bins_um[:, 0])
        off_eq = 1e6 * float(m["offset_nrs2_median"])
        level = 1e6 * float(np.median(f["best_fit_binned"][:int(f["n_nrs1"])]))
        depth = 1e6 * m["depth"] - level
        depth[n1:] -= off_eq
        err = 1e6 * m["depth_err"]
        xp.shade_bands(ax, ATLAS_BANDS, alpha=0.12, text=False)
        med = _model_segments(m, "band_p50", n1, bins_um)
        l1, h1 = _model_segments(m, "band_p16", n1, bins_um), _model_segments(m, "band_p84", n1, bins_um)
        l2, h2 = _model_segments(m, "band_p2", n1, bins_um), _model_segments(m, "band_p97", n1, bins_um)
        for i, (xs, ys) in enumerate(med):
            xp.model_band(ax, xs, ys - level, l1[i][1] - level, h1[i][1] - level,
                          *((l2[i][1] - level, h2[i][1] - level) if l2 else (None, None)),
                          color=EQ_COLOR, lw=1.0)
        fr = pl["runs"].get("free_9gas") or pl["runs"].get("free")
        if fr and (fr["dir"] / "models.npz").exists():
            fm = np.load(fr["dir"] / "models.npz")
            shift = 1e6 * float(fm["offset_nrs2_median"]) - off_eq
            for xs, ys in _model_segments(fm, "band_p50", n1, bins_um, shift):
                ax.plot(xs, ys - level, color=FREE_COLOR, lw=0.8, zorder=3)
        xp.zero_line(ax, color=xp.MODEL_GREY, ls="--", lw=0.8)
        xp.data_points(ax, wl, depth, err, xerr=hw, ms=2.4)
        r = next(r for r in rows if r["slug"] == pl["slug"])
        ax.set_title(f"{r['planet']}{'' if r['in_sample'] else '$^\\dagger$'}, "
                     f"{r['Teq_K']:.0f} K", loc="left", fontsize=10.5, pad=3)
        # Limits from the well-measured channels only: a few edge channels
        # with large errors must not squash the panel (they fall off it).
        good = err <= 2.0 * np.median(err)
        lo = np.percentile((depth - err)[good], 4)
        hi = np.percentile((depth + err)[good], 96)
        pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for c in range(ncol):
        col = [ax for ax in axes[:, c] if ax.get_visible()]
        if col:
            col[-1].xaxis.set_tick_params(labelbottom=True)
            col[-1].set_xlabel(xp.label("Wavelength", "μm"))
    axes[0, 0].set_xlim(2.82, 5.22)
    axes[0, 0].xaxis.set_major_locator(matplotlib.ticker.FixedLocator([3, 4, 5]))
    fig.supylabel(r"Transit depth $-$ flat model (ppm)", x=0.005, fontsize=10.5)
    fig.legend(handles=[(Patch(fc=EQ_COLOR, alpha=0.45, lw=0), Line2D([], [], color=EQ_COLOR, lw=1.0)),
                        Line2D([], [], color=FREE_COLOR, lw=1.6),
                        Line2D([], [], color=xp.MODEL_GREY, ls="--", lw=0.8),
                        Line2D([], [], marker="o", ls="none", mfc="white", mec="k", ms=4)]
                       + [Patch(fc=xp.MOLECULE_COLORS[g], alpha=0.25, lw=0) for g in ATLAS_BANDS],
               labels=["equilibrium retrieval", "free retrieval", "flat model", "Patchwork"]
                       + [xp.mol(g) for g in ATLAS_BANDS],
               handler_map={tuple: matplotlib.legend_handler.HandlerTuple(ndivide=None, pad=0)},
               loc="lower center", bbox_to_anchor=(0.5, 0.955), ncol=4, fontsize=10, frameon=False,
               handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.925, bottom=0.05, hspace=0.42, wspace=0.30)
    return xp.finalize(fig, str(out / "platon_spectra_atlas"), formats=FORMATS)


def posteriors(planets, rows, out):
    order = [r for r in rows
             if "eq" in next(p for p in planets if p["slug"] == r["slug"])["runs"]]
    names = [r["planet"] + ("" if r["in_sample"] else " †") for r in order]
    w, _ = xp.figsize("aas", "double")
    # Earlier layout (restored at Wasi's request): in panel b the equilibrium
    # and free violins stand side by side as two full violins, not halves.
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(w * 1.35, 6.2), sharex=True)
    for i, r in enumerate(order):
        runs = next(p for p in planets if p["slug"] == r["slug"])["runs"]
        for ax, key in ((a1, "logZ"), (a2, "mu_1mbar")):
            for m, col, dx in (("eq", EQ_COLOR, -0.18), ("free", FREE_COLOR, 0.18)):
                if m not in runs or (key == "logZ" and m != "eq"):
                    continue
                s = post(runs[m], key)
                if s is None or len(s) < 10:
                    continue
                if key == "mu_1mbar":
                    s = np.log10(s)
                x = i + (0 if key == "logZ" else dx)
                violin(ax, x, s, 0.34 if key != "logZ" else 0.6, col, alpha=0.55)
                q = np.percentile(s, [15.865, 50, 84.135])
                ax.plot([x, x], [q[0], q[2]], color="k", lw=0.9)
                ax.plot(x, q[1], "o", mfc="white", mec="k", ms=3.2)
    a1.set_ylabel(r"log$_{10}$ metallicity (× solar)")
    a2.set_ylabel(r"log$_{10}\,\mu$ at 1 mbar")
    xp.zero_line(a1)
    a2.axhline(np.log10(2.3), color=xp.MODEL_GREY, ls="--", lw=0.8)
    a2.plot([], [], "s", color=EQ_COLOR, alpha=0.55, label="equilibrium")
    a2.plot([], [], "s", color=FREE_COLOR, alpha=0.55, label="free chemistry")
    a2.legend(loc="upper center", ncol=2, fontsize=9.5)
    # Headroom so the panel tags and legend sit above every violin.
    a1.set_ylim(-1.3, 3.6)
    top = max(v for c in a2.collections for p in c.get_paths()
              for v in p.vertices[:, 1]) if a2.collections else 1.8
    a2.set_ylim(0.25, top + 0.35)
    a2.set_xticks(range(len(order)))
    a2.set_xticklabels([f"{n}, {r['Teq_K']:.0f} K" for n, r in zip(names, order)],
                       rotation=50, ha="right", rotation_mode="anchor", fontsize=9.5)
    a2.minorticks_off(); a1.tick_params(axis="x", which="minor", bottom=False, top=False)
    a2.set_xlim(-0.6, len(order) - 0.4)
    fig.subplots_adjust(hspace=0.05)
    xp.panel_label(a1, "a"); xp.panel_label(a2, "b")
    return xp.finalize(fig, str(out / "platon_posteriors"), formats=FORMATS)


def mu_teq(planets, rows, out):
    """mu at 1 mbar against T_eq as posterior intervals: a thick bar for
    the central 68% and a thin line for 95%, equilibrium left and free
    chemistry right of each planet's T_eq. No median marker: most mu
    posteriors pile against the 2.3 floor, and an interval shows that
    without implying a measurement."""
    from matplotlib.lines import Line2D
    w, _ = xp.figsize("aas", "single")
    fig, ax = plt.subplots(figsize=(w, w * 0.95))
    for r in rows:
        runs = next(p for p in planets if p["slug"] == r["slug"])["runs"]
        for m, col, dx in (("eq", EQ_COLOR, -5), ("free", FREE_COLOR, 5)):
            if m not in runs:
                continue
            s = post(runs[m], "mu_1mbar")
            if s is None or len(s) < 10:
                continue
            q = np.percentile(np.log10(s), [2.5, 15.865, 84.135, 97.5])
            a_ = 1.0 if r["in_sample"] else 0.45
            x = r["Teq_K"] + dx
            ax.plot([x, x], [q[0], q[3]], color=col, lw=0.9, alpha=a_,
                    solid_capstyle="butt", zorder=2)
            ax.plot([x, x], [q[1], q[2]], color=col, lw=4.0, alpha=0.75 * a_,
                    solid_capstyle="butt", zorder=3)
    ax.axhline(np.log10(2.3), color=xp.MODEL_GREY, ls="--", lw=0.8, zorder=1)
    from matplotlib.ticker import FixedLocator, FixedFormatter
    ticks = [2.3, 3, 5, 10, 20, 30]
    ax.yaxis.set_major_locator(FixedLocator(np.log10(ticks)))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.yaxis.set_minor_locator(FixedLocator(np.log10([4, 6, 7, 8, 9, 15, 25])))
    ax.set_xlabel(xp.label(r"$T_{\rm eq}$", "K"))
    ax.set_ylabel(r"$\mu$ at 1 mbar (amu)")
    handles = [Line2D([], [], color=EQ_COLOR, lw=4, alpha=0.75, label="equilibrium"),
               Line2D([], [], color=FREE_COLOR, lw=4, alpha=0.75, label="free chemistry")]
    if not all(r["in_sample"] for r in rows):   # pale bars only exist when sub-cut planets are drawn
        handles.append(Line2D([], [], color="0.4", lw=4, alpha=0.35,
                              label=r"$R_{\rm p} < 1.75\,R_\oplus$"))
    ax.legend(handles=handles,
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.5,
              handlelength=1.2, handletextpad=0.4, columnspacing=1.0)
    return xp.finalize(fig, str(out / "platon_mu_teq"), formats=FORMATS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", help="PLATON output root (~/scratch/platon)")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()
    root = Path(args.root).expanduser()
    out = Path(args.out).expanduser() if args.out else root / "survey"
    out.mkdir(parents=True, exist_ok=True)
    xp.use_style(fontsize=10.5, family="serif")
    planets = load(root)
    if not planets:
        sys.exit(f"no retrievals under {root}")
    rows = table(planets, out)
    print(f"{len(rows)} planets -> {out}")
    for r in rows:
        print(f"  {r['planet']:14s} Teq {r['Teq_K']:5.0f}  lnB eq {r.get('lnB_eq_vs_flat', '-'):>6}"
              f" ({r.get('sigma_eq', '-')}σ)  free {r.get('lnB_free_vs_flat', '-'):>6}"
              f"  logZ {r.get('logZ_eq', '')}  mu_eq {r.get('mu_eq', '')}")
    atlas(planets, rows, out)
    posteriors(planets, rows, out)
    mu_teq(planets, rows, out)
    res = abundances(planets, rows, out)
    if res:
        recs, head = res
        abundance_figure(planets, rows, out, head)
        print(f"abundances: {len(recs)} planets, gases {head}")


if __name__ == "__main__":
    main()
