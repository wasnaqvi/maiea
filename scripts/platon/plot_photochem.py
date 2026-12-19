"""Figures and table for equilibrium vs photochemistry (photochem_spectra.py).

    python plot_photochem.py <photochem root> [-o <out>] [--slugs A,B] [--png-to DIR]

<photochem root> is the copy of ~/scratch/photochem from Fir: per planet
grid.json, fits.json, spectra.npz and the model Z*.npz files. Writes (PDF,
figures4astro house style):

  photochem_planets/<slug>.pdf  one per planet, after Alderson et al. 2026
        (arXiv:2612.27513) Fig. 8: three metallicities (1x, 30x, 300x
        solar), each with the data and the best-fitting equilibrium and
        photochemical spectra (left), and the carbon/nitrogen and the
        sulfur/water volume mixing ratios (right; dotted equilibrium,
        solid photochemistry). NRS2 model segments carry their fitted
        offset; the data are as reduced.
  photochem_planets.pdf          all of them, one page each
  photochem_population.pdf       (a) Delta BIC = BIC(photochemistry) -
        BIC(equilibrium) per planet, best of each family with and without
        a deck; (b) the S/N of the SO2 4.05 um band a clear photochemical
        atmosphere would show on each planet's channels, at 10x, 100x and
        1000x solar (K_zz = 10^9, T_int = 100 K)
  photochem_survey_table.{csv,md}
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import exoplot as xp  # noqa: E402

FORMATS = ("pdf",)
EQ_COLOR = "#2c7bb6"
DISEQ_COLOR = "#c51b7d"
SHOW_LOGZ = (0.0, 1.5, 2.5)
CARBON = ("CH4", "CO", "CO2", "HCN", "C2H2", "NH3")
SULFUR = ("H2O", "H2S", "SO2", "OCS", "CS2", "S2", "SO")
EXTRA_COLORS = {"CS2": "#8c510a", "S2": "#666666", "SO": "#e7298a"}
P_RANGE_BAR = (10.0, 1e-7)
SNR_LOGZ = (1.0, 2.0, 3.0)
SNR_COLORS = ("#fdae6b", "#e6550d", "#7f2704")


def tex(sp):
    return xp.MOLECULE_TEX.get(sp, "".join(f"$_{c}$" if c.isdigit() else c for c in sp))


def color(sp):
    return xp.MOLECULE_COLORS.get(sp, EXTRA_COLORS.get(sp, "0.4"))


def load_planets(root, slugs=None):
    from photochem_spectra import compare  # the current comparison rule, not the stored one
    out = []
    for f in sorted(Path(root).glob("*/fits.json")):
        if slugs and f.parent.name not in slugs:
            continue
        fits = json.loads(f.read_text())
        grid = json.loads((f.parent / "grid.json").read_text())
        fits["Teq"] = grid["Teq"]
        fits["stellar"] = grid.get("stellar")
        fits["dir"] = f.parent
        logZs = sorted({m["params"]["logZ"] for m in fits["models"].values()})
        fits["comparison"] = compare(fits["models"], fits["n_data"], logZs)
        out.append(fits)
    return sorted(out, key=lambda p: p["Teq"])


def bic(chi2, k, n):
    return chi2 + k * np.log(n)


def k_of(fit, base):
    return base + (0 if fit["best_deck"] == "clear" else 1)


def best_at(planet, logZ):
    """Lowest-chi^2 photochemical (UV on, converged) model at this metallicity."""
    cands = [(m, f) for m, f in planet["models"].items()
             if abs(f["params"]["logZ"] - logZ) < 1e-6 and f["params"]["uv"]
             and f["params"].get("converged", True)
             and "diseq" in f and "eq" in f]
    return min(cands, key=lambda mf: mf[1]["diseq"]["chi2"]) if cands else (None, None)


def z_text(logZ):
    z = 10 ** logZ
    return f"{z:.0f}" if z < 20 else f"{float(f'{z:.1g}'):.0f}"


def deck_text(fit):
    return "clear" if fit["best_deck"] == "clear" else rf"deck $10^{{{int(float(fit['best_deck']))}}}$ bar"


def segments(spec):
    return {str(l): tuple(r) for l, r in zip(spec["seg_labels"], spec["seg_ranges"])}


def model_line(spec, key, offset_ppm, wl_fine, segs):
    """Fine model in ppm with the NRS2 offset on the NRS2 range; NaN in the
    detector gap."""
    y = 1e6 * np.asarray(spec[key], float).copy()
    wl, hw = spec["wl_um"], spec["half_width_um"]
    s1, s2 = segs.get("nrs1", (0, 0)), segs.get("nrs2", (0, 0))
    in1 = (wl_fine >= wl[s1[0]] - hw[s1[0]]) & (wl_fine <= wl[s1[1] - 1] + hw[s1[1] - 1]) \
        if s1[1] > s1[0] else np.zeros_like(wl_fine, bool)
    in2 = (wl_fine >= wl[s2[0]] - hw[s2[0]]) & (wl_fine <= wl[s2[1] - 1] + hw[s2[1] - 1]) \
        if s2[1] > s2[0] else np.zeros_like(wl_fine, bool)
    y[in2] += offset_ppm
    y[~(in1 | in2)] = np.nan
    return y


def vmr_panel(ax, model, species, legend):
    P = model["pressure_bar"]
    names = [str(s) for s in model["species"]]
    for sp in species:
        if sp not in names:
            continue
        i = names.index(sp)
        if np.nanmax(model["mix"][i]) < 1e-12 and np.nanmax(model["mix_eq"][i]) < 1e-12:
            continue
        ax.plot(model["mix_eq"][i], P, ls=":", lw=1.2, color=color(sp))
        ax.plot(model["mix"][i], P, ls="-", lw=1.4, color=color(sp), label=tex(sp))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-10, 1.0)
    ax.set_ylim(*P_RANGE_BAR)
    ax.set_xticks([1e-9, 1e-6, 1e-3])
    ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=12, subs="all"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if legend:
        ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  ncol=2, handlelength=1.1, columnspacing=0.8, labelspacing=0.15,
                  borderaxespad=0.2)


def planet_figure(planet):
    spec = dict(np.load(planet["dir"] / "spectra.npz"))
    segs = segments(spec)
    wl_f = spec["wl_fine_um"]
    n = planet["n_data"]
    rows = [z for z in SHOW_LOGZ if best_at(planet, z)[0]]
    height = 2.15 * len(rows) + 1.35
    fig = plt.figure(figsize=(xp.figsize("aas", "double")[0], height))
    gs = fig.add_gridspec(len(rows), 3, width_ratios=(2.3, 1, 1), wspace=0.08, hspace=0.12,
                          left=0.085, right=0.925, top=1 - 0.95 / height, bottom=0.45 / height)
    ax_spec0 = None
    for r, z in enumerate(rows):
        mid, f = best_at(planet, z)
        e, d = f["eq"], f["diseq"]
        ax = fig.add_subplot(gs[r, 0], sharex=ax_spec0)
        ax_spec0 = ax_spec0 or ax
        ax.errorbar(spec["wl_um"], 1e6 * spec["depth"], yerr=1e6 * spec["err"],
                    fmt="o", ms=3.8, mfc="white", mec="k", ecolor="k", elinewidth=0.8, zorder=3)
        ye = model_line(spec, f"{mid}|eq|fine", e["offset_ppm"], wl_f, segs)
        yd = model_line(spec, f"{mid}|diseq|fine", d["offset_ppm"], wl_f, segs)
        nu_e, nu_d = n - k_of(e, 4), n - k_of(d, 5)
        dbic = bic(d["chi2"], k_of(d, 5), n) - bic(e["chi2"], k_of(e, 4), n)
        ax.plot(wl_f, ye, color=EQ_COLOR, lw=1.6, zorder=2,
                label=rf"Equilibrium, {deck_text(e)}: $\chi^2_\nu = {e['chi2'] / nu_e:.2f}$")
        p = f["params"]
        ax.plot(wl_f, yd, color=DISEQ_COLOR, lw=1.3, zorder=2,
                label=(rf"Photochemistry, $K_{{zz}} = 10^{{{p['logKzz']:.0f}}}$, "
                       rf"$T_{{\rm int}} = {p['Tint']:.0f}$ K," "\n"
                       rf"{deck_text(d)}: $\chi^2_\nu = {d['chi2'] / nu_d:.2f}$, "
                       rf"$\Delta$BIC $= {dbic:+.1f}$"))
        ax.legend(frameon=False, fontsize=9, loc="upper left",
                  title=rf"$Z = {z_text(z)}\times$ solar", title_fontsize=9.5,
                  alignment="left", handlelength=1.4, borderaxespad=0.3)
        lo = np.nanmin(1e6 * (spec["depth"] - spec["err"]))
        hi = np.nanmax(1e6 * (spec["depth"] + spec["err"]))
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.95 * (hi - lo))
        ax.set_ylabel("Transit depth (ppm)")
        if r < len(rows) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(xp.label("Wavelength", "μm"))
        model = dict(np.load(planet["dir"] / f"{mid}.npz"))
        a1 = fig.add_subplot(gs[r, 1])
        a2 = fig.add_subplot(gs[r, 2], sharey=a1)
        vmr_panel(a1, model, CARBON, legend=(r == 0))
        vmr_panel(a2, model, SULFUR, legend=(r == 0))
        a1.set_ylabel("Pressure (bar)")
        a1.yaxis.set_label_position("right")
        a1.tick_params(labelleft=False)
        a2.tick_params(labelleft=False, labelright=True)
        a1.set_ylabel("")
        if r == len(rows) // 2:
            a2.set_ylabel("Pressure (bar)")
            a2.yaxis.set_label_position("right")
        for a in (a1, a2):
            if r < len(rows) - 1:
                a.tick_params(labelbottom=False)
        if r == len(rows) - 1:
            x0, x1 = a1.get_position().x0, a2.get_position().x1
            fig.text(0.5 * (x0 + x1), 0.1 / height, "Volume mixing ratio", ha="center",
                     va="bottom", fontsize=10.5)
    ax_spec0.set_xlim(spec["wl_um"].min() - 0.08, spec["wl_um"].max() + 0.08)
    fig.text(0.087, 1 - 0.2 / height, f"{planet['planet']}, $T_{{\\rm eq}}$ = {planet['Teq']:.0f} K",
             ha="left", va="top", fontsize=10.5)
    return fig


def population(planets, out):
    x = np.arange(len(planets))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=xp.figsize("aas", "double", 0.66), sharex=True)
    best = np.array([p["comparison"]["best"]["delta_bic"] or np.nan for p in planets], float)
    clear = np.array([p["comparison"]["clear"]["delta_bic"] or np.nan for p in planets], float)
    a1.axhspan(-6, 6, color="0.9", lw=0, zorder=0)
    a1.axhline(0, color="0.55", lw=0.6, zorder=0)
    a1.plot(x - 0.12, best, "o", ms=6, color=DISEQ_COLOR, mec="k", mew=0.5,
            label="Best of each family (deck allowed)")
    a1.plot(x + 0.12, clear, "s", ms=5.5, mfc="white", mec=DISEQ_COLOR, mew=1.2,
            label="Clear atmospheres only")
    a1.set_yscale("symlog", linthresh=10)
    lim = max(30.0, 1.5 * np.nanmax(np.abs(np.r_[best, clear, 1.0])))
    a1.set_ylim(-lim, 3 * lim)
    a1.set_yticks([t for t in (-1000, -100, -10, 0, 10, 100, 1000) if -lim <= t <= 3 * lim])
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a1.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a1.set_ylabel(r"$\Delta$BIC")
    a1.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    xp.panel_label(a1, "a", style="nature", loc="upper right")
    for z, c, dx in zip(SNR_LOGZ, SNR_COLORS, (-0.2, 0.0, 0.2)):
        snr = []
        for p in planets:
            m = p["models"].get(f"Z{z:+.1f}_K9.0_T100", {})
            f = m.get("diseq", {}) if m.get("params", {}).get("converged", True) else {}
            snr.append(f.get("so2_clear", {}).get("snr_channels", np.nan))
        a2.plot(x + dx, snr, "D", ms=5.5, color=c, mec="k", mew=0.5,
                label=rf"${10 ** z:.0f}\times$ solar")
    a2.axhline(3, color="0.35", lw=0.8, ls="--", zorder=0)
    a2.set_yscale("log")
    lo, hi = a2.get_ylim()
    a2.set_ylim(lo, hi * 8)
    a2.set_ylabel(r"SO$_2$ band S/N, clear")
    a2.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3)
    xp.panel_label(a2, "b", style="nature", loc="upper right")
    a2.set_xlim(-0.6, len(planets) - 0.4)
    a2.set_xticks(x)
    a2.set_xticklabels([f"{p['planet']} ({p['Teq']:.0f} K)" for p in planets], rotation=55,
                       ha="right", rotation_mode="anchor", fontsize=9.5)
    for a in (a1, a2):
        a.tick_params(axis="x", which="minor", bottom=False, top=False)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.99, bottom=0.25, hspace=0.06)
    return xp.finalize(fig, str(out / "photochem_population"), formats=FORMATS, close=False), fig


def fmt_model(m, eq=False):
    """Grid id as text; for equilibrium only logZ and T_int matter (the
    profile does not depend on K_zz or the UV)."""
    if not m:
        return ""
    parts = m["model"].split("_")
    if eq:
        parts = [x for x in parts if not x.startswith("K") and x != "noUV"]
    return " ".join(parts) + ("" if m["deck"] == "clear" else f" deck {m['deck']}")


def table(planets, out):
    rows = []
    for p in planets:
        c = p["comparison"]
        per = c["per_logZ"]
        fav_eq = [k for k, v in per.items() if v["delta_bic"] is not None and v["delta_bic"] > 6]
        fav_d = [k for k, v in per.items() if v["delta_bic"] is not None and v["delta_bic"] < -6]
        so2 = [f["diseq"].get("so2_clear", {}).get("snr_channels", np.nan)
               for f in p["models"].values() if "diseq" in f and f["params"]["uv"]
               and f["params"].get("converged", True) and f["params"]["logZ"] <= 2.0 + 1e-6]
        ph = c.get("photolysis", {})
        rows.append({
            "planet": p["planet"], "Teq_K": f"{p['Teq']:.0f}", "n": p["n_data"],
            "best_eq": fmt_model(c["best"]["eq"], eq=True),
            "chi2_eq": f"{c['best']['eq']['chi2']:.1f}",
            "best_photochem": fmt_model(c["best"]["diseq"]),
            "chi2_photochem": f"{c['best']['diseq']['chi2']:.1f}",
            "dBIC_best": f"{c['best']['delta_bic']:+.1f}",
            "dBIC_clear": f"{c['clear']['delta_bic']:+.1f}",
            "dBIC_UV_on_off": f"{ph['delta_bic']:+.1f}" if ph.get("delta_bic") is not None else "",
            "logZ_equilibrium_favoured": " ".join(fav_eq),
            "logZ_photochem_favoured": " ".join(fav_d),
            "max_SO2_SNR_clear_le100x": f"{np.nanmax(so2):.1f}" if so2 else "",
            "stellar_UV": (p.get("stellar") or {}).get("muscles_star", ""),
        })
    keys = list(rows[0])
    with open(out / "photochem_survey_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    (out / "photochem_survey_table.md").write_text(
        "Equilibrium vs photochemistry (photochem_spectra.py). Delta BIC = BIC(photochem) - "
        "BIC(equilibrium); < -6 favours photochemistry, > 6 equilibrium. logZ columns: "
        "metallicities (log10 x solar) at which one family is favoured by |Delta BIC| > 6.\n\n"
        + "\n".join(md) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--slugs", default=None)
    ap.add_argument("--png-to", default=None, help="also write PNG previews here")
    args = ap.parse_args()
    out = Path(args.out or Path(args.root) / "figures")
    (out / "photochem_planets").mkdir(parents=True, exist_ok=True)
    xp.use_style(fontsize=10.5)
    planets = load_planets(args.root, set(args.slugs.split(",")) if args.slugs else None)
    if not planets:
        sys.exit(f"no fits.json under {args.root}")
    with PdfPages(out / "photochem_planets.pdf") as pdf:
        for p in planets:
            fig = planet_figure(p)
            fig.savefig(out / "photochem_planets" / f"{p['slug']}.pdf")
            pdf.savefig(fig)
            if args.png_to:
                Path(args.png_to).mkdir(parents=True, exist_ok=True)
                fig.savefig(Path(args.png_to) / f"photochem_{p['slug']}.png", dpi=110)
            plt.close(fig)
    paths, fig = population(planets, out)
    if args.png_to:
        fig.savefig(Path(args.png_to) / "photochem_population.png", dpi=110)
    table(planets, out)
    print(out)


if __name__ == "__main__":
    main()
