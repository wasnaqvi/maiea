"""One figure per Patchwork planet: spectrum + retrievals, and the posterior
of its most significant molecule.

    python plot_platon_planets.py ~/Patchwork_v17_products/platon_survey_2026-11-25/platon \
        --literature ~/Patchwork_v17_products/literature_spectra

Panel a: the Patchwork spectrum (R ~ 100, NRS2 shifted by the equilibrium
retrieval's median offset), the equilibrium retrieval (median and 1 sigma
of the posterior draws, smoothed to R ~ 200), the flat model, and, where
the authors deposited one, the published G395H spectrum of the same
planet binned onto our channels and aligned to ours per detector (a shape
comparison: the published absolute level and detector offset are not ours).

Panel b: the free-retrieval posterior of the molecule with the largest
Savage-Dickey Bayes factor among the free-run gases. Each gas's absence is
the nested model log X = -12 (the prior floor), so
    ln B = ln[ prior density at the floor / posterior density at the floor ],
with the posterior density measured in the lowest 1 dex and counted in
effective samples (nautilus n_eff). Fewer than 3 effective samples there
give a lower limit. Also written: platon_molecule_significance.{csv,md}.

Free run: <slug>/free_9gas if present, else <slug>/free. PDF only: one per
planet in planet_figures/, plus all of them in platon_planets.pdf (by T_eq).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "patchwork"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import exoplot as xp  # noqa: E402

DISPLAY_NAME = {"TOI-836.01": "TOI-836 c"}
EQ_COLOR, PUB_COLOR = "#2c7bb6", "#d7301f"
MODEL_R = 200
FLOOR_DEX = 1.0          # posterior density at the floor: mass in [floor, floor + 1 dex]
MIN_EFF_AT_FLOOR = 3.0   # fewer effective samples there -> ln B is a lower limit
BANDS = {"CH4": (3.20, 3.45), "CO2": (4.20, 4.42), "CO": (4.52, 4.82), "SO2": (3.98, 4.10),
         "H2O": (2.87, 3.10), "OCS": (4.80, 4.95), "NH3": (2.90, 3.05), "H2S": (3.6, 3.75),
         "C2H2": (3.0, 3.1)}


def savage_dickey(x, lo, hi, n_eff):
    """ln B for the gas being present, and whether it is a lower limit."""
    frac = np.mean(x < lo + FLOOR_DEX)
    eff = frac * n_eff
    prior = FLOOR_DEX / (hi - lo)
    if eff < MIN_EFF_AT_FLOOR:
        return float(np.log(prior * n_eff / MIN_EFF_AT_FLOOR)), True
    return float(np.log(prior / frac)), False


def published(slug, lit):
    """The first deposited reduction for this planet, all its visits pooled
    by inverse variance on a common grid; None if there is none."""
    if lit is None:
        return None
    import compare_published_spectra as cps
    cat = {k: v for k, v in cps.catalogue(lit).items() if k[0] == slug}
    if not cat:
        return None
    label = next(iter(next(iter(cat.values()))))
    specs = []
    for entry in cat.values():
        if label in entry:
            try:
                specs.append(entry[label][1]())
            except Exception as exc:  # a missing deposit must not stop the page
                print(f"  {slug}: {label} unreadable ({exc!r})")
    if not specs:
        return None
    author, year = label.split("+")[0], label.split("+")[1][:4]
    return dict(label=f"{author} et al. ({year})", specs=specs)


def bin_published(pub, wave, half, n1, ours):
    import compare_published_spectra as cps
    ds, es = [], []
    for s in pub["specs"]:
        d, e = cps.rebin(s, wave, half)
        ds.append(d); es.append(e)
    D, E = np.array(ds), np.array(es)
    with np.errstate(invalid="ignore", divide="ignore"):
        wt = np.where(np.isfinite(D), 1 / E ** 2, 0.0)
        d = np.nansum(np.nan_to_num(D) * wt, 0) / wt.sum(0)
        e = 1 / np.sqrt(wt.sum(0))
    d[wt.sum(0) == 0] = np.nan
    # align per detector to ours (inverse-variance mean difference)
    for sl in (slice(0, n1), slice(n1, None)):
        ok = np.isfinite(d[sl])
        if ok.any():
            w = 1 / e[sl][ok] ** 2
            d[sl] += np.sum((ours[sl][ok] - d[sl][ok]) * w) / w.sum()
    return d, e


def smooth(mw, y, lo, hi):
    e = xp.constant_r_edges(lo, hi, MODEL_R)
    sel = (mw >= lo) & (mw <= hi)
    idx = np.digitize(mw[sel], e) - 1
    ok = (idx >= 0) & (idx < len(e) - 1)
    cnt = np.bincount(idx[ok], minlength=len(e) - 1)
    val = np.bincount(idx[ok], y[sel][ok], minlength=len(e) - 1)
    good = cnt > 0
    return np.sqrt(e[1:] * e[:-1])[good], val[good] / cnt[good]


def planet_page(d, lit):
    eqm = np.load(d / "eq/models.npz")
    flat = np.load(d / "flat/models.npz")
    fdir = d / "free_9gas" if (d / "free_9gas/summary.json").exists() else d / "free"
    fs = json.loads((fdir / "summary.json").read_text())
    post = np.load(fdir / "posterior.npz")
    names = list(post["names"])
    n_eff = fs.get("n_eff_target") or 5000
    sig = {}
    for g in fs["gases"]:
        lo, hi = fs["priors"]["log_" + g]
        sig[g] = savage_dickey(post["samples"][:, names.index("log_" + g)], lo, hi, n_eff)
    best = max(sig, key=lambda g: (sig[g][0], np.percentile(
        post["samples"][:, names.index("log_" + g)], 2.5)))

    n1 = int(eqm["n_nrs1"])
    edges = 1e6 * eqm["bins_m"]
    w = edges.mean(1)
    hw = 0.5 * (edges[:, 1] - edges[:, 0])
    ours = 1e6 * eqm["depth"].copy()
    ours[n1:] -= 1e6 * float(eqm["offset_nrs2_median"])
    oerr = 1e6 * eqm["depth_err"]

    w0, _ = xp.figsize("aas", "double")
    fig = plt.figure(figsize=(w0, w0 * 0.5))
    gs = fig.add_gridspec(1, 2, width_ratios=(3, 1), wspace=0.08)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    mw = 1e6 * eqm["wavelength_m"]
    handles, labels = [], []
    for k, (lo, hi) in enumerate(((edges[:n1, 0].min(), edges[:n1, 1].max()),
                                  (edges[n1:, 0].min(), edges[n1:, 1].max()))):
        xs, med = smooth(mw, 1e6 * eqm["band_p50"], lo, hi)
        _, l16 = smooth(mw, 1e6 * eqm["band_p16"], lo, hi)
        _, h84 = smooth(mw, 1e6 * eqm["band_p84"], lo, hi)
        two = ((smooth(mw, 1e6 * eqm["band_p2"], lo, hi)[1], smooth(mw, 1e6 * eqm["band_p97"], lo, hi)[1])
               if "band_p2" in eqm.files and len(eqm["band_p2"]) else (None, None))
        line = xp.model_band(a, xs, med, l16, h84, *two, color=EQ_COLOR)
    handles.append((Patch(fc=EQ_COLOR, alpha=0.45, lw=0), line)); labels.append("equilibrium retrieval")
    fl = a.axhline(1e6 * np.median(flat["best_fit_binned"][:n1]), color=xp.MODEL_GREY, ls="--", lw=0.9)
    handles.append(fl); labels.append("flat model")
    pub = published(d.name, lit)
    if pub:
        pb, pbe = bin_published(pub, w, hw, n1, ours)
        ok = np.isfinite(pb)
        h = xp.data_points(a, w[ok] + 0.006, pb[ok], pbe[ok], color=PUB_COLOR, ms=3.2)
        handles.append(h); labels.append(pub["label"])
    h = xp.data_points(a, w, ours, oerr, xerr=hw, ms=3.6)
    handles.append(h); labels.append("Patchwork")
    if best in BANDS:
        a.axvspan(*BANDS[best], color=xp.MOLECULE_COLORS.get(best, "0.5"), alpha=0.10, lw=0)
    a.set_xlabel(xp.label("Wavelength", "μm"))
    a.set_ylabel(xp.label("Transit depth", "ppm"))
    lo_, hi_ = np.percentile(ours, [2, 98])
    pad = 0.35 * (hi_ - lo_) + 2 * np.median(oerr)
    a.set_ylim(lo_ - pad, hi_ + 1.5 * pad)
    a.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
             loc="upper right", fontsize=9.5, ncol=2)
    x = post["samples"][:, names.index("log_" + best)]
    v, lim = sig[best]
    xp.plot_posterior(b, x, color=xp.MOLECULE_COLORS.get(best, "0.4"),
                      label_=f"ln $B$ {'>' if lim else '='} {v:.1f}")
    b.legend(loc="upper left", fontsize=9.5, handlelength=0, handletextpad=0,
             borderaxespad=0.3, bbox_to_anchor=(0.08, 1.0))
    b.set_xlabel(r"log$_{10}$ " + xp.MOLECULE_TEX.get(best, best) + " (free)")
    lo, hi = fs["priors"]["log_" + best]
    b.set_xlim(lo, hi)
    xp.panel_label(a, "a"); xp.panel_label(b, "b")
    name = DISPLAY_NAME.get(fs["planet"], fs["planet"])
    fig.suptitle(f"{name}, {fs['Teq_K']:.0f} K", x=0.07, y=0.995, ha="left", fontsize=11)
    return fig, dict(planet=name, slug=d.name, Teq=fs["Teq_K"], free_run=fdir.name,
                     n_eff=n_eff, best=best, sig=sig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("--literature", default=None)
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()
    root = Path(args.root).expanduser()
    out = Path(args.out).expanduser() if args.out else root
    lit = Path(args.literature).expanduser() if args.literature else None
    (out / "planet_figures").mkdir(parents=True, exist_ok=True)
    xp.use_style(fontsize=10.5, family="serif")
    dirs = [d for d in root.iterdir() if (d / "eq/models.npz").exists()
            and ((d / "free_9gas/summary.json").exists() or (d / "free/summary.json").exists())]
    dirs.sort(key=lambda d: json.loads((d / "eq/summary.json").read_text())["Teq_K"])
    recs = []
    with PdfPages(out / "platon_planets.pdf") as pdf:
        for d in dirs:
            fig, rec = planet_page(d, lit)
            fig.savefig(out / "planet_figures" / f"{d.name}.pdf")
            pdf.savefig(fig)
            plt.close(fig)
            recs.append(rec)
            s = rec["sig"][rec["best"]]
            print(f"{rec['planet']:14s} {rec['free_run']:9s} best {rec['best']:5s} "
                  f"ln B {'>' if s[1] else ''}{s[0]:.1f}")
    gases = sorted({g for r in recs for g in r["sig"]},
                   key=lambda g: ["CH4", "CO", "H2O", "SO2", "CO2", "OCS", "NH3", "C2H2", "H2S"].index(g)
                   if g in ["CH4", "CO", "H2O", "SO2", "CO2", "OCS", "NH3", "C2H2", "H2S"] else 99)
    rows = []
    for r in recs:
        row = dict(planet=r["planet"], Teq=f"{r['Teq']:.0f}", free_run=r["free_run"],
                   n_eff=r["n_eff"], most_significant=r["best"])
        for g in gases:
            if g in r["sig"]:
                v, lim = r["sig"][g]
                row[g] = (">" if lim else "") + f"{v:.1f}"
        rows.append(row)
    keys = ["planet", "Teq", "most_significant"] + gases + ["free_run", "n_eff"]
    with open(out / "platon_molecule_significance.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader(); wr.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows]
    md += ["", "Savage-Dickey ln B for each gas being present (absence = log X at the "
           "-12 prior floor), from the free retrieval; '>' marks a lower limit set by the "
           "effective sample size. ln B > 2.5 is moderate, > 5 strong (Benneke & Seager 2013)."]
    (out / "platon_molecule_significance.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
