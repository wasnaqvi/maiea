#!/usr/bin/env python
"""Publication white-light-curve figures for Patchwork v1.7.

Reads only what each white fit already saved, no refit:
  fits/<visit>/<nrs1|nrs2>/white_lightcurve_residuals.npz   time, flux, model, gp
  fits/<visit>/<nrs1|nrs2>/white_fit_summary.json           posteriors

    python plot_white_light_v2.py ~/Patchwork_v17_products -o figures_white_light
        [--planets K2_18_b TOI_4336_A_b] [--bin-min 10]

Writes, per visit, ``<slug>_<visit>_white_light.pdf/png``: NRS1 | NRS2 side by
side, three rows each --
  (a) raw    the normalised white-light flux with the fitted full model
             (transit x systematics + GP), both binned;
  (b) detrended  flux - (model - transit): the same integrations with the
             systematics and GP removed, with the fitted transit model;
  (c) residuals  flux - model, with the band a white-noise-only series would
             fill at this binning.
and ``patchwork_white_light_atlas.pdf/png``: every visit's detrended NRS1 and
NRS2 binned curves on one page.

Grey points are the individual integrations (one per detector readout, e.g.
11.7 s for K2-18 b on 2023 January 20); filled circles are the same data averaged in fixed
``--bin-min`` bins, with error bars = standard error of the mean in the bin.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

DET_RANGE = {"NRS1": "2.87–3.72 µm", "NRS2": "3.82–5.18 µm"}
COL_RAW = "#AEB6C4"      # individual integrations
COL_BIN = "#1B1F27"      # binned points
COL_MODEL = "#D1495B"    # transit model
COL_SYS = "#2F6DB5"      # full systematics model (raw panel)
COL_BAND = "#D9DEE7"     # expected white-noise band
DISPLAY_NAME = {"TOI-836.01": "TOI-836 c"}


PLANET_COLS = ("#4d9221", "#8e3a9e")   # per-planet transits in a two-planet visit


def style():
    return {
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5,
        "axes.linewidth": 0.7, "axes.labelsize": 8.5,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.2, "ytick.major.size": 3.2, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    }


# ------------------------------------------------------------------ data
def _batman(t, t0, per, rp, a, b, q1, q2):
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from aster_toolkit.data_reduction.juliet import _repair_batman_namespace
    _repair_batman_namespace()   # Mac exo env: batman's __init__ is clobbered
    import batman
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = t0, per, rp, a
    p.inc = float(np.degrees(np.arccos(b / a)))
    p.ecc, p.w, p.limb_dark = 0.0, 90.0, "quadratic"
    p.u = [2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)]
    return batman.TransitModel(p, np.asarray(t, float)).light_curve(p)


def _med(x):
    return float(x["median"]) if isinstance(x, dict) else float(x)


def planet_models(s, t, inst):
    """Transit light curve of each planet in the fit, the fitted planet first.

    A visit with a declared companion (two-planet fit) carries the companion's
    geometry in ``companions``; limb darkening is shared, since it belongs to the
    star. Returns a list of (planet name or None, flux)."""
    m = lambda k: _med(s[k])  # noqa: E731
    q1, q2 = m(f"q1_{inst}"), m(f"q2_{inst}")
    out = [(s.get("planet_name"), _batman(t, m("t0_p1"), m("P_p1"), m("p_p1"), m("a_p1"), m("b_p1"), q1, q2))]
    for c in s.get("companions") or []:
        out.append((c["planet_name"], _batman(t, _med(c["t0"]), _med(c["P"]), _med(c["p"]),
                                              _med(c["a"]), _med(c["b"]), q1, q2)))
    return out


def transit_model(s, t, inst):
    """All transits in the visit, combined as 1 + sum_i (F_i - 1) like the fit."""
    return 1.0 + sum(f - 1.0 for _, f in planet_models(s, t, inst))


def load_det(fit_dir: Path):
    js, nz = fit_dir / "white_fit_summary.json", fit_dir / "white_lightcurve_residuals.npz"
    if not (js.is_file() and nz.is_file()):
        return None
    s = json.loads(js.read_text())
    with np.load(nz) as d:
        t, f, m = (np.asarray(d[k], float) for k in ("time", "flux", "model"))
    inst = s.get("instrument") or fit_dir.name.upper()
    o = np.argsort(t)
    t, f, m = t[o], f[o], m[o]
    tr = transit_model(s, t, inst)
    t0 = float(s["t0_p1"]["median"])
    grid = np.linspace(t.min(), t.max(), 4000)
    dep = s["depth_ppm"]
    return dict(
        s=s, inst=inst, hr=(t - t0) * 24, raw=f, model=m, transit=tr,
        det=f - (m - tr), res=f - m, grid_hr=(grid - t0) * 24, grid_tr=transit_model(s, grid, inst),
        grid_planets=planet_models(s, grid, inst) if s.get("companions") else [],
        depth=float(dep["median"]), depth_err=0.5 * (float(dep["plus"]) + float(dep["minus"])),
        dt_s=float(np.median(np.diff(t)) * 86400),
        beta=(s.get("rednoise") or {}).get("beta_median"),
        beta_gp=(s.get("rednoise_after_gp") or {}).get("beta_median"),
        n_reg=len(s.get("regressor_names") or []),
        gp=(s.get("noise_model") or {}).get("kind", ""),
    )


def binned(x, y, width_hr):
    edges = np.arange(x.min(), x.max() + width_hr, width_hr)
    idx = np.digitize(x, edges)
    bx, by, be, bn = [], [], [], []
    for k in np.unique(idx):
        m = idx == k
        if m.sum() < 3:
            continue
        bx.append(x[m].mean()); by.append(y[m].mean())
        be.append(y[m].std(ddof=1) / np.sqrt(m.sum())); bn.append(m.sum())
    return map(np.asarray, (bx, by, be, bn))


# Programme per (planet, visit) from the MAST cross-match. The summaries'
# ``program`` field joins every programme of a planet ("GO 2372 + GO 2722"),
# so it is only trusted when it names one programme.
OBS_CSV = Path(__file__).resolve().parents[2] / "workspace/mast/subneptunes_jwst.csv"
PROGRAM_FALLBACK = {("K2-18 b", "o005"): "GO 2372"}   # jw02372-o005, not in the cross-match


def programme(name: str, visit: str, field: str) -> str:
    if field and "+" not in field:
        return field
    if (name, visit) in PROGRAM_FALLBACK:
        return PROGRAM_FALLBACK[(name, visit)]
    try:
        import csv
        with open(OBS_CSV) as fh:
            for r in csv.DictReader(fh):
                if r["pl_name"] == name and f"-{visit}_" in r["obs_id"] and "G395H" in r["filters"]:
                    return f"GO {r['proposal_id']}"
    except OSError:
        pass
    return ""


def visit_date(s: dict) -> str:
    """UT calendar date of the fitted mid-transit, e.g. '2023 January 20'."""
    from datetime import datetime, timedelta
    jd = float(s["t0_p1"]["median"])
    d = datetime(2000, 1, 1, 12) + timedelta(days=jd - 2451545.0)
    return f"{d.year} {d.strftime('%B')} {d.day}"


def visits(root: Path, planets=None):
    out = []
    for sj in sorted(glob.glob(str(root / "*" / "patchwork_summary.json"))):
        slug = Path(sj).parent.name
        if planets and slug not in planets:
            continue
        name = json.loads(Path(sj).read_text()).get("planet_name", slug)
        for vdir in sorted((root / slug / "fits").glob("o*")):
            dets = {d: load_det(vdir / d.lower()) for d in ("NRS1", "NRS2")}
            dets = {k: v for k, v in dets.items() if v}
            if dets:
                s0 = next(iter(dets.values()))["s"]
                out.append(dict(slug=slug, name=DISPLAY_NAME.get(name, name), visit=vdir.name, dets=dets,
                                date=visit_date(s0),
                                prog=programme(name, vdir.name, s0.get("program", ""))))
    return out


# ------------------------------------------------------------------ per-visit figure
def plot_visit(v, out: Path, bin_min=10.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
    w = bin_min / 60
    prog = v["prog"]
    with plt.rc_context(style()):
        fig = plt.figure(figsize=(7.1, 5.0))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 2.0, 0.95], hspace=0.08, wspace=0.08)
        axes = {}
        ylims = {"raw": [], "det": [], "res": []}
        for c, det in enumerate(("NRS1", "NRS2")):
            d = v["dets"].get(det)
            axr = fig.add_subplot(gs[0, c]); axd = fig.add_subplot(gs[1, c], sharex=axr)
            axs = fig.add_subplot(gs[2, c], sharex=axr)
            axes[det] = (axr, axd, axs)
            if d is None:
                for a in (axr, axd, axs):
                    a.text(0.5, 0.5, f"no {det} fit", transform=a.transAxes, ha="center", color="0.5")
                continue
            hr = d["hr"]
            raw_ppm, mod_ppm = (d["raw"] - 1) * 1e6, (d["model"] - 1) * 1e6
            det_ppm, res_ppm = (d["det"] - 1) * 1e6, d["res"] * 1e6
            pt = dict(ls="none", marker="o", ms=1.4, mew=0, color=COL_RAW, alpha=0.55, rasterized=True, zorder=1)
            # figures4astro: binned data are open circles (white face, dark edge), no caps
            eb = dict(fmt="o", ms=3.4, mfc="white", mec=COL_BIN, mew=0.8, ecolor=COL_BIN, elinewidth=0.7,
                      capsize=0, zorder=4)
            # (a) raw + full model
            axr.plot(hr, raw_ppm, **pt)
            bx, by, be, _ = binned(hr, raw_ppm, w)
            axr.errorbar(bx, by, be, **eb)
            mx, my, _, _ = binned(hr, mod_ppm, w)
            axr.plot(mx, my, color=COL_SYS, lw=1.1, zorder=3)
            # (b) detrended + transit
            axd.plot(hr, det_ppm, **pt)
            bx, by, be, bn = binned(hr, det_ppm, w)
            axd.plot(d["grid_hr"], (d["grid_tr"] - 1) * 1e6, color=COL_MODEL, lw=1.3, zorder=3)
            for k, (_, fp) in enumerate(d["grid_planets"]):   # two-planet visit: each transit alone
                axd.plot(d["grid_hr"], (fp - 1) * 1e6, color=PLANET_COLS[k % len(PLANET_COLS)],
                         lw=0.9, ls="--", zorder=2.5)
            axd.errorbar(bx, by, be, **eb)
            # (c) binned residuals against the band a white-noise-only series
            # would fill at this binning; single integrations are left out
            # here (their scatter is quoted) so the band is readable
            sig = float(np.std(res_ppm))
            rbx, rby, rbe, rbn = binned(hr, res_ppm, w)
            band = sig / np.sqrt(np.median(rbn))
            axs.axhspan(-band, band, color=COL_BAND, lw=0, zorder=0)
            axs.axhline(0, color="0.4", lw=0.7, ls="--", zorder=2)
            axs.errorbar(rbx, rby, rbe, **eb)
            d["_res_lim"] = max(5.0 * band, 1.25 * float(np.max(np.abs(rby) + rbe)))
            # No numbers inside the panels (figures4astro): depth, rms and beta are in the
            # paper's tables and caption.
            axr.set_title(f"{det}  ({DET_RANGE[det]})", fontsize=8.5, pad=4)
            ylims["raw"] += [np.percentile(raw_ppm, 0.5), np.percentile(raw_ppm, 99.5)]
            ylims["det"] += [np.percentile(det_ppm, 0.5), np.percentile(det_ppm, 99.5)]
            ylims["res"] += [d["_res_lim"]]
        # shared y ranges across detectors so the eye compares like with like
        for det, (axr, axd, axs) in axes.items():
            if ylims["raw"]:
                lo, hi = min(ylims["raw"]), max(ylims["raw"]); pad = 0.08 * (hi - lo)
                axr.set_ylim(lo - pad, hi + pad)
                lo, hi = min(ylims["det"]), max(ylims["det"]); pad = 0.06 * (hi - lo)
                axd.set_ylim(lo - pad, hi + pad)
                r = max(ylims["res"]); axs.set_ylim(-r, r)
            for a in (axr, axd, axs):
                a.xaxis.set_minor_locator(AutoMinorLocator()); a.yaxis.set_minor_locator(AutoMinorLocator())
            plt.setp(axr.get_xticklabels(), visible=False); plt.setp(axd.get_xticklabels(), visible=False)
            axs.set_xlabel("Time from mid-transit (h)")
            if det == "NRS2":
                for a in (axr, axd, axs):
                    plt.setp(a.get_yticklabels(), visible=False)
        a1 = axes["NRS1"]
        a1[0].set_ylabel("Normalised flux\n(ppm)")
        a1[1].set_ylabel("Systematics removed\n(ppm)")
        a1[2].set_ylabel(f"Residual, {bin_min:g}-min\nbins (ppm)")
        for a, lab in zip(a1, ("a", "b", "c")):
            a.text(0.012, 0.96, lab, transform=a.transAxes, ha="left", va="top", fontsize=8.5, fontweight="bold")
        # legend, once, above the panels
        from matplotlib.lines import Line2D
        dt = next(iter(v["dets"].values()))["dt_s"]
        handles = [
            Line2D([], [], ls="none", marker="o", ms=3, mew=0, color=COL_RAW, label=f"single integrations ({dt:.1f} s)"),
            Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=COL_BIN, color=COL_BIN,
                   label=f"{bin_min:g}-min bins (±1 s.e.m.)"),
            Line2D([], [], color=COL_SYS, lw=1.2, label="transit × systematics + GP"),
            Line2D([], [], color=COL_MODEL, lw=1.3, label="transit model"),
            Line2D([], [], color=COL_BAND, lw=6, label="±1σ expected for white noise"),
        ]
        gp_names = [n for n, _ in next(iter(v["dets"].values())).get("grid_planets", [])]
        for k, n in enumerate(gp_names):
            handles.insert(4 + k, Line2D([], [], color=PLANET_COLS[k % len(PLANET_COLS)], lw=0.9, ls="--", label=n))
        two_rows = len(handles) > 5
        if two_rows:   # two-planet visit: a second legend row, so lower the panels to make room
            gs.update(top=0.83)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.855 if two_rows else 0.905),
                   ncol=4 if two_rows else 5, handlelength=1.4, columnspacing=1.1, handletextpad=0.5)
        fig.suptitle(f"{v['name']}  ·  {v['date']}  ·  {prog}", y=0.985, fontsize=10)
        out.mkdir(parents=True, exist_ok=True)
        stem = out / f"{v['slug']}_{v['date'].replace(' ', '_')}_white_light"
        fig.savefig(f"{stem}.pdf"); fig.savefig(f"{stem}.svg")
        plt.close(fig)
    return f"{stem}.pdf"


# ------------------------------------------------------------------ atlas
def plot_atlas(vs, out: Path, bin_min=10.0, ncols=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = bin_min / 60
    vs = sorted(vs, key=lambda v: (v["name"], float(next(iter(v["dets"].values()))["s"]["t0_p1"]["median"])))
    n = len(vs)
    nrows = int(np.ceil(n / ncols))
    with plt.rc_context(style()):
        fig, axes = plt.subplots(nrows, ncols, figsize=(7.1, 1.45 * nrows + 0.5))
        axes = np.atleast_2d(axes)
        for ax in axes.flat[n:]:
            ax.axis("off")
        for ax, v in zip(axes.flat, vs):
            depths = [d["depth"] for d in v["dets"].values()]
            gap = 1.6 * max(depths)
            for k, det in enumerate(("NRS1", "NRS2")):
                d = v["dets"].get(det)
                if d is None:
                    continue
                off = -k * gap
                y = (d["det"] - 1) * 1e6 + off
                bx, by, be, _ = binned(d["hr"], y, w)
                col = "#2166ac" if det == "NRS1" else "#b2182b"   # NRS1 blue, NRS2 red, paper-wide
                ax.plot(d["grid_hr"], (d["grid_tr"] - 1) * 1e6 + off, color=COL_MODEL, lw=0.9, zorder=2)
                ax.errorbar(bx, by, be, fmt="o", ms=2.0, mfc="white", mec=col, mew=0.6, ecolor=col,
                            elinewidth=0.5, capsize=0, zorder=3)
            ax.set_title(f"{v['name']} · {v['date']}", fontsize=7.2, pad=2)
            ax.tick_params(labelsize=6, length=2)
            # scale bar = the NRS1 depth, so panels with different depths still read
            ax.set_yticks([])
            ax.text(0.97, 0.5, f"{depths[0]:.0f} ppm", transform=ax.transAxes, ha="right",
                    va="center", fontsize=5.8, color="0.35")
        for ax in axes[-1]:
            ax.set_xlabel("Hours from mid-transit", fontsize=7)
        fig.text(0.005, 0.5, "Relative flux, systematics removed (ppm; NRS2 offset below NRS1)",
                 rotation=90, va="center", fontsize=7.5)
        fig.tight_layout(rect=(0.015, 0, 1, 1), h_pad=0.6, w_pad=0.4)
        stem = out / "patchwork_white_light_atlas"
        fig.savefig(f"{stem}.pdf"); fig.savefig(f"{stem}.svg")
        plt.close(fig)
    return f"{stem}.pdf"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("-o", "--out-dir", default="figures_white_light")
    ap.add_argument("--planets", nargs="*")
    ap.add_argument("--bin-min", type=float, default=10.0)
    ap.add_argument("--exclude-atlas", nargs="*", default=["TOI_270_c"])
    ap.add_argument("--exclude", nargs="*", default=[], help="planet slugs to skip entirely")
    a = ap.parse_args(argv)
    root, out = Path(a.root).expanduser(), Path(a.out_dir).expanduser()
    vs = [v for v in visits(root, a.planets) if v["slug"] not in a.exclude]
    for v in vs:
        print(plot_visit(v, out, a.bin_min))
    print(plot_atlas([v for v in vs if v["slug"] not in a.exclude_atlas], out, a.bin_min))


if __name__ == "__main__":
    main()
