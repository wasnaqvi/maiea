"""Patchwork Sing-style survey stack with the PLATON retrievals overlaid.

    python plot_platon_stack.py ~/Patchwork_v17_products/platon_survey_2026-11-25/platon \
        -o ~/Patchwork_v17_products/platon_survey_2026-11-25/platon/population

Same figure as scripts/patchwork/plot_sing_stack_v2.py (Sing et al. 2016,
Fig. 1; Jaziri et al. 2026, Fig. B.1): relative altitude z(lambda)/H_eq,
H_eq at mu = 2.3, one row per planet, coolest at the top, coloured by T_eq,
each detector binned on its own fixed log-lambda grid (R ~ 40 by default)
with the NRS1/NRS2 gap kept. Added: each planet's retrieved model (the
median of the equilibrium-retrieval posterior draws, smoothed to R ~ 200)
as a line in the row's colour.

The data are the spectrum the retrieval fitted (models.npz). NRS2 is shifted
by that retrieval's median NRS1-NRS2 offset, so data and model sit on one
scale. z uses the same reference depth for data and model: the planet's
inverse-variance mean binned depth.

Sample: R_p >= 1.75 R_E (Patchwork I) unless --all.
"""
import argparse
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
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.ticker import FixedLocator, MultipleLocator  # noqa: E402

import exoplot as xp  # noqa: E402
from plot_sing_stack_v2 import (FEATURES, GAP, NRS1_RANGE, NRS2_RANGE, DISPLAY_NAME,  # noqa: E402
                                DISPLAY_ERR_CLIP, DISPLAY_ERR_MAX_H, TEQ_LIM, log_edges,
                                rebin, row_layout, teq_cmap)

R_SUN, R_EARTH, M_EARTH, AU = 6.957e8, 6.371e6, 5.972e24, 1.495978707e11
G, K_B, AMU, MU = 6.674e-11, 1.380649e-23, 1.66053907e-27, 2.3
MODEL_R = 200


def load(root, R, include_all, model_mode):
    items = []
    for d in sorted(Path(root).iterdir()):
        m = d / model_mode / "models.npz"
        s = d / model_mode / "summary.json"
        if not (m.exists() and s.exists()):
            continue
        summ = json.loads(s.read_text())
        p = summ["planet_params"]
        rp, mp = float(p["rp_rearth"]), float(p["mp_mearth"])
        if rp < 1.75 and not include_all:
            continue
        rs_m, rp_m = float(p["rstar_rsun"]) * R_SUN, rp * R_EARTH
        teq = summ["Teq_K"]
        g = G * mp * M_EARTH / rp_m ** 2
        h_m = K_B * teq / (MU * AMU * g)
        z = np.load(m)
        n1 = int(z["n_nrs1"])
        bins_um = 1e6 * z["bins_m"]
        w = bins_um.mean(axis=1)
        hw = 0.5 * (bins_um[:, 1] - bins_um[:, 0])
        depth = 1e6 * z["depth"].copy()
        depth[n1:] -= 1e6 * float(z["offset_nrs2_median"])   # onto NRS1's scale
        err = 1e6 * z["depth_err"]
        binned = {}
        for det, sl, rng in (("NRS1", slice(0, n1), NRS1_RANGE), ("NRS2", slice(n1, None), NRS2_RANGE)):
            binned[det] = rebin(dict(wave_um=w[sl], wave_err_um=hw[sl], depth_ppm=depth[sl],
                                     depth_err_ppm=err[sl]), log_edges(*rng, R))
        dd = np.r_[binned["NRS1"]["depth"], binned["NRS2"]["depth"]]
        ee = np.r_[binned["NRS1"]["err"], binned["NRS2"]["err"]]
        ref = float(np.sum(dd / ee ** 2) / np.sum(1 / ee ** 2))

        def to_z(dppm):
            D = np.clip(dppm, 1.0, None) * 1e-6
            return rs_m * (np.sqrt(D) - np.sqrt(ref * 1e-6)) / h_m

        for b in binned.values():
            b["z"] = to_z(b["depth"])
            D = np.clip(b["depth"], 1.0, None) * 1e-6
            b["zerr"] = rs_m * b["err"] * 1e-6 / (2 * np.sqrt(D)) / h_m
        med = float(np.median(np.r_[binned["NRS1"]["zerr"], binned["NRS2"]["zerr"]]))
        for b in binned.values():
            b["show"] = (b["zerr"] <= DISPLAY_ERR_CLIP * med) & (b["zerr"] <= DISPLAY_ERR_MAX_H)
        # model: median of the posterior draws, smoothed to MODEL_R per detector
        mw = 1e6 * z["wavelength_m"]
        mdep = 1e6 * (z["band_p50"] if len(z["band_p50"]) else z["best_fit"])
        model = []
        for rng in (NRS1_RANGE, NRS2_RANGE):
            lo = max(rng[0], bins_um[:n1].min() if rng is NRS1_RANGE else bins_um[n1:].min())
            hi = min(rng[1], bins_um[:n1].max() if rng is NRS1_RANGE else bins_um[n1:].max())
            e = log_edges(lo, hi, MODEL_R)
            idx = np.digitize(mw, e) - 1
            ok = (idx >= 0) & (idx < len(e) - 1)
            cnt = np.bincount(idx[ok], minlength=len(e) - 1)
            val = np.bincount(idx[ok], mdep[ok], minlength=len(e) - 1)
            good = cnt > 0
            model.append((np.sqrt(e[1:] * e[:-1])[good], to_z(val[good] / cnt[good])))
        name = summ["planet"]
        items.append(dict(slug=d.name, name=name, label=DISPLAY_NAME.get(name, name),
                          p=dict(teq=teq, rp=rp), bins=binned, model=model))
    items.sort(key=lambda it: it["p"]["teq"])
    return items


def plot(items, out, stem, spacing=6.0, ncols=2):
    cmap, norm = teq_cmap(), Normalize(*TEQ_LIM)
    per = int(np.ceil(len(items) / ncols))
    cols = [items[i * per:(i + 1) * per] for i in range(ncols)]
    layouts = [row_layout(c, spacing) for c in cols]
    span = max(-min(b) for b in layouts) + spacing
    W = 7.1   # AAS full width, printed size
    H = min(11.0, 1.1 + 0.17 * span)
    fig = plt.figure(figsize=(W, H))
    top, bot = 1 - 0.75 / H, 0.55 / H
    left, label_w, gapw = 0.068, 0.165, 0.015
    pw = (1 - left - 0.005 - ncols * label_w - (ncols - 1) * gapw) / ncols
    axes = [fig.add_axes([left + c * (pw + label_w + gapw), bot, pw, top - bot]) for c in range(ncols)]
    ymax, ymin = 0.95 * spacing, -span + 0.2 * spacing
    for ax, rows, base in zip(axes, cols, layouts):
        for lab, lo, hi in FEATURES:
            ax.axvspan(lo, hi, color="#eceef2", lw=0, zorder=0)
            # SO2 and CO2 sit close: drop SO2's label a line so they do not touch.
            dy = 0.55 if "SO" in lab else 0.0
            ax.text(0.5 * (lo + hi), ymax - (0.06 + dy * 0.12) * spacing, lab, ha="center", va="top",
                    fontsize=9.5, color="#3b3f46", zorder=5)
        ax.axvspan(*GAP, facecolor="white", edgecolor="#c4c8cf", hatch="/////", lw=0, zorder=0.5)
        for it, y0 in zip(rows, base):
            col = cmap(norm(it["p"]["teq"]))
            ax.axhline(y0, color="#9aa0a8", lw=0.45, ls=(0, (1.2, 1.8)), zorder=1)
            for mx, mz in it["model"]:
                ax.plot(mx, y0 + mz, color=col, lw=1.4, zorder=2.5, solid_capstyle="round")
            for b in it["bins"].values():
                k = b["show"]
                x, zz, ze = b["wave"][k], y0 + b["z"][k], b["zerr"][k]
                xerr = np.vstack([x - b["wlo"][k], b["whi"][k] - x])
                ax.errorbar(x, zz, yerr=ze, xerr=xerr, fmt="none", ecolor="#3d4148",
                            elinewidth=0.55, capsize=0, zorder=3)
                ax.plot(x, zz, "o", ms=3.8, mfc=col, mec="#15171a", mew=0.4, zorder=4)
            ax.text(1.02, y0 + 0.17 * spacing, it["label"], transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=10.5, color=col, fontweight="bold",
                    clip_on=False)
            sub = f"{it['p']['teq']:.0f} K, {it['p']['rp']:.2f} $R_\\oplus$"
            ax.text(1.02, y0 - 0.17 * spacing, sub, transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=9.5, color="#555b63", clip_on=False)
        ax.set_xlim(2.84, 5.22)
        ax.set_ylim(ymin, ymax)
        ax.xaxis.set_major_locator(FixedLocator([3.0, 3.5, 4.0, 4.5, 5.0]))
        ax.xaxis.set_minor_locator(MultipleLocator(0.1))
        ax.set_yticks([])
        ax.tick_params(axis="y", which="both", left=False, right=False)
        ax.set_xlabel(r"Wavelength ($\mu$m)")
    # scale bar in the shorter column's free space
    short = int(np.argmax([min(b) for b in layouts]))
    ax = axes[short]
    sb_y = layouts[short][-1] - 0.45 * spacing - 2.0
    if sb_y < ymin + 0.1 * spacing:
        ax, sb_y = axes[0], layouts[0][-1] - 0.45 * spacing - 2.0
    sb_x = 2.97
    ax.plot([sb_x, sb_x], [sb_y, sb_y + 2.0], color="#15171a", lw=1.2, solid_capstyle="butt", zorder=6)
    for yy in (sb_y, sb_y + 2.0):
        ax.plot([sb_x - 0.03, sb_x + 0.03], [yy, yy], color="#15171a", lw=1.0, zorder=6)
    ax.text(sb_x + 0.06, sb_y + 1.0, r"$2\,H_{\rm eq}$ ($\mu=2.3$)", va="center", ha="left",
            fontsize=9.5, zorder=6)
    axes[0].set_ylabel(r"Relative altitude, $z(\lambda)/H_{\rm eq}$ + offset")
    x_end = axes[-1].get_position().x1
    cax = fig.add_axes([left, 1 - 0.42 / H, x_end - left, 0.1 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.5)
    cax.xaxis.set_ticks_position("top"); cax.xaxis.set_label_position("top")
    cax.tick_params(labelsize=9.5, length=2.5, width=0.5, direction="out")
    cax.set_xticks([300, 400, 500, 600, 700, 800, 900, 1000])
    cax.minorticks_off()
    for it in items:
        cax.plot([it["p"]["teq"]] * 2, [0, 1], color="#15171a", lw=0.6,
                 transform=cax.get_xaxis_transform())
    fig.text(x_end + 0.012, 1 - 0.37 / H, r"$T_{\rm eq}$ (K)", fontsize=10.5, ha="left", va="center")
    return xp.finalize(fig, str(out / stem), formats=("pdf",))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("-R", "--resolution", type=float, default=40.0)
    ap.add_argument("--spacing", type=float, default=6.0, help="row offset in H_eq")
    ap.add_argument("--model", default="eq", choices=["eq", "free"])
    ap.add_argument("--all", action="store_true", help="include planets below 1.75 R_E")
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    xp.use_style(fontsize=10.5, family="serif")
    items = [it for it in load(Path(args.root).expanduser(), args.resolution, args.all, args.model)
             if it["slug"] not in set(args.exclude)]
    stem = f"platon_sing_stack_R{args.resolution:g}_{args.model}" + ("_all" if args.all else "")
    for pth in plot(items, out, stem, args.spacing):
        print(pth)
    print(f"{len(items)} planets")


if __name__ == "__main__":
    main()
