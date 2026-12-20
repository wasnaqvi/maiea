"""Why is a Patchwork spectrum flat: clouds, or a heavy atmosphere?

    python muting_diagnosis.py <platon root> -o <out>

Reads the survey retrievals (<root>/<slug>/{flat,eq,free[_9gas]}) that
retrieve_patchwork.py wrote and answers, per planet, three questions the
G395H data can answer without new runs. Needs numpy/scipy/matplotlib
only, so it runs on the Mac.

1. **Do the data prefer a high mean molecular weight?** mu >= MU_SPLIT
   (3.8, the gas-dwarf threshold of Pages Navarrete 2026) against the
   PRIOR probability of the same, as a Bayes factor
   B_mu = [P/(1-P)]_posterior / [P/(1-P)]_prior. A posterior fraction
   alone is the prior in disguise: the equilibrium prior (uniform logZ)
   puts 25% of its mass above 3.8, the nine-gas free prior (log-uniform
   VMRs in [-12, -0.3], H2-He filler) 58% -- one heavy gas reaching ~10%
   is common. B_mu ~ 1 means G395H says nothing about mu; > 3 or < 1/3
   means it does.
2. **What mu does the free retrieval give under an uninformative mu
   prior?** Rogers et al. (2026) argue that the uninformative prior on
   the envelope is flat in 1/mu (feature amplitude scales as 1/mu); the
   log-uniform VMR prior instead piles up at mu = 2.30, pure H2-He. The
   free posterior is importance-reweighted to a prior flat in 1/mu
   (weights 1/pi(1/mu), pi from Monte Carlo of the run's own prior).
3. **If the envelope is H2-rich, how high must the cloud deck be, and can
   any condensate put one there?** From the equilibrium posterior at
   logZ <= LOGZ_H2_RICH (mu <~ 3.5 in PLATON's grid), the deepest deck
   still allowed (97.5th percentile of the cloud-top pressure; lenient)
   and the typical one (median), then
   cloud_physics.critical_fsed: the largest Ackerman & Marley f_sed for
   which KCl, ZnS, Na2S or water ice still reaches that pressure, with
   the cloud base as shallow as any plausible T-P profile allows and K_zz
   scanned (both choices favour clouds). Brande et al. (2024) fit the
   exo-Neptune population with f_sed ~ 0.1: a deck reachable at f_sed
   >= 1 is "easy", 0.1-1 "plausible", 0.01-0.1 "strained", nothing
   works "no condensate" -- which leaves photochemical haze or a heavy
   envelope. "clear allowed": the H2-rich posterior reaches the
   cloud-free prior edge, so G395H cannot even exclude a clear H2-rich
   atmosphere.

4. **(with --fingerprints) Do the features look scaled or clipped?**
   muting_fingerprints.py (Fir) writes, per planet, a clear H2-rich
   reference spectrum on the planet's own G395H channels. ``template_test``
   fits the data as that template scaled (depth = a + b t; mu or patchy
   clouds, Line & Parmentier 2016) and as that template clipped from below
   (depth = a + b max(t - c, 0); a uniform deck, Benneke & Seager 2013),
   each with the NRS2 offset free, and reports Delta BIC (positive:
   clipping preferred) and the scale factor b. Only planets with
   detected features can say anything here.

5. **If only condensate clouds are allowed, what mu do the data imply?**
   For each f_sed floor in FSED_HYPOTHESES, the condensate reach
   P_reach(log Z) is the highest cloud top any condensate reaches at that
   metallicity (cloud_physics, favourable base and K_zz). The hypothesis
   "the deck is a condensate cloud with f_sed >= f" excludes every deck
   higher than P_reach (a deck deeper than 1 bar counts as clear). Applied
   to the equilibrium posterior and prior alike, it gives
   - B_cond = (posterior fraction kept) / (prior fraction kept), the
     evidence ratio of the restricted model to the unrestricted grey deck;
   - B_mu_cond, the Bayes factor for mu >= 3.8 within the restricted
     model.
   mu >= 3.8 is evaluated here through the pooled P(mu >= 3.8 | log Z) of
   all equilibrium runs (C/O and T move mu little), for posterior and
   prior alike; B_mu_any is the same calculation without the restriction,
   to compare like with like.

Writes muting_diagnosis.{csv,md,json}; the figures come from
plot_muting.py.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cloud_physics as cp  # noqa: E402
from collect_platon_survey import bayes_sigma, describe, load  # noqa: E402

# PLATON 7 molar masses (amu): species_info, and "H2-He" inferred from the
# survey's own free runs (mu = sum x_i m_i reproduces PLATON's mu_profile
# to 1e-5 with m_H2-He = 2.300, i.e. He/H2 = 0.167 by number; PLATON's
# CIA for the pseudo-gas uses 0.85/0.15 weights).
MASSES = {"H2O": 18.0152, "CH4": 16.0423, "CO": 28.010, "CO2": 44.010,
          "NH3": 17.031, "SO2": 64.0638, "H2S": 34.081, "OCS": 60.075,
          "C2H2": 26.038, "HCN": 27.0253, "N2": 28.0134, "H2-He": 2.300}
MU_SPLIT = 3.8          # gas-dwarf threshold (Pages Navarrete 2026)
LOGZ_H2_RICH = 1.75     # eq draws at or below this have mu <~ 3.5
DECK_QUANTILE = 97.5    # deepest deck still allowed, percent
CONDENSATES = ("KCl", "ZnS", "Na2S", "H2O_s")
FSED_POPULATION = 0.1   # Brande et al. 2024 exo-Neptune population fit
# Metallicity ladder for the median deck (cloud-metallicity coupling):
# log10 Z and PLATON's equilibrium mu at 1 mbar there (survey draws).
Z_LADDER = ((0.0, 2.32), (1.0, 2.50))
EQ_LOGZ_PRIOR = (-1.0, 3.0)
EQ_LOGP_PRIOR = (-1.0, 8.0)   # log10 Pa, PLATON eq cloud-top prior
FSED_HYPOTHESES = (1.0, 0.1)  # brown-dwarf-like and exo-Neptune population
LOG_P_CLEAR = 5.0             # log10 Pa: a deck below 1 bar leaves G395H clear
LOGZ_GRID = np.linspace(-1.0, 3.0, 17)
N_SAVED = 3000                # posterior draws kept in the json for figures


def draw_index(n, k=300):
    """The posterior rows retrieve_patchwork.mu_posterior evaluated."""
    return np.random.default_rng(0).choice(n, min(k, n), replace=False)


def posterior(run):
    z = np.load(run["dir"] / "posterior.npz")
    return list(z["names"]), z["samples"], z["mu_1mbar"]


def free_mu(names, samples, filler="H2-He"):
    gases = [n[4:] for n in names if n.startswith("log_") and n[4:] in MASSES]
    X = 10.0 ** samples[:, [names.index("log_" + g) for g in gases]]
    m = np.array([MASSES[g] for g in gases])
    return X @ m + (1.0 - X.sum(1)) * MASSES[filler], gases


def free_prior_mu(gases, lo, hi, n=1_000_000, seed=1):
    """mu under the free run's prior: log10 VMR ~ U(lo, hi) per gas, draws
    summing past 1 rejected (as PLATON does), H2-He filling the rest."""
    rng = np.random.default_rng(seed)
    X = 10.0 ** rng.uniform(lo, hi, size=(n, len(gases)))
    X = X[X.sum(1) < 1.0]
    m = np.array([MASSES[g] for g in gases])
    return X @ m + (1.0 - X.sum(1)) * MASSES["H2-He"]


def odds(p, n):
    p = np.clip(p, 0.5 / n, 1.0 - 0.5 / n)
    return p / (1.0 - p)


def eq_prior_high_mu(planets):
    """P(mu >= MU_SPLIT) under the eq prior (logZ uniform), from the pooled
    mu draws of every eq run binned in logZ (C/O and T move mu little)."""
    lz, mu = [], []
    for pl in planets:
        run = pl["runs"].get("eq")
        if not run:
            continue
        names, s, m = posterior(run)
        idx = draw_index(len(s))
        lz.append(s[idx, names.index("logZ")])
        mu.append(m)
    lz, mu = np.concatenate(lz), np.concatenate(mu)
    edges = np.linspace(*EQ_LOGZ_PRIOR, 41)
    frac = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (lz >= a) & (lz < b)
        frac.append(np.mean(mu[sel] >= MU_SPLIT) if sel.sum() >= 5 else np.nan)
    frac = np.array(frac)
    centers = 0.5 * (edges[1:] + edges[:-1])
    ok = np.isfinite(frac)
    frac = np.interp(centers, centers[ok], frac[ok])
    return float(frac.mean()), centers, frac, (lz, mu)


def pooled_relations(zc, pooled):
    """Median mu and P(mu >= MU_SPLIT) per log Z bin centre, pooled over
    all equilibrium runs (the second is eq_prior_high_mu's frac)."""
    lz, mu = pooled
    half = 0.5 * (zc[1] - zc[0])
    med = np.array([np.median(mu[np.abs(lz - c) <= half]) if
                    np.sum(np.abs(lz - c) <= half) >= 5 else np.nan for c in zc])
    ok = np.isfinite(med)
    return np.interp(zc, zc[ok], med[ok])


def reach_curve(d, f_sed, mu_of_z):
    """log10 Pa of the highest condensate cloud top on LOGZ_GRID (best of
    the condensates and K_zz), capped at LOG_P_CLEAR."""
    out = []
    for lz in LOGZ_GRID:
        mu = float(mu_of_z(lz))
        best = np.inf
        for sp in CONDENSATES:
            for kzz in cp.KZZ_SCAN_CGS:
                top = cp.am01_cloud(sp, d["Teq_K"], d["mp_mearth"], d["rp_rearth"],
                                    mu, float(lz), f_sed, kzz).P_top
                if np.isfinite(top):
                    best = min(best, top)
        out.append(min(np.log10(best), LOG_P_CLEAR) if np.isfinite(best) else LOG_P_CLEAR)
    return np.array(out)


def deck_hypothesis(lz, lp, p_high_of_z, reach=None):
    """B_cond and B_mu under "no deck higher than the condensate reach"
    (reach=None: no restriction). lz, lp: posterior log Z and log10 P_top."""
    lim = (np.interp(lz, LOGZ_GRID, reach) if reach is not None
           else np.full(len(lz), -np.inf))
    keep = lp >= lim
    z = np.linspace(*EQ_LOGZ_PRIOR, 801)
    lim_z = (np.interp(z, LOGZ_GRID, reach) if reach is not None
             else np.full(len(z), EQ_LOGP_PRIOR[0]))
    w = (EQ_LOGP_PRIOR[1] - np.clip(lim_z, *EQ_LOGP_PRIOR)) / np.ptp(EQ_LOGP_PRIOR)
    f_prior = float(w.mean())
    pi = float(np.sum(w * p_high_of_z(z)) / np.sum(w))
    n = int(keep.sum())
    if n == 0:
        return {"B_cond": 0.0, "B_mu": np.nan, "P_highmu": np.nan,
                "prior_highmu": pi, "n_kept": 0}
    p = float(np.mean(p_high_of_z(lz[keep])))
    return {"B_cond": float(keep.mean() / f_prior),
            "B_mu": float(odds(p, n) / odds(pi, 1e6)),
            "P_highmu": p, "prior_highmu": pi, "n_kept": n}


def cond_by_logz(lz, lp, reach, z_grid=None, half=0.25, min_n=50):
    """B_cond at each metallicity: the condensate-only deck hypothesis
    tested at fixed log Z, against the reach at that same log Z.

    Within |log Z - z| <= half, B_cond(z) = (posterior fraction of decks at
    or below the reach) / (prior fraction), the ratio of the conditional
    evidences p(D | cloud, z) / p(D | any deck, z) under the uniform
    log P_top prior. Unlike a deck "needed" quoted as one quantile of the
    pooled H2-rich posterior, it compares the deck each metallicity allows
    with the cloud that metallicity can make, and does not depend on where
    the prior's upper edge sits. Also returns the deepest deck allowed
    (97.5th percentile, log10 Pa) per z. nan where fewer than min_n
    posterior draws fall in the bin (the data exclude that metallicity
    whatever the deck)."""
    z_grid = LOGZ_GRID if z_grid is None else np.asarray(z_grid, float)
    B, deep = [], []
    for z in z_grid:
        sel = np.abs(lz - z) <= half
        if sel.sum() < min_n:
            B.append(np.nan)
            deep.append(np.nan)
            continue
        lim = float(np.interp(z, LOGZ_GRID, reach))
        f_prior = (EQ_LOGP_PRIOR[1] - np.clip(lim, *EQ_LOGP_PRIOR)) / np.ptp(EQ_LOGP_PRIOR)
        f_post = float(np.mean(lp[sel] >= lim))
        B.append(f_post / f_prior if f_prior > 0 else np.nan)
        deep.append(float(np.percentile(lp[sel], DECK_QUANTILE)))
    return np.array(B), np.array(deep)


def reweight_flat_inverse_mu(mu_post, mu_prior, mu_lo=2.30):
    """Importance weights taking the run's mu prior to one flat in 1/mu on
    [1/mu_max, 1/mu_lo]; returns weights and the effective sample size."""
    u_prior = 1.0 / mu_prior
    u = 1.0 / mu_post
    edges = np.linspace(1.0 / mu_prior.max(), 1.0 / mu_lo + 1e-9, 121)
    dens, _ = np.histogram(u_prior, edges, density=True)
    dens = np.maximum(dens, dens[dens > 0].min())
    k = np.clip(np.searchsorted(edges, u) - 1, 0, len(dens) - 1)
    w = np.where((u >= edges[0]) & (u <= edges[-1]), 1.0 / dens[k], 0.0)
    ess = w.sum() ** 2 / (w ** 2).sum() if w.sum() > 0 else 0.0
    return w, float(ess)


def wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return np.interp(np.asarray(q) / 100.0, c, x[o])


def deck_requirement(names, s):
    """Cloud tops (log10 Pa) the H2-rich part of the eq posterior allows:
    the deepest (DECK_QUANTILE) and the median, and that part's posterior
    fraction."""
    lz = s[:, names.index("logZ")]
    pc = s[:, names.index("log_cloudtop_P")]
    arm = lz <= LOGZ_H2_RICH
    if arm.mean() < 0.02:
        return np.nan, np.nan, float(arm.mean())
    return (float(np.percentile(pc[arm], DECK_QUANTILE)),
            float(np.median(pc[arm])), float(arm.mean()))


def condensate_verdict(fcrit):
    """Best condensate (largest critical f_sed) and the verdict."""
    best = max(((f, sp) for sp, (f, _) in fcrit.items() if np.isfinite(f)),
               default=(np.nan, None))
    f, sp = best
    if sp is None:
        return "no condensate", None, np.nan
    for cut, word in ((1.0, "easy"), (FSED_POPULATION, "plausible"),
                      (0.01, "strained")):
        if f >= cut:
            return word, sp, f
    return "no condensate", sp, f


def cloud_test(lp_req, prior_top, d, mu_arm):
    """Verdict for one required deck pressure (log10 Pa)."""
    if not np.isfinite(lp_req):
        return "H2-rich excluded", None, np.nan, {}
    if lp_req >= prior_top - 0.5:
        return "clear allowed", None, np.nan, {}
    fcrit = {sp: cp.critical_fsed(10.0 ** lp_req, sp, d["Teq_K"], d["mp_mearth"],
                                  d["rp_rearth"], mu_arm, LOGZ_H2_RICH)
             for sp in CONDENSATES}
    return (*condensate_verdict(fcrit), fcrit)


def diagnose(planets):
    pi_eq, zc, frac, pooled = eq_prior_high_mu(planets)
    mu_med = pooled_relations(zc, pooled)
    mu_of_z = lambda z: np.interp(z, zc, mu_med)
    p_high_of_z = lambda z: np.interp(z, zc, frac)
    prior_cache = {}
    rows, arrays = [], {}
    for pl in planets:
        runs = pl["runs"]
        if not {"eq", "flat"} <= set(runs):
            continue
        d = describe(pl)
        r = dict(d)
        ln_b = (runs["eq"]["summary"]["ln_evidence"]
                - runs["flat"]["summary"]["ln_evidence"])
        r["lnB_eq_flat"] = ln_b
        r["sigma_eq_flat"] = bayes_sigma(ln_b)

        # 1. eq: P(mu >= split) from the 300 mu draws, against the prior
        names, s, mu = posterior(runs["eq"])
        p_eq = float(np.mean(mu >= MU_SPLIT))
        r["P_highmu_eq"] = p_eq
        r["B_mu_eq"] = float(odds(p_eq, len(mu)) / odds(pi_eq, 1e6))
        idx = draw_index(len(s))
        arr = {"eq_mu": mu.tolist(),
               "eq_logP": s[idx, names.index("log_cloudtop_P")].tolist()}

        # 5. B_mu when the deck may be only a condensate cloud
        lz_all = s[:, names.index("logZ")]
        lp_all = s[:, names.index("log_cloudtop_P")]
        any_deck = deck_hypothesis(lz_all, lp_all, p_high_of_z)
        r["B_mu_any"] = any_deck["B_mu"]
        arr["reach_logZ"] = LOGZ_GRID.tolist()
        for f_sed in FSED_HYPOTHESES:
            reach = reach_curve(d, f_sed, mu_of_z)
            h = deck_hypothesis(lz_all, lp_all, p_high_of_z, reach)
            tag = f"fsed{f_sed:g}"
            r[f"B_mu_cond_{tag}"] = h["B_mu"]
            r[f"B_cond_{tag}"] = h["B_cond"]
            r[f"P_highmu_cond_{tag}"] = h["P_highmu"]
            r[f"prior_highmu_cond_{tag}"] = h["prior_highmu"]
            arr[f"reach_logP_{tag}"] = reach.tolist()
            Bz, deep_z = cond_by_logz(lz_all, lp_all, reach)
            arr[f"B_cond_by_logZ_{tag}"] = Bz.tolist()
            arr["deck_deepest_by_logZ"] = deep_z.tolist()
            for z_l in (0.0, 1.0, 1.75):
                r[f"B_cond_{tag}_logZ{z_l:g}"] = float(Bz[np.argmin(np.abs(LOGZ_GRID - z_l))])
        sub = np.random.default_rng(3).choice(len(s), min(N_SAVED, len(s)), replace=False)
        arr["eq_logZ_all"] = lz_all[sub].tolist()
        arr["eq_logP_all"] = lp_all[sub].tolist()

        # 3. deck needed if H2-rich, and whether a condensate can make it
        lp_req, lp_typ, f_arm = deck_requirement(names, s)
        r["frac_H2rich_eq"] = f_arm
        r["logP_deck_req_Pa"] = lp_req
        r["logP_deck_typ_Pa"] = lp_typ
        prior_top = runs["eq"]["summary"]["priors"]["log_cloudtop_P"][1]
        mu_arm = mu[s[idx, names.index("logZ")] <= LOGZ_H2_RICH]
        mu_arm = float(np.median(mu_arm)) if len(mu_arm) >= 5 else 2.6
        verdict, sp, f, fcrit = cloud_test(lp_req, prior_top, d, mu_arm)
        r["cloud_verdict"], r["best_condensate"], r["fsed_crit"] = verdict, sp, f
        for spc in CONDENSATES:
            r[f"fsed_crit_{spc}"] = fcrit.get(spc, (np.nan, np.nan))[0]
            r[f"Kzz_best_{spc}"] = fcrit.get(spc, (np.nan, np.nan))[1]
        v2, sp2, f2, _ = cloud_test(lp_typ, prior_top, d, mu_arm)
        r["cloud_verdict_typ"], r["best_condensate_typ"], r["fsed_crit_typ"] = v2, sp2, f2
        # The same median deck made at lower metallicity: a condensate cloud
        # that hides features needs condensable mass, i.e. metals.
        for lz, mu_z in Z_LADDER:
            fz = [cp.critical_fsed(10.0 ** lp_typ, spc, d["Teq_K"], d["mp_mearth"],
                                   d["rp_rearth"], mu_z, lz)[0]
                  for spc in CONDENSATES] if np.isfinite(lp_typ) else []
            fz = [f for f in fz if np.isfinite(f)]
            r[f"fsed_typ_logZ{lz:g}"] = max(fz) if fz else np.nan

        # 2. free: mu from every posterior row, prior by Monte Carlo
        fr = runs.get("free")
        if fr:
            fn, fs, _ = posterior(fr)
            mu_f, gases = free_mu(fn, fs)
            lo, hi = fr["summary"].get("log_vmr_prior") or (-12.0, -0.3)
            key = (tuple(gases), lo, hi)
            if key not in prior_cache:
                prior_cache[key] = free_prior_mu(gases, lo, hi)
            mu_pr = prior_cache[key]
            pi_f = float(np.mean(mu_pr >= MU_SPLIT))
            p_f = float(np.mean(mu_f >= MU_SPLIT))
            r["P_highmu_free"] = p_f
            r["prior_highmu_free"] = pi_f
            r["B_mu_free"] = float(odds(p_f, len(mu_f)) / odds(pi_f, len(mu_pr)))
            q = np.percentile(mu_f, [15.865, 50, 84.135])
            r["mu_free"] = q.tolist()
            w, ess = reweight_flat_inverse_mu(mu_f, mu_pr)
            r["mu_free_flatinv"] = wquantile(mu_f, w, [15.865, 50, 84.135]).tolist()
            r["ess_flatinv"] = ess
            r["P_highmu_free_flatinv"] = float(w[mu_f >= MU_SPLIT].sum() / w.sum())
            sub = np.random.default_rng(2).choice(len(mu_f), min(3000, len(mu_f)),
                                                  replace=False)
            arr["free_mu"] = mu_f[sub].tolist()
            arr["free_w"] = (w[sub] / w[sub].max()).tolist()
            arr["free_logP"] = fs[sub, fn.index("log_cloudtop_P")].tolist()
        rows.append(r)
        arrays[d["slug"]] = arr
        print(f"{d['planet']:14s} Teq {d['Teq_K']:4.0f}  lnB {ln_b:5.1f}  "
              f"B_mu eq {r['B_mu_eq']:6.2f} free {r.get('B_mu_free', np.nan):6.2f}  "
              f"deck<{lp_req:5.2f}/{lp_typ:5.2f}  {verdict}"
              + (f" ({sp}, f_sed<={f:.2g})" if sp else "") + f" | typical: {v2}"
              + (f" ({sp2}, f_sed<={f2:.2g})" if sp2 else ""))
    return rows, arrays, pi_eq


def _wlsq(A, d, err):
    """Weighted least squares; returns coefficients, chi2, covariance."""
    Aw, dw = A / err[:, None], d / err
    coef, *_ = np.linalg.lstsq(Aw, dw, rcond=None)
    chi2 = float(np.sum((dw - Aw @ coef) ** 2))
    cov = np.linalg.pinv(Aw.T @ Aw)
    return coef, chi2, cov


def template_test(depth, err, template, seg_masks, n_cut=40):
    """Scaled vs clipped clear template (see module docstring, item 4).

    seg_masks: one boolean mask per spectrum segment, the first being the
    reference (NRS1); every other segment gets its own offset. A single
    mask is read as [~mask, mask] (NRS1, NRS2). Errors are inflated by the
    scaled model's reduced chi2 (when > 1), the same factor for every
    model, so the comparisons are of shapes, not noise.

    Also fits one scale factor per segment ("chromatic scaling"): mu
    shrinks features by the same factor at every wavelength, while
    clouds or hazes of sub-micron particles mute the blue more, so
    b_segment falling towards the blue argues for aerosols. Reported as
    the per-segment b and the chi2 drop against a common b."""
    seg_masks = [np.asarray(m, bool) for m in (
        [~np.asarray(seg_masks, bool), np.asarray(seg_masks, bool)]
        if np.asarray(seg_masks).ndim == 1 else seg_masks)]
    seg_masks = [m for m in seg_masks if m.any()]
    t = template - template.mean()
    base = [np.ones_like(depth)] + [m.astype(float) for m in seg_masks[1:]]
    A_s = np.column_stack(base + [t])
    coef_s, chi_s, cov_s = _wlsq(A_s, depth, err)
    n = len(depth)
    infl = max(chi_s / (n - A_s.shape[1]), 1.0)
    best = (np.inf, None, None)
    for c in np.percentile(t, np.linspace(2, 90, n_cut)):
        A_c = np.column_stack(base + [np.maximum(t - c, 0.0)])
        coef_c, chi_c, _ = _wlsq(A_c, depth, err)
        if chi_c < best[0]:
            best = (chi_c, c, coef_c)
    chi_c, c, coef_c = best
    dbic = (chi_s - chi_c) / infl - np.log(n)  # clip has one more parameter
    b, b_err = coef_s[-1], np.sqrt(cov_s[-1, -1] * infl)
    out = {"delta_bic_clip_minus_scale": float(dbic), "scale_b": float(b),
           "scale_b_err": float(b_err), "clip_level_frac": float(
               (c - t.min()) / np.ptp(t)) if np.ptp(t) > 0 else np.nan,
           "chi2_scale": chi_s, "chi2_clip": chi_c, "error_inflation": infl, "n": n}
    if len(seg_masks) > 1:
        A_k = np.column_stack(base + [t * m for m in seg_masks])
        coef_k, chi_k, cov_k = _wlsq(A_k, depth, err)
        k = len(seg_masks)
        out["scale_b_segments"] = [float(v) for v in coef_k[-k:]]
        out["scale_b_segments_err"] = [float(np.sqrt(cov_k[i, i] * infl))
                                       for i in range(len(coef_k) - k, len(coef_k))]
        out["chromatic_dchi2"] = float((chi_s - chi_k) / infl)
        out["chromatic_dof"] = k - 1
    return out


def fingerprint_tests(fp_dir, rows):
    """Run template_test for every planet with a fingerprint file."""
    for r in rows:
        f = Path(fp_dir) / f"{r['slug']}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        if "template_depth" not in z.files:
            continue
        labels = list(z["segment_labels"])
        order = ["nrs1"] + [lab for lab in labels if lab != "nrs1"]
        masks = []
        for lab in order:
            m = np.zeros(len(z["data_depth"]), bool)
            s, e = z["segments"][labels.index(lab)]
            m[s:e] = True
            masks.append(m)
        res = template_test(z["data_depth"], z["data_err"], z["template_depth"], masks)
        res["segment_order"] = order
        meta = json.loads(str(z["meta"]))
        res["mu_if_scaling"] = (meta["mu_clear"] / res["scale_b"]
                                if res["scale_b"] > 2 * res["scale_b_err"] else None)
        r["template_test"] = res
        print(f"{r['planet']:14s} scale b = {res['scale_b']:.2f} ± {res['scale_b_err']:.2f}"
              f"  ΔBIC(clip-scale) = {res['delta_bic_clip_minus_scale']:+.1f}")


def fmt_f(f):
    return "none" if f is None or not np.isfinite(f) else f"{f:.2g}"


def fmt_q(q):
    return f"{q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}]" if q else ""


def write_tables(rows, pi_eq, out):
    cols = ["planet", "slug", "Teq_K", "rp_rearth", "mp_mearth", "in_sample",
            "lnB_eq_flat", "sigma_eq_flat", "P_highmu_eq", "B_mu_eq",
            "P_highmu_free", "prior_highmu_free", "B_mu_free",
            "P_highmu_free_flatinv", "ess_flatinv", "frac_H2rich_eq",
            "logP_deck_req_Pa", "logP_deck_typ_Pa", "cloud_verdict",
            "best_condensate", "fsed_crit", "cloud_verdict_typ",
            "best_condensate_typ", "fsed_crit_typ"] \
        + [f"fsed_typ_logZ{lz:g}" for lz, _ in Z_LADDER] \
        + [f"fsed_crit_{s}" for s in CONDENSATES] \
        + [f"Kzz_best_{s}" for s in CONDENSATES] \
        + ["B_mu_any"] + [f"{k}_fsed{f:g}" for f in FSED_HYPOTHESES
                          for k in ("B_mu_cond", "B_cond", "P_highmu_cond",
                                    "prior_highmu_cond")]
    with open(out / "muting_diagnosis.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["mu_free_p16", "mu_free_p50", "mu_free_p84",
                           "mu_flatinv_p16", "mu_flatinv_p50", "mu_flatinv_p84"])
        for r in rows:
            w.writerow([r.get(c) for c in cols] + list(r.get("mu_free", [None] * 3))
                       + list(r.get("mu_free_flatinv", [None] * 3)))
    lines = [
        f"# Muting diagnosis: clouds or mean molecular weight\n",
        f"mu split {MU_SPLIT}; eq prior P(mu >= {MU_SPLIT}) = {pi_eq:.3f}. "
        "B_mu > 3: data prefer a heavy envelope; < 1/3: an H2-rich one; "
        "in between, G395H is silent on mu.\n",
        f"Deck: deepest cloud top allowed (97.5%) when logZ <= {LOGZ_H2_RICH}; "
        "f_sed: largest Ackerman-Marley f_sed for which a condensate reaches it "
        f"(cloud-favourable base and K_zz). Population f_sed ~ {FSED_POPULATION} "
        "(Brande et al. 2024).\n",
        "| planet | Teq | ln B eq/flat | B_mu (eq) | B_mu (free) | mu free (VMR prior) "
        "| mu free (flat 1/mu) | deck if H2-rich, log Pa (97.5% / median) "
        "| condensate, lenient deck | condensate, median deck "
        "| f_sed for median deck at 1x / 10x / 56x solar |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["Teq_K"]):
        sp = (f" ({r['best_condensate']}, f_sed ≤ {r['fsed_crit']:.2g})"
              if r["best_condensate"] else "")
        sp2 = (f" ({r['best_condensate_typ']}, f_sed ≤ {r['fsed_crit_typ']:.2g})"
               if r["best_condensate_typ"] else "")
        lines.append(
            f"| {r['planet']} | {r['Teq_K']:.0f} | {r['lnB_eq_flat']:.1f} "
            f"| {r['B_mu_eq']:.2f} | {r.get('B_mu_free', float('nan')):.2f} "
            f"| {fmt_q(r.get('mu_free'))} | {fmt_q(r.get('mu_free_flatinv'))} "
            f"(ESS {r.get('ess_flatinv', 0):.0f}) "
            f"| {r['logP_deck_req_Pa']:.2f} / {r['logP_deck_typ_Pa']:.2f} "
            f"| {r['cloud_verdict']}{sp} | {r['cloud_verdict_typ']}{sp2} "
            "| " + " / ".join(fmt_f(r.get(f"fsed_typ_logZ{lz:g}")) for lz, _ in Z_LADDER)
            + f" / {fmt_f(r.get('fsed_crit_typ'))} |")
    deckable = [r for r in rows if np.isfinite(r["logP_deck_typ_Pa"])]
    for lz, _ in Z_LADDER:
        n_no = sum(not np.isfinite(r.get(f"fsed_typ_logZ{lz:g}", np.nan)) for r in deckable)
        lines.append(f"\nAt {10 ** lz:g}x solar no condensate reaches the median deck "
                     f"for {n_no} of {len(deckable)} planets (any f_sed >= 1e-3).")
    lines += [
        "\n## If the deck can only be a condensate cloud\n",
        "B_mu for mu >= 3.8 within the equilibrium model when no deck may sit "
        "higher than the condensate reach for f_sed >= f (decks below "
        f"{10 ** (LOG_P_CLEAR - 5):g} bar count as clear). B_cond: evidence ratio of that "
        "restricted model to the unrestricted grey deck (< 1/3: the data need a "
        "deck higher than any condensate cloud). B_mu (any deck) uses the same "
        "pooled P(mu >= 3.8 | log Z) as the restricted columns.\n",
        "| planet | Teq | B_mu any deck | "
        + " | ".join(f"B_mu, f_sed ≥ {f:g} | B_cond, f_sed ≥ {f:g}" for f in FSED_HYPOTHESES)
        + " |",
        "|---|---|---|" + "---|---|" * len(FSED_HYPOTHESES)]
    for r in sorted(rows, key=lambda r: r["Teq_K"]):
        lines.append(
            f"| {r['planet']} | {r['Teq_K']:.0f} | {r['B_mu_any']:.2f} | "
            + " | ".join(f"{r[f'B_mu_cond_fsed{f:g}']:.2f} | {r[f'B_cond_fsed{f:g}']:.2f}"
                         for f in FSED_HYPOTHESES) + " |")
    (out / "muting_diagnosis.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", help="PLATON survey root (<slug>/<mode>/...)")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--fingerprints", default=None,
                    help="muting_fingerprints.py output dir (adds the template test)")
    args = ap.parse_args()
    out = Path(args.out or Path(args.root) / "muting")
    out.mkdir(parents=True, exist_ok=True)
    planets = load(args.root)
    rows, arrays, pi_eq = diagnose(planets)
    if args.fingerprints:
        fingerprint_tests(args.fingerprints, rows)
    write_tables(rows, pi_eq, out)
    pi_eq_, zc, frac, pooled = eq_prior_high_mu(planets)
    (out / "muting_diagnosis.json").write_text(json.dumps(
        {"mu_split": MU_SPLIT, "logZ_h2_rich": LOGZ_H2_RICH,
         "eq_prior_highmu": pi_eq, "fsed_hypotheses": list(FSED_HYPOTHESES),
         "log_p_clear": LOG_P_CLEAR,
         "pooled_logZ": zc.tolist(), "pooled_mu_median": pooled_relations(zc, pooled).tolist(),
         "pooled_p_highmu": frac.tolist(), "rows": rows, "arrays": arrays},
        default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else o))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
