# Clouds or mean molecular weight? Muted spectra in Patchwork, and the Patchwork II plan

Status 2026-12-19 (definitions added the same day). Numbers come from the 2026-11-25 PLATON survey
(G395H only; `~/Patchwork_v17_products/platon_survey_2026-11-25/platon`).
Tools are in `scripts/platon/`: `cloud_physics.py`, `muting_diagnosis.py`,
`muting_fingerprints.py` (Fir), `plot_muting.py`, and the new modes of
`retrieve_patchwork.py`. Tests: `tests/scripts/test_cloud_physics.py`.

## 1. Short answers

- **PLATON's background gas is the pseudo-gas `H2-He` with molar mass
  2.300 amu**, i.e. He/H2 = 0.167 by number (x_He = 0.143). We found this
  by inverting μ from our own free-retrieval posteriors: μ = Σ x_i m_i +
  (1 − Σx) m_bg reproduces PLATON's `mu_profile` to 10⁻⁵ in every run,
  with m_bg = 2.29999 ± 0.00001. PLATON builds its `H2-He` collision-induced
  absorption (CIA) as 0.85² (H2–H2) + 0.85 × 0.15 (H2–He)
  (`misc/generate_CIA_files.py`), i.e. 85/15 (He/H2 = 0.176). The two
  disagree by 0.6% in μ, which does not matter. TauREx uses He/H2 = 0.17.
- **The background gas can now be a fitted quantity.** `--mode clr`
  retrieves every gas with centred-log-ratio priors, with N2 and H2-He
  as background candidates. `--mode free --filler N2|H2O|CO2` swaps the
  filler gas. Every free or clr summary now records `background`: for each
  gas, the posterior probability that it dominates, plus the H2-He
  fraction. G395H alone mostly cannot settle this; SOSS is what makes
  it possible (§7).
- **Most flat Patchwork spectra say nothing about μ in G395H.** In the
  equilibrium retrieval, the posterior-to-prior odds of μ ≥ 3.8 are
  B_μ = 1/3–3 for 15 of 23 planets.
  - Heavy envelope preferred (B_μ > 3 in both retrievals): TOI-1231 b
    (17 / 9), TOI-836 b, GJ 9827 d, GJ 1214 b.
  - H2-rich preferred: LTT 3780 c (0.14 / 0.21).
- **Whether a condensate cloud can mute an H2-rich envelope depends on
  f_sed, not on metallicity** (corrected 2026-12-19; see the box below).
  Tested at each metallicity with B_cond(Z) (§2), 19-planet paper sample:
  - f_sed ≥ 0.1: the cloud fits at solar metallicity for 12 of the 14
    featureless planets. GJ 9827 d needs ≳ 6× and TOI-776 c ≳ 18× solar.
  - f_sed ≥ 1: the cloud fits 9 of the 14 at no metallicity up to 56×
    solar (GJ 1214 b, GJ 3090 b, GJ 9827 d, HIP 9618 b, TOI-1468 c,
    TOI-451 d, TOI-776 b and c, TOI-836 c), only above ~180× solar.
  - Between 1× and 56× solar, metals move the f_sed ≥ 1 cloud top by
    less than a decade, while the deck the spectra allow moves up
    (stronger bands form higher).

  > **Correction (2026-12-19).** The earlier answer here, "condensate
  > clouds can mute an H2-rich envelope, but only a metal-rich one" (11
  > of 23 fail at 1× solar, 4 at 10×, none at 56×), compared the reach
  > with the *median* cloud top of the whole H2-rich branch. Those cloud
  > tops run up to the prior's edge at 10⁻⁶ bar, so the median sat
  > halfway to the prior edge and measured the prior; it also pooled all
  > log Z ≤ 1.75. B_cond(Z) replaces it. The same day, two bugs in
  > cloud_physics.py were fixed (Q_ext clamped below its table, so
  > κ ∝ 1/r for vanishing particles; and the settling-law slope taken
  > against w when the bisection hit its floor, collapsing r_g to
  > 10⁻²⁷ m). They put TOI-451 c's f_sed = 0.1 reach at 10⁻¹¹ bar and
  > changed nothing else in the results.

- **Whether a flat spectrum means a heavy envelope depends on how high
  the aerosols may sit.** We counted the planets with B_μ > 3 for
  μ ≥ 3.8 in the equilibrium retrieval under each hypothesis for the
  deck (§2):

  | hypothesis | B_μ > 3 | B_μ > 20 |
  |---|---|---|
  | any grey deck, which includes haze | 6 | 0 |
  | condensate cloud, f_sed ≥ 0.1 | 8 | 0 |
  | condensate cloud, f_sed ≥ 1 | 13 | 6 |

  - The six with B_μ > 20 under f_sed ≥ 1 are GJ 1214 b, GJ 9827 d,
    TOI-836 b, TOI-1231 b, TOI-776 c and TOI-836 c.
  - LTT 3780 c and TOI-4336 A b stay H₂-rich (B_μ < 1/3) under every
    hypothesis.
  - For 8 planets the data disfavour brown-dwarf-like clouds as the only
    aerosol (B_cond < 1/3 at f_sed ≥ 1): TOI-270 d, TOI-776 b and c,
    TOI-270 b, TOI-836 c, HIP 9618 b, TOI-451 d and GJ 3090 b. Their
    spectra need a cloud more lofted than f_sed = 1, a haze, or a high μ.
  - No planet disfavours f_sed ≥ 0.1. That floor is the value invoked
    for flat Neptune-class spectra (§2), so G395H alone cannot exclude
    an H₂-rich envelope, of solar composition, under lofted clouds.

## 2. Definitions

**Cloud-top pressure, P_top.** PLATON represents a cloud as a grey,
opaque deck. At pressures P > P_top the atmosphere is opaque at every
wavelength, so the transit radius is

    R(λ) = max[ R_gas(λ), R(P_top) ],

where R_gas(λ) is the radius of the cloud-free atmosphere. The deck
therefore removes every part of the spectrum that forms deeper than
P_top. The equilibrium retrieval fits log₁₀ P_top in Pa with a uniform
prior on [−1, 8] (1 µbar to 1 kbar). The figures quote it in bar:
log₁₀ P_top(bar) = log₁₀ P_top(Pa) − 5.

| log₁₀ P_top (bar) | pressure |
|---|---|
| −4 | 10⁻⁴ bar = 0.1 mbar = 10 Pa |
| 0 | 1 bar |
| +2 | 100 bar |

- Pressure axes are inverted, so up means lower pressure and higher
  altitude.
- For a hydrostatic atmosphere, P = P₀ exp(−z/H), so one decade in
  pressure is Δz = H ln 10 ≈ 2.3 scale heights.
- G395H features form at roughly 0.1–10 mbar. A deck must lie above
  that range to hide them.

**Mean molecular weight, μ.** μ is the mean molecular weight of the
model atmosphere at 1 mbar (100 Pa), near the pressures G395H probes.
For each retrieval it is computed with PLATON for 300 posterior draws.

**H₂-rich branch.** This is the set of equilibrium posterior draws with
log Z ≤ 1.75, i.e. ≤ 56× solar. At log Z = 1.75, PLATON's equilibrium
chemistry gives a median μ at 1 mbar of 3.45, so the branch lies below
the 3.8 threshold.

**Cloud test at fixed metallicity, B_cond(Z).** Within 0.25 dex of log
Z, the posterior fraction of decks at or below the condensate reach at
that Z, divided by the prior fraction (uniform log P_top on
[10⁻⁶, 10³] bar). It is the evidence ratio p(D | cloud, Z) / p(D | any
deck, Z); < 1/3 excludes the cloud at that metallicity. nan where fewer
than 50 draws fall in the bin. `cond_by_logz` in muting_diagnosis.py;
stored as `B_cond_fsed{f}_logZ{0,1,1.75}` (rows) and
`B_cond_by_logZ_fsed{f}`, `deck_deepest_by_logZ` (arrays).

**Required cloud top** (kept in the table, superseded by B_cond(Z) for
any conclusion: the branch's cloud tops reach the prior edge, so the
median is prior-driven). Computed within the H₂-rich branch:
- **Typical requirement:** the median of log₁₀ P_top.
- **Lenient requirement:** the 97.5th percentile of log₁₀ P_top, which
  is the deepest deck still consistent with the data.
- **Clear allowed:** the lenient requirement lies within 0.5 dex of the
  bottom of the prior, so the H₂-rich branch needs no cloud.
- **H₂-rich excluded:** the branch holds less than 2% of the posterior.

**Condensate cloud top and condensate reach.** We model a condensate
cloud after Ackerman & Marley (2001):
- **Mass fraction.** The condensate mass fraction falls off above the
  cloud base as q(P) = q_base (P / P_base)^f_sed. Here q_base is the
  condensable mass the metallicity supplies.
- **Particle sizes.** These follow from the balance between settling and
  eddy mixing K_zz. The size distribution is lognormal with σ_g = 2.
- **Optical depth.** With the Mie mass extinction κ at 4 µm, the
  vertical optical depth is τ_vert(P) = ∫₀^P κ q dP′/g. The slant optical
  depth is τ_slant = τ_vert (2π R_p / H_c)^½, with H_c = H / (1 + f_sed).
- **Cloud top.** The condensate cloud top is the pressure at which
  τ_slant = 0.56 (Lecavelier des Etangs et al. 2008).

The **condensate reach** is the lowest such pressure over:
- the condensates KCl, ZnS, Na₂S and water ice;
- K_zz = 10⁶–10¹¹ cm² s⁻¹;
- cloud bases at the shallowest crossing of the condensation curve
  among four Guillot (2010) profiles.

The **critical f_sed** is the largest f_sed for which the condensate
reach still lies above the required cloud top. Every one of these
choices favours clouds, so the reach is an upper bound on how high a
condensate cloud can sit.

**Sedimentation efficiency, f_sed.** In Ackerman & Marley (2001), f_sed
is the ratio of the mass-weighted settling velocity of cloud particles
to the convective mixing velocity. A large f_sed gives a thin cloud of
large particles. A small f_sed gives a vertically extended cloud of small
particles, whose top sits at lower pressure. The literature splits into
three groups.

- **Brown dwarfs.** The spectra of late-M to late-L dwarfs are fitted
  with f_sed ≈ 1–4 (Saumon & Marley 2008; Stephens et al. 2009). T
  dwarfs need f_sed ≳ 4 or no cloud at all.
- **Flat Neptune-class spectra.** These require f_sed ≈ 0.1 (Morley et
  al. 2013 for GJ 1214 b, with ≥ 50× solar; Morley et al. 2015 go down to
  0.01). Brande et al. (2024) fit 15 exo-Neptune spectra as a population
  and find f_sed ≈ 0.1 and ~100× solar, with an intrinsic scatter of
  ~0.5 H. TOI-6478 b gives the same best fit (arXiv:2611.25230). The
  ultrahot Neptune LTT 9779 b instead prefers f_sed = 1–3 when clouds
  are included (arXiv:2609.36206).
- **Microphysical models.**
  - Gao, Marley & Ackerman (2018) derive f_sed from a bin-scheme model.
    It depends on K_zz and on the nucleation rate: materials with low
    surface energy form many small particles (f_sed < 1), those with high
    surface energy form few large ones (f_sed > 1).
  - For GJ 1214 b, microphysical KCl clouds reach above 1 mbar at ≥ 10×
    solar but never 10 µbar (Ohno & Okuzumi 2018). Above a threshold
    metallicity they stop rising, because the particles coagulate and
    settle; porous aggregates relax this (arXiv:1908.02201).
  - Gao & Benneke (2018) find KCl clouds high enough only at ≥ 1000×
    solar with K_zz ≥ 10¹⁰ cm² s⁻¹.

f_sed ≈ 0.1 is therefore the value *inferred* from flat spectra under
the assumption that clouds flatten them, not an independent prediction.
Microphysics generally gives larger effective f_sed or lower cloud tops.
We do not fix f_sed. Instead we test two floors:
- **f_sed ≥ 1:** brown-dwarf-like clouds, the microphysical
  expectation.
- **f_sed ≥ 0.1:** the most lofted value invoked for sub-Neptunes.

A deck higher than the f_sed = 0.1 reach would need a haze, or a cloud
more lofted than any condensate model in this literature.

**Condensate-only hypotheses.** For an f_sed floor f, the hypothesis
C_f is that the deck is a condensate cloud with f_sed ≥ f. Under C_f, no
deck sits higher than the condensate reach, so the prior is truncated to

    log₁₀ P_top ≥ min[ log₁₀ P_reach(log Z; f), 5 ]   (Pa),

where a deck deeper than 1 bar counts as clear. Truncating the prior of
a nested model truncates its posterior identically. This gives two
quantities:

- **B_cond = Z(C_f) / Z(any deck)** = (posterior fraction kept) /
  (prior fraction kept). It is the evidence for the restricted model
  against the unrestricted grey deck. B_cond < 1/3 means the data need a
  deck higher than such clouds can make.
- **B_μ under C_f:** the Bayes factor for μ ≥ 3.8 defined below,
  evaluated with the truncated prior and posterior. If B_μ rises from
  "any deck" to C_f, the muting cannot be a condensate cloud in an
  H₂-rich envelope.

For these quantities, μ ≥ 3.8 is evaluated through the pooled
P(μ ≥ 3.8 | log Z) of all equilibrium runs, for posterior and prior
alike. This uses every posterior draw, rather than the 300 with an
explicit μ.

**Bayes factor for μ, B_μ.** We define two hypotheses that are both
regions of one retrieval's parameter space:
- H_h, a heavy envelope: μ ≥ 3.8, the gas-dwarf threshold of Pagés
  Navarrete (2026);
- H_l, a light envelope: μ < 3.8.

We also define:
- p = P(H_h | D), the fraction of posterior draws with μ ≥ 3.8;
- π = P(H_h), the same fraction under the prior.

For the equilibrium retrieval, π comes from the prior uniform in log Z,
with μ(log Z) taken from all planets' posterior draws pooled together.
For the free retrieval, it comes from drawing log-uniform volume mixing
ratios as PLATON does, rejecting sums above 1, with H₂-He filling the
rest. Bayes' theorem in odds form gives

    P(H_h | D) / P(H_l | D) = B_μ × P(H_h) / P(H_l),

    B_μ ≡ P(D | H_h) / P(D | H_l) = [p / (1 − p)] / [π / (1 − π)].

B_μ is therefore the factor by which the data multiply the prior odds of
a heavy envelope. It equals the ratio of the Bayesian evidences of the
model with its prior restricted to each region.

B_μ is **not** the posterior probability p. The value of p depends on the
prior, and the two retrievals put very different prior weight on heavy
envelopes: π = 0.247 for the equilibrium retrieval, and π = 0.577 for the
nine-gas free retrieval (0.468 for seven gases). A worked example is
TOI-1231 b in the equilibrium retrieval: p = 0.847, so the posterior odds
are 5.53 and the prior odds are 0.328, which gives B_μ = 16.8.

We read B_μ on the scale of Kass & Raftery (1995):

| B_μ | evidence for H_h |
|---|---|
| 1–3 | not worth more than a bare mention |
| 3–20 | positive |
| 20–150 | strong |
| > 150 | very strong |

The reciprocals give the same scale for H_l. We call a planet heavy when
B_μ > 3 and H₂-rich when B_μ < 1/3. Between those values, G395H does not
constrain μ.

Estimation details:
- p is estimated from n posterior draws (n = 300 for the equilibrium
  retrieval) and clipped to [0.5/n, 1 − 0.5/n].
- Its binomial error carries into B_μ. For TOI-1231 b, p = 0.85 ± 0.02
  gives B_μ ≈ 14–20.

**Detection of features, ln B_eq/flat.** This is the natural log of the
evidence ratio between the equilibrium retrieval and the featureless flat
model, fitted to the same spectrum. We count features as detected when
ln B_eq/flat > 3.

**Scale-or-clip test.** Let t(λ) be the cloud-free H₂-rich template on
the planet's channels, with its mean removed. We fit the data with two
models, each with a free offset per detector or instrument segment:
- **Scaled:** δ = a + b t.
- **Clipped:** δ = a + b max(t − c, 0), with the clip level c searched.

Both models use the same errors, inflated by the scaled model's reduced
χ² when that exceeds 1. The test statistic is

    ΔBIC = (χ²_scaled − χ²_clipped) / s − ln n,

where s is the inflation factor and n the number of channels. Positive
values prefer clipping, the signature of a uniform deck. When scaling is
preferred, μ_clear / b is the μ that would explain the muting by itself.

**Chromatic scaling test.** The same scaled model is fitted again with
one b per segment. The statistic Δχ² = (χ²_common b − χ²_per-segment b)
/ s is compared with a χ² distribution with K − 1 degrees of freedom,
where K is the number of segments. High μ predicts equal b in every
segment. Sub-micron aerosols predict b that falls towards the blue.

## 3. What muting looks like: four mechanisms, two shapes

Transmission radius at wavelength λ (Lecavelier des Etangs et al. 2008;
Benneke & Seager 2012):

    z(λ) ≈ H ln[ σ(λ) n_ref sqrt(2π R_p H) / τ_eq ],   τ_eq ≈ 0.56,
    δ(λ) ≈ δ_0 + (2 R_p H / R_s²) ln σ(λ),              H = k T / (μ g).

The observed depth is therefore a function of the *log opacity*
ln σ(λ) of the clear atmosphere. Each muting mechanism changes that
function in its own way:

| mechanism | δ against ln σ | relative band strengths | short-wavelength end | G395H tell | SOSS tell |
|---|---|---|---|---|---|
| **High μ, inert dilution** (N2) | straight line, slope × μ_ref/μ | unchanged | Rayleigh slope −4H shrinks with H | all features shrink by one factor | H2O 1.15/1.4/1.9 µm bands shrink by the same factor |
| **High μ from metallicity** | straight line, smaller slope | CO2/H2O grows ∝ Z; CH4 weakens (Moses et al. 2013) | as above | CO2 4.3 µm strong relative to H2O | H2O bands vs CO2 |
| **Uniform grey deck** (cloud top P_c) | hockey stick: flat below an opacity threshold, full slope above | strong band cores survive; weak bands and windows vanish | flat | "you see something, then muting": peaks of CO2 4.3 and CH4 3.3 poke through a flat floor | flat floor at the deck |
| **Patchy deck** (fraction f) | straight line, slope × (1 − f) | unchanged | slope × (1 − f) | **identical to inert-μ scaling** (Line & Parmentier 2016) | same, unless the particles are not grey |
| **Small-particle haze** | adds a λ⁻⁴ term | unchanged | steep slope | slope of 4 H ln(5.18/2.87) = 2.4 H across G395H; tholin bands at 3.4 and 4.6 µm (Jaziri et al. 2026) | slope of 8.6 H over 0.6–5.2 µm |
| **Sub-micron Mie cloud** (KCl, Na2S, AM01) | between scaling and clipping | unchanged | muting stronger in the blue | nearly grey for r ≳ 1 µm | blue features muted more than G395H ones |
| **Water ice** (T_eq ≲ 450 K) | as Mie | unchanged | | 3.1 µm ice band at the G395H blue edge | |

The intuition in the request, *"for μ the spectra are symmetrically
squished; for clouds you see something, then muting"*, is the
distinction between the two shapes in this table:
- **Scaling**: a straight line in δ against ln σ, with a smaller slope.
- **Clipping**: a hockey stick.

Benneke & Seager (2013) made the same point with dR/d ln σ. Two caveats
follow from the table:

1. **Scaling does not single out μ.** A patchy grey deck also scales
   (Line & Parmentier 2016). Three things break that tie:
   - **Chemistry.** If μ is high because Z is high, the band ratios change.
   - **H2 CIA.** CIA scales as x_H2², so dilution weakens it relative to
     the molecular bands.
   - **Colour.** Real cloud particles are grey only for r ≳ 3 µm across
     0.6–5.2 µm.
2. **A haze that removes G395H features must leave a slope.** Muting
   features of ~2–3 H with a Rayleigh haze leaves Δz ≈ 2.4 H across
   G395H. A flat G395H spectrum with no slope therefore argues against
   small-particle haze as the cause. That leaves large (grey) particles
   or μ.

## 4. Three new diagnostics

These are the parts we have not seen elsewhere. Each is implemented and
tested.

**(a) Scale-or-clip test** (`muting_diagnosis.template_test`). It turns
the by-eye rule into a number:
- Take the clear H2-rich template binned on the planet's own channels
  (from `muting_fingerprints.py`).
- Fit the data with it **scaled**: δ = a + b t.
- Fit it again **clipped from below**: δ = a + b max(t − c, 0).
- Report ΔBIC (positive means clipping is preferred) and the scale
  factor b. If scaling wins, μ_clear / b is the μ that would explain the
  muting on its own.

On synthetic data it returns ΔBIC = −5 for a scaled spectrum and +116
for a clipped one. It only has something to work on when there are
features. Run it on the planets with ln B(eq/flat) > 3: K2-18 b,
TOI-4336 A b, TOI-1231 b, LTT 3780 c, TOI-270 d.

**(b) Chromatic scaling** (the same function, one b per segment). μ
scales every wavelength by the same factor. Sub-micron aerosols mute the
blue more, so the test is whether b falls towards the blue:
b_SOSS < b_NRS1 ≈ b_NRS2. A χ² with K − 1 degrees of freedom tests
whether the b values are equal. Within G395H the lever arm is NRS1 to
NRS2, which is weak. With SOSS it is a factor of 8 in wavelength, which
is why this is a Patchwork II measurement.

**(c) Cloud–metallicity coupling** (`cloud_physics.py` +
`muting_diagnosis.py`).
- For each planet, take the eq posterior draws with logZ ≤ 1.75 (the
  H2-rich branch) and read off the cloud top they need: the median, and
  the 97.5% value as a lenient limit.
- Then ask whether an Ackerman & Marley (2001) cloud of KCl, ZnS, Na2S
  or water ice can reach that pressure, and with which f_sed.
- The model is deliberately generous to clouds:
  - the shallowest cloud base over a bracket of Guillot (2010) profiles,
    T_int 60–200 K and κ_IR 10⁻³–10⁻² m² kg⁻¹;
  - K_zz scanned from 10⁶ to 10¹¹ cm² s⁻¹;
  - Mie extinction at 4 µm;
  - the cloud top placed at slant τ = 0.56.
- Repeating this at 1×, 10× and 56× solar gave the old ladder (now
  superseded): it compared the reach with a prior-driven median deck.
  The per-metallicity test is B_cond(Z) (§2).

Validation of the cloud model:
- Condensation temperatures at 1 bar and solar metallicity reproduce
  Morley et al. (2012): Cr 1521, MnS 1343, Na2S 996, ZnS 798, KCl 801 K.
- A KCl cloud on GJ 1214 b with f_sed = 0.1 and K_zz = 10¹⁰ cm² s⁻¹ tops
  out at 0.03 mbar at 1000× solar, 0.09 mbar at 100× and 3.4 mbar at 1×.
  This agrees with Morley et al. (2013) and Gao & Benneke (2018), who
  need f_sed ~ 0.1 and at least 100–1000× solar.

**Also:**
- **Reading a Mie posterior physically.** `am01_inverse` converts a
  PLATON Mie posterior (number density, particle size, scale-height
  fraction, base) into f_sed, K_zz and the base condensate mass fraction
  over what the metallicity can supply (`q_over_available`). A cloud that
  needs `q_over_available` > 1 asks for more metal than the envelope
  has. `--clouds mie` retrievals record this in `summary.json["am01"]`.
- **Fingerprint library.** For every planet, the clear reference plus
  each mechanism of §3, matched to the same G395H peak-to-peak
  (default 30% of clear), over 0.6–5.2 µm (`muting_fingerprints.py`).
  This is the figure that shows, for a given planet, what SOSS would see
  under each explanation of the same G395H spectrum.

## 5. Figures

`plot_muting.py <muting dir>` writes PDFs (figures4astro style):

- `muting_plane.pdf`: one panel per planet, using all equilibrium
  posterior draws.
  - The filled regions are the 68% and 95% posterior in
    (log₁₀ P_top, log₁₀ Z/Z☉). The right axis gives μ at 1 mbar through
    the pooled μ(log Z) relation.
  - The solid and dashed lines are the condensate reach for f_sed = 0.1
    and f_sed = 1.
  - The grey region left of the solid line holds decks higher than any
    condensate cloud with f_sed ≥ 0.1 can sit.
  - The dotted line marks μ = 3.8.

  A flat spectrum gives an L-shaped posterior. One arm is low Z with a
  high deck; the other is high Z with any deck. The question is how much
  of the low-Z arm lies in the grey region.
- `muting_population.pdf`, against T_eq. The shaded band,
  1/3 < B_μ < 3, is where the data do not constrain μ.
  - (a) B_μ from the equilibrium and free retrievals. Rings mark planets
    with ln B_eq/flat > 3.
  - (b) B_μ of the equilibrium retrieval under three hypotheses for the
    deck: any grey deck, a condensate cloud with f_sed ≥ 0.1, or a
    condensate cloud with f_sed ≥ 1 (§2).
- `muting_fingerprints.pdf` (with `--fingerprints`): the matched
  mechanisms per planet.

## 6. μ from the existing retrievals

B_μ is the posterior-to-prior odds of μ ≥ 3.8, the gas-dwarf threshold
of Pagés Navarrete (2026). We quote it instead of a posterior median
because the priors on μ are far from neutral:
- The eq prior puts 25% above 3.8.
- The 9-gas free prior puts 58% above 3.8 (7-gas: 47%; median prior
  μ 4.66).
- The free prior is roughly flat in 1/μ, the uninformative choice of
  Rogers et al. (2026). Reweighting the free posteriors to exactly
  flat-in-1/μ moves medians by less than their errors (GJ 1214 b:
  13 → 17), with effective sample sizes ≥ 8000.

Planets worth discussing:

| planet | B_μ eq / free | note |
|---|---|---|
| TOI-1231 b | 16.8 / 8.9 | the strongest heavy-envelope case; features detected (ln B 5.4) |
| L 98-59 d | 9.8 / 2.6 | the retrievals differ by a factor of four |
| GJ 1214 b, TOI-836 b, GJ 9827 d | 3–5 | heavy, flat; for GJ 9827 d, Pagés Navarrete (2026) find that μ depends on the background prior (18 vs 9.8) |
| LTT 3780 c | 0.14 / 0.21 | H2-rich preferred |
| TOI-4336 A b | 0.23 / 0.81 | eq says H2-rich; free is silent |
| TOI-270 d | 2.46 / 0.06 | the retrievals disagree, as the literature does (Benneke et al. 2024: μ ≈ 5; Holmberg & Madhusudhan 2024: H2-rich); Constantinou et al. (2025) find the high-μ solution is driven by modelling choices |
| K2-18 b | 0.76 / 0.90 | silent on μ despite clear features |

TOI-776 c has the highest deck requirement: 10^0.08 Pa if H2-rich, and
flat in G395H (ln B eq/flat = −1.0). Only Na2S at 56× solar with
f_sed ≤ 0.12 reaches it. GJ 9827 d, TOI-451 d and TOI-836 b are also out
of condensate reach below ~56× solar. These four are where SOSS can best
separate a haze (slope, chromatic scaling) from high μ (uniform scaling).

## 7. Constraining the background gas in Patchwork II

**What G395H can do.** The background gas sets H and, for H2, the CIA
continuum. Between bands, G395H's windows are set by H2 CIA in an
H2-rich envelope and by H2O/CO2 continua in a steam or CO2 envelope.
With feature amplitudes of a few H and 50–100 ppm errors, this is the
weak lever behind B_μ ≈ 1.

**What SOSS adds**:
1. The H2O bands at 1.15, 1.4 and 1.9 µm. These give a second
   amplitude measurement at a different opacity, for the scale-or-clip
   test and the chromatic scaling test.
2. The short-wavelength slope. In clear air it is the Rayleigh slope of
   the background gas, dz/d ln λ = −4H (Lecavelier des Etangs et al.
   2008), a direct H measurement that is independent of the features.
   Its *level* also depends on the background gas: N2's Rayleigh cross
   section is about five times H2's.
3. The 2.1 µm H2–H2 CIA window between the H2O bands.

**Retrieval grid per planet** (compare ln Z only within one spectrum):

| run | command fragment | question |
|---|---|---|
| eq, grey deck | `--mode eq` | baseline (existing) |
| eq, patchy | `--mode eq --clouds patchy` | is scaling by clouds as good as scaling by μ? |
| eq, Na2S Mie | `--mode eq --clouds mie --mie-species Na2S` | is a real condensate preferred over grey, and is it physical (`am01`)? |
| free, N2 filler | `--mode free --filler N2` | inert heavy background vs H2-He (compare to `free`) |
| clr | `--mode clr --gases H2O,CH4,CO2,CO,NH3,SO2,H2S --bg-gases N2,H2-He` | what dominates the envelope (`background.p_dominant`) |
| + SOSS | add `--extra soss=<csv>` to any of the above | each SOSS spectrum gets its own `offset_soss` |

**PLATON limitations to state in the paper:**
- PLATON 7 has CIA only for H2–H2 and H2–He. An N2, H2O or CO2
  background has no continuum of its own (no N2–N2 at 4.3 µm, no H2O
  self-continuum). Missing continuum leaves the windows too transparent,
  so a model has to raise μ further to mute the features. **Steam-world
  μ from PLATON is biased high.**
- N2 stands in for any spectrally inactive heavy gas.
- The named-species Mie option works by patching PLATON's
  `TransitDepthCalculator.compute_depths` (the retriever only builds a
  constant refractive index). This is checked against the v7.0 source
  and must be re-checked after an upgrade.

## 8. Running it

The condensate-only analysis (§2) and both figures in §5 use only the
existing equilibrium posteriors. They need no new jobs. New jobs answer
two questions those posteriors cannot:

- **Patchy clouds.** A uniform deck can only clip the spectrum. When a
  spectrum looks scaled, the current model can only explain it with high
  μ, so the heavy-envelope Bayes factors may be inflated (Line &
  Parmentier 2016).
- **The background gas.** The current free retrieval fixes H₂-He as the
  filler gas, so an inert heavy background cannot be represented.

Jobs on Fir, in order of priority. All are GPU retrievals except job 4.
The submitter refuses a planet that has a live job, so submit one wave,
wait for its jobs to finish (`squeue -u $USER`), then submit the next.
`SUFFIX` tells the submitter's skip check which output directory the
wave writes.

0. Update the code (`git status` first; move aside any file git refuses
   to overwrite):

```bash
cd ~/aster/maiea && git status --short && git pull
```

1. **Patchy clouds (essential).** Tests whether the heavy-envelope
   Bayes factors survive when clouds may also scale the features.

```bash
MODES=eq EXTRA="--clouds patchy" SUFFIX=_patchy bash ~/aster/maiea/scripts/platon/submit_platon_survey.sh --submit
```

2. **Background gas (essential).** Centred-log-ratio retrieval with N2
   and H2-He competing as the background gas.

```bash
MODES=clr bash ~/aster/maiea/scripts/platon/submit_platon_survey.sh --submit
```

3. **Na2S cloud (recommended).** A real condensate instead of a grey
   deck. Na2S is the condensate the diagnosis needs. The run also
   reports f_sed and the condensable mass the posterior implies.

```bash
MODES=eq EXTRA="--clouds mie --mie-species Na2S" SUFFIX=_mieNa2S bash ~/aster/maiea/scripts/platon/submit_platon_survey.sh --submit
```

4. **Fingerprints (CPU; can run alongside the waves).** These are
   forward models, not retrievals. They give the templates for the
   scale-or-clip test and the `muting_fingerprints.pdf` figure.

```bash
cd ~/scratch && sbatch --account=def-ncowan --time=03:00:00 --cpus-per-task=4 --mem=32G --job-name=platon_fingerprints --output=%x_%j.out --wrap "~/bin/platon-python ~/aster/maiea/scripts/platon/muting_fingerprints.py --all"
```

5. Optional: `MODES=free EXTRA="--filler N2" SUFFIX=_bgN2`, which
   job 2 largely covers.

Check that each wave's planets finished (`summary.json` present), then
pack the new runs without the PLATON-only `result.pkl`:

```bash
cd ~/scratch && tar czf platon_muting.tar.gz --exclude=result.pkl platon/*/eq_patchy platon/*/clr platon/*/eq_mieNa2S platon/fingerprints
```

On the Mac:

```bash
scp wasi@login2.fir.alliancecan.ca:scratch/platon_muting.tar.gz ~/Patchwork_v17_products/platon_survey_2026-11-25/
```

```bash
cd ~/Patchwork_v17_products/platon_survey_2026-11-25 && tar xzf platon_muting.tar.gz
```

```bash
python scripts/platon/muting_diagnosis.py ~/Patchwork_v17_products/platon_survey_2026-11-25/platon --fingerprints ~/Patchwork_v17_products/platon_survey_2026-11-25/platon/fingerprints
```

```bash
python scripts/platon/plot_muting.py ~/Patchwork_v17_products/platon_survey_2026-11-25/platon/muting --fingerprints ~/Patchwork_v17_products/platon_survey_2026-11-25/platon/fingerprints
```

The diagnosis does not read the patchy, clr or Na2S runs yet. That will
be added once their outputs exist.

## 9. Caveats

- The condensate reach is generous to clouds:
  - the shallowest base over the T–P bracket;
  - the best K_zz;
  - an AM01 profile with no nucleation barrier. Gao & Benneke (2018)
    find ZnS needs KCl to nucleate on, and KCl itself needs ≥ 1000×
    solar with K_zz ≥ 10¹⁰ in their microphysical model.

  "Plausible" here is an upper bound on how easy clouds are.
- The condensate-only hypotheses treat a deck below 1 bar as clear
  (G395H probes well above it), and use the pooled
  P(μ ≥ 3.8 | log Z) rather than per-draw μ. The unrestricted B_μ
  computed this way reproduces the draw-based value to about 10%.
- The deck requirement comes from PLATON's grey deck. A real cloud with
  a finite scale height mutes somewhat higher than its 0.56-τ top.
- μ is evaluated at 1 mbar. The eq μ–logZ relation used for the
  condensate curves is the survey median (weakly dependent on C/O and T).
- B_μ depends on the 3.8 threshold. The tables keep P(μ ≥ 3.8) for both
  posterior and prior, so another threshold can be read off later.

## References

- Ackerman & Marley 2001, ApJ 556, 872
- Benneke & Seager 2012, ApJ 753, 100
- Benneke & Seager 2013, ApJ 778, 153
- Benneke et al. 2024 (TOI-270 d)
- Brande et al. 2024, ApJL 961, L23 (arXiv:2310.07714)
- Constantinou et al. 2025, arXiv:2511.13830
- Fortney 2005, MNRAS 364, 649
- Gao & Benneke 2018, ApJ 863, 165
- Gao, Marley & Ackerman 2018, ApJ 855, 86 (arXiv:1802.06241)
- Guillot 2010, A&A 520, A27
- Holmberg & Madhusudhan 2024 (TOI-270 d)
- Jaziri, Drant & Turbet 2026, arXiv:2611.32950
- Kitzmann & Heng 2018, MNRAS 475, 94 (LX-MIE)
- Kreidberg et al. 2014, Nature 505, 69
- Lecavelier des Etangs et al. 2008, A&A 481, L83
- Line & Parmentier 2016, ApJ 820, 78
- Morley et al. 2012, ApJ 756, 172
- Morley et al. 2013, ApJ 775, 33 (arXiv:1305.4124)
- Morley et al. 2015, ApJ 815, 110
- Moses et al. 2013, ApJ 777, 34
- Ohno & Okuzumi 2018, ApJ 859, 34 (arXiv:1804.05708)
- Ohno et al. 2024, arXiv:2410.10186 (GJ 1214 b)
- Pagés Navarrete 2026, arXiv:2609.34635
- Rogers et al. 2026, arXiv:2601.14254
- Saumon & Marley 2008, ApJ 689, 1327
- Stephens et al. 2009, ApJ 702, 154
- SPACE IV, TOI-6478 b, arXiv:2611.25230
- LTT 9779 b NIRISS/NIRSpec, arXiv:2609.36206
- Rosner 2000, *Transport Processes in Chemically Reacting Flow Systems*
- Zhang et al. 2024, arXiv:2410.22398 (PLATON 6, CLR priors)
