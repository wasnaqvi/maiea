# Clouds or mean molecular weight? Muted spectra in Patchwork, and the Patchwork II plan

Status 2026-12-19. Numbers come from the 2026-11-25 PLATON survey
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
  fraction. G395H alone mostly cannot settle this (§5). SOSS is what
  makes it possible (§7).
- **Most flat Patchwork spectra say nothing about μ in G395H.** In the
  equilibrium retrieval, the posterior-to-prior odds of μ ≥ 3.8 are
  B_μ = 1/3–3 for 15 of 23 planets.
  - Heavy envelope preferred (B_μ > 3 in both retrievals): TOI-1231 b
    (17 / 9), TOI-836 b, GJ 9827 d, GJ 1214 b.
  - H2-rich preferred: LTT 3780 c (0.14 / 0.21).
- **Condensate clouds can mute an H2-rich envelope, but only a
  metal-rich one.** For each planet, take the median cloud top that an
  H2-rich solution of its spectrum needs:
  - At solar metallicity, no condensate reaches it for 11 of 23 planets
    at any f_sed ≥ 10⁻³.
  - At 10× solar, 4 of 23 still fail (TOI-776 c, GJ 9827 d, TOI-451 d,
    TOI-836 b).
  - At 56× solar, a condensate reaches it for all 23. For the 11
    planets that solar metallicity cannot serve, it is Na2S with
    f_sed = 0.12–0.29, close to the population value f_sed ≈ 0.1
    (Brande et al. 2024).

  PLATON's equilibrium μ is already 3.45 at 56× solar. So clouds and
  high μ are not opposite answers: **both point to a metal-enriched
  envelope.** A *solar* envelope can stay flat only with a photochemical
  haze, and a haze has its own tests (§3, §7).

## 2. What muting looks like: four mechanisms, two shapes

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

## 3. Three new diagnostics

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
- Repeating this at 1×, 10× and 56× solar gives the ladder in §1. A
  cloud needs condensable mass, and that mass is metals.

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
  each mechanism of §2, matched to the same G395H peak-to-peak
  (default 30% of clear), over 0.6–5.2 µm (`muting_fingerprints.py`).
  This is the figure that shows, for a given planet, what SOSS would see
  under each explanation of the same G395H spectrum.

## 4. Figures

`plot_muting.py <muting dir>` writes PDFs (figures4astro style):

- `muting_plane.pdf`: per planet, the equilibrium posterior in
  (cloud-top pressure, μ at 1 mbar), the line μ = 3.8, and the highest
  cloud top any condensate reaches at f_sed = 0.1 (grey shading to its
  left: out of reach). Draws in the shaded region need a haze, an
  f_sed below 0.1, or a higher μ.
- `muting_population.pdf`:
  - (a) B_μ from the eq and free retrievals against T_eq.
  - (b) the cloud top an H2-rich envelope needs (median to the lenient
    limit), with the f_sed = 0.1 condensate reach.
- `muting_fingerprints.pdf` (with `--fingerprints`): the matched
  mechanisms per planet.

## 5. μ from the existing retrievals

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

## 6. Constraining the background gas in Patchwork II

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

## 7. Running it

On Fir, after the scripts are pushed (CPU is enough for the fingerprints;
one ~0.5 s forward model each, ~8 mechanisms × 41 grid points × 23
planets):

```bash
cd ~/scratch && sbatch --account=def-ncowan --time=03:00:00 --cpus-per-task=4 --mem=32G \
    --job-name=platon_fingerprints --output=%x_%j.out \
    --wrap "~/bin/platon-python ~/aster/maiea/scripts/platon/muting_fingerprints.py --all"
```

New retrieval waves, one wave at a time (the submitter refuses a planet
with a live job, so a second wave waits for the first). `SUFFIX` tells the
submitter's skip check which output directory the wave writes:

```bash
MODES=clr bash ~/aster/maiea/scripts/platon/submit_platon_survey.sh --submit
```

```bash
MODES=eq EXTRA="--clouds patchy" SUFFIX=_patchy bash ~/aster/maiea/scripts/platon/submit_platon_survey.sh --submit
```

```bash
MODES=eq EXTRA="--clouds mie --mie-species Na2S" SUFFIX=_mieNa2S bash ~/aster/maiea/scripts/platon/submit_platon_survey.sh --submit
```

```bash
MODES=free EXTRA="--filler N2" SUFFIX=_bgN2 bash ~/aster/maiea/scripts/platon/submit_platon_survey.sh --submit
```

On the Mac, after copying `~/scratch/platon` back as one tarball:

```bash
python scripts/platon/muting_diagnosis.py <platon root> -o <platon root>/muting --fingerprints <platon root>/fingerprints
```

```bash
python scripts/platon/plot_muting.py <platon root>/muting --fingerprints <platon root>/fingerprints
```

## 8. Caveats

- The condensate reach is generous to clouds:
  - the shallowest base over the T–P bracket;
  - the best K_zz;
  - an AM01 profile with no nucleation barrier. Gao & Benneke (2018)
    find ZnS needs KCl to nucleate on, and KCl itself needs ≥ 1000×
    solar with K_zz ≥ 10¹⁰ in their microphysical model.

  "Plausible" here is an upper bound on how easy clouds are.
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
- Brande et al. 2024, ApJL 961, L23
- Constantinou et al. 2025, arXiv:2511.13830
- Fortney 2005, MNRAS 364, 649
- Gao & Benneke 2018, ApJ 863, 165
- Guillot 2010, A&A 520, A27
- Holmberg & Madhusudhan 2024 (TOI-270 d)
- Jaziri, Drant & Turbet 2026, arXiv:2611.32950
- Kitzmann & Heng 2018, MNRAS 475, 94 (LX-MIE)
- Kreidberg et al. 2014, Nature 505, 69
- Lecavelier des Etangs et al. 2008, A&A 481, L83
- Line & Parmentier 2016, ApJ 820, 78
- Morley et al. 2012, ApJ 756, 172
- Morley et al. 2013, ApJ 775, 33 (arXiv:1305.4124)
- Moses et al. 2013, ApJ 777, 34
- Ohno et al. 2024, arXiv:2410.10186 (GJ 1214 b)
- Pagés Navarrete 2026, arXiv:2609.34635
- Rogers et al. 2026, arXiv:2601.14254
- Rosner 2000, *Transport Processes in Chemically Reacting Flow Systems*
- Zhang et al. 2024, arXiv:2410.22398 (PLATON 6, CLR priors)
