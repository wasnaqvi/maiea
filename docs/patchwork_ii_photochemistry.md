# Patchwork II: equilibrium vs photochemistry

The question: does any Patchwork G395H spectrum need disequilibrium
chemistry, meaning vertical mixing that quenches CH4/CO/CO2/NH3 or UV
photochemistry that makes SO2, OCS, CS2 or HCN? And, the other way
round, which metallicities does the absence of those products rule out?
The approach follows the HAT-P-11 b analysis of Alderson, Fairman et al.
(2026, arXiv:2612.27513, their Fig. 8). They compared a grid of
equilibrium models with KINETICS photochemical models on the same
pressure–temperature profiles, and found that equilibrium is preferred.
Sulfur photochemistry is excluded above ~10× solar there, because SO2 at
4.05 µm is not seen. We do the same for every Patchwork planet, with the
open Photochem code and PLATON's opacities.

## 1. What the literature says for sub-Neptunes

- **SO2 is the photochemical tracer G395H sees, and it tracks
  metallicity.**
  - SO2 forms at high altitude from H2S photolysis products, so it needs
    UV and an oxidised (metal-rich) envelope.
  - Crossfield et al. (2025, arXiv:2509.14318) map its detectability
    over metallicity and irradiation (the "SO2 shoreline") for gas
    giants. They find it rises steeply up to ~30× solar, depends weakly
    on K_zz, and depends strongly on temperature and C/O.
  - The HD 106315 c MIRI study (JWST-SUPER I, arXiv:2609.09893) finds
    the shoreline is not universal. It moves with the host's spectral
    type and with the pressures the data probe, and SO2 can rise again
    below T_eq ≈ 500 K.
- **Sub-Neptune detections and limits.**
  - GJ 3470 b: SO2 detected, ~100× solar (Beatty et al. 2024,
    arXiv:2406.04450).
  - WASP-107 b (warm Neptune): SO2 photochemical. CH4 is depleted
    ~1000× below equilibrium, which needs strong mixing and a hot
    interior:
    - Sing et al. (2024): K_zz = 10^11.6 cm² s⁻¹, T_int = 460 ± 40 K.
    - Welbanks et al. (2024): K_zz = 10^8.4–9.0, T_int > 345 K.
  - HAT-P-11 b (exo-Neptune, G395H): no SO2. Equilibrium is preferred
    by ΔBIC > 10 in most cases, and ≲ 10× solar cannot be told apart
    (Alderson et al. 2026).
  - GJ 1214 b:
    - Schlawin et al. (2024): tentative CO2 and CH4 above thick aerosols.
    - Ohno et al. (2025): [M/H] ~ 3.5 with photochemical haze; the haze
      production rate changes the inferred C/O.
    - Transit + eclipse models predict photochemical OCS
      (arXiv:2410.09981).
  - TOI-270 d: CH4, CO2, H2O and tentative CS2, a photochemical product
    (Benneke et al. 2024; Holmberg & Madhusudhan 2024). Competing sulfur
    and carbon chemistry was inferred by arXiv:2504.13039.
  - K2-18 b: a gas-rich mini-Neptune with photochemistry reproduces the
    CH4 and CO2 without a biosphere (Wogan et al. 2024,
    arXiv:2401.11082). The results are sensitive to the stellar UV, the
    cross sections and the metallicity (arXiv:2410.07313).
- **Surface diagnostics.** Depleted NH3, with HCN or N2 as the product
  depending on UV, marks a shallow surface (< 10 bar) in temperate
  sub-Neptunes (Tsai et al. 2021, arXiv:2111.06429; Yu et al. 2021;
  water condensation, arXiv:2407.09009). Our grid has no surface, so
  NH3 here measures quenching only.
- **Interior and mixing.** Sub-Neptune photochemical recycling depends on
  T_int and K_zz together, and most grids fix both (arXiv:2601.18769).
  We grid over both.

## 2. Method

`scripts/platon/photochem_grid.py` (Photochem 0.9.3, Wogan et al. 2025,
arXiv:2509.25578) runs a 1D thermochemical–photochemical kinetics model
with vertical transport to steady state. It saves the chemical-
equilibrium abundances on the same profile alongside.

| ingredient | choice | why |
|---|---|---|
| network | Photochem H/He/N/O/C/S (zahnle_earth), reaction particles removed, H2O condensation kept | the Photochem gas-giant set-up; S is needed for SO2/OCS/CS2/H2S |
| temperature | Guillot (2010) global average (γ = 0.4, κ_IR = 0.01 cm² g⁻¹ to 1 bar, ∝ P below) + dry adiabat (∇ = 2/7) where steeper | T_int moves the radiative–convective boundary and the quench temperature, and leaves the 1 mbar photosphere alone |
| mixing | constant K_zz = 10^7, 10^9, 10^11 cm² s⁻¹ | spans Welbanks to Sing for WASP-107 b |
| interior | T_int = 100, 300 K | old vs young or tidally heated |
| metallicity | 1, 10, 30, 100, 300, 1000× solar, C/O solar | PLATON's eq logZ range; C/O is unconstrained by G395H |
| stellar UV | MUSCLES: the host itself for GJ 1214, L 98-59, GJ 357 (= L 678-39); else the MUSCLES star nearest in T_eff; scaled to the planet's T_eq | UV drives the photochemistry, so the proxy is a caveat (§4) |
| geometry | zenith angle 83°, no diurnal factor | Tsai et al. (2023) |
| depth | climate grid to 10³ bar, retried at 10⁴ then 10⁵ bar | Photochem puts its lower boundary 5× below the deepest quench level, which sits at hundreds of bar for cold planets with weak mixing (K2-18 b, GJ 1214 b at K_zz ≤ 10⁹) |
| decomposition | UV off (photon flux × 10⁻¹²) at K_zz = 10^9 | separates quenching from photolysis |

That is 48 models per planet (36 + 12 UV-off).

`scripts/platon/photochem_spectra.py` computes PLATON transit depths on
the planet's own channels from each model's abundance profiles, for both
the steady state ("diseq") and the equilibrium abundances ("eq"). Each
spectrum is fitted to the data:

- R_p free (bounded scalar fit);
- the NRS2 offset free (analytic);
- an opaque grey deck from {none, 1, 10⁻¹, …, 10⁻⁵ bar};
- the data errors plus, in quadrature, the median error_excess of the
  planet's PLATON equilibrium retrieval. The retrievals showed the
  reduced errors are underestimated (χ²_red 1.5–2.9), and without this
  every ΔBIC would be inflated.

BIC = χ² + k ln n, with k = 4 for equilibrium (R_p, offset, log Z, T_int)
and 5 for photochemistry (+ K_zz); a deck adds 1, as in Alderson et al.
ΔBIC = BIC(photochem) − BIC(eq): below −6 favours photochemistry, above
+6 equilibrium. Only models that reached steady state within the 30-min
cap count as photochemistry; their equilibrium abundances do not depend
on convergence and all count. `plot_photochem.py` recomputes the
comparison under this rule, so older `fits.json` files need no rerun.
When equilibrium and photochemistry fit equally well, ΔBIC ≈ +ln n
(≈ +3.9 for 50 channels), the penalty for K_zz alone.
For each photochemical model it also reports the SO2 band
(depth with minus without SO2 opacity): its peak in ppm and its S/N on
the planet's channels. In a clear atmosphere this S/N is the most SO2
photochemistry could show on that planet: an SO2 shoreline in units of
each spectrum's own noise.

Outputs per planet, under `~/scratch/photochem/<slug>/`:
- `Z*.npz`: the profiles;
- `grid.json`: the grid and the stellar proxy;
- `fits.json`: χ² per deck, BIC, the family comparison (overall, clear
  only, per metallicity, UV on vs off) and the SO2 band;
- `spectra.npz`: the best-fit spectra on the channels and at R = 300.

`scripts/platon/plot_photochem.py` (Mac) writes:
- one Fig. 8-style page per planet: 1×, 30× and 300× solar, with the
  spectra on the left and the carbon/nitrogen and sulfur/water VMR
  profiles on the right (dotted equilibrium, solid photochemistry);
- the population figure: (a) ΔBIC per planet; (b) the clear-atmosphere
  SO2 S/N at 10×, 100× and 1000× solar;
- `photochem_survey_table.{csv,md}`.

## 3. Running it

One-time, on a Fir login node (builds the Apptainer image, installs
`~/bin/photochem-python`, downloads the MUSCLES spectra):

```bash
bash ~/aster/maiea/scripts/platon/setup_photochem_fir.sh
```

The grid (CPU array, one task per planet) and the spectra (one H100,
after the array):

```bash
bash ~/aster/maiea/scripts/platon/submit_photochem.sh --submit
```

Cost, from the 2026-12-19 pilot (GJ 1214 b, K2-18 b):
- one kinetics model takes 25–190 s, and up to ~900 s for cold K2-18 b
  with UV; models are capped at 30 min each;
- RSS is ~0.4 GB per worker, so a 16-CPU task with 16 GB holds a planet's
  48 models;
- the PLATON fits take ~1 s per model on an H100 after the first JIT
  compile.

Models still short of steady state at the cap are saved with
`converged = False` and left out of the photochemistry family. To rerun
only those, with a longer cap:

```bash
cd ~/scratch && SLUGS=TOI_451_c,HIP_9618_b EXTRA="--redo-unconverged --max-seconds 14400" \
    sbatch --export=ALL --array=0-1 --cpus-per-task=10 --time=05:00:00 \
    ~/aster/maiea/scripts/platon/photochem_grid.sbatch
```

A rerun updates `grid.json`; it does not replace it. Then rerun
`photochem_spectra.sbatch` for the same planets. It refits a planet whose
models are newer than its `fits.json`.

Copy back as one tarball and plot on the Mac:

```bash
cd ~/scratch && tar czf photochem.tar.gz photochem --exclude=photochem/stellar_fallback
```

```bash
python scripts/platon/plot_photochem.py <copy of photochem> --png-to /tmp/preview
```

## 4. Caveats

- **Not self-consistent.** The profile is parametric (Guillot plus an
  adiabat), not radiative–convective equilibrium with the chemistry, and
  it ignores the extra heating of a metal-rich atmosphere. Alderson et
  al. used PICASO climate profiles. Quench pressures, and hence CH4 and
  NH3, carry this uncertainty. The T_int axis brackets it but does not
  remove it.
- **Stellar UV.** Most hosts are proxies chosen by T_eff, and the UV of
  M dwarfs at fixed T_eff varies by an order of magnitude with activity.
  TOI-451 is young (~120 Myr) and is more active than its proxy. Stellar
  UV mainly moves the photochemical products (SO2, OCS, CS2, HCN), not
  the quenched species.
- **Clouds and hazes.** The deck is a post-processed grey deck, as in
  Alderson et al. No haze is produced from the photochemistry. A haze
  would mute the 3.3 µm CH4 band and the blue end first.
- **Compare within the grid.** Photochem's solar reference and
  condensation differ from PLATON's equilibrium tables. So the ΔBIC
  compares Photochem-eq with Photochem-diseq; it does not compare the
  grid with the PLATON retrievals.
- **A grid, not a retrieval.** ΔBIC is between the best members of two
  families on a coarse grid. A |ΔBIC| near 6 should be read as "not
  distinguished".
- **One opacity for every metallicity.** κ_IR = 0.01 cm²/g (rising with
  pressure below 1 bar) at every log Z, so 100–1000× solar profiles are
  too cool at depth. That κ ∝ P law is itself a choice: with a constant κ
  the T_int = 300 K profile of TOI-270 d is 1561 K at 100 bar instead of
  2008 K.
- **TOI-270 d, checked 2026-12-19.** The −12.2 (clear) preference is not
  a numerical error: the grid's equilibrium χ² (56.0 with a deck) matches
  the PLATON equilibrium retrieval (57.0). But it is fragile and partly
  unphysical:
  - In the 100× solar pair, one channel (4.29 µm, a 3.2σ point under
    equilibrium) gives 7.7 of the Δχ² = 10.2.
  - The winning model (T_int 300 K, K_zz 1e9) quenches CH4/CO/CO2 at
    1140–1300 K, 12–22 bar. Glein et al. (2025, arXiv:2504.09752) infer
    that the observed CO2/CH4 froze out at ~900–1100 K. So the model
    carries 3.5% CO, which the published spectra do not show.
  - Its χ² (47.3) equals the free retrieval's (47.2): it is the same
    weak CO2 hint (ln B 1.2), not new evidence.
  - UV off changes nothing: this is quenching, not photolysis.
  - T_int 100 and 300 K lie inside the 60–450 K range of self-consistent
    sub-Neptune grids (Kumar et al. 2026, arXiv:2601.18769).
