# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

ASTER (Agentic Science Toolkit for Exoplanet Research) is a refactored agentic system for exoplanet atmospheric research. The system uses the `orchestral-ai` package to provide AI agents with tools for downloading exoplanet data, reducing raw JWST time-series observations, fitting transit light curves, running forward models, and performing atmospheric retrievals.

Two largely independent halves:

- **Atmospheric modeling** — TauREx forward models and retrievals, driven from an observed spectrum.
- **Data reduction** — the *Patchwork* pipeline: raw JWST NIRSpec/G395H uncals to a transmission spectrum, via exoTEDRF (Stages 1-3) and juliet (Stages 5-6). See [JWST Data Reduction](#jwst-data-reduction--patchwork-aster_toolkitdata_reduction). This half runs on DRAC's **Fir** cluster, where the data and the pinned environments live.

## Skills System

ASTER includes specialized skill files in `workspace/skills/` that contain detailed knowledge about specific tasks:

- **taurex_setup.md**: TauREx configuration, line list downloads, path setup, and troubleshooting
- **corner_plots.md**: How to create publication-quality corner plots from retrieval results
- **retrieval_best_practices.md**: Parameter bounds guidance, optimizer selection, and retrieval strategies for different use cases

**Important**: These skill files are NOT loaded into the system prompt. When you need information about these topics, use the ReadFileTool to read the relevant skill file from `workspace/skills/`.

## Environment Setup

The environment differs by machine — check which one you are on before
activating:

**On DRAC Fir** (and anywhere the repo ships with `aster-env/`), a
virtualenv at `aster-env/`:

```bash
source aster-env/bin/activate
pip install -r requirements.txt
```

**On the local Mac**, a conda environment named `exo` (there is no
`aster-env/` directory here):

```bash
conda activate exo
```

Both provide `orchestral-ai`; note the numpy versions differ (Fir's
aster-env is python 3.13, the Mac's `exo` is python 3.14 / numpy 2.x),
so anything numerically sensitive should be checked on both.

Key dependencies:
- `orchestral-ai` - Agent framework
- `taurex` - Atmospheric modeling engine
- `astropy`, `pandas`, `numpy` - Data handling
- `corner-2.2.3` - Posterior visualization

## Running the Application

```bash
# Start the ASTER web UI server
python run_aster.py
```

This starts a web server on `localhost:8000` with an agent that has access to TauREx modeling tools.

**ASTER's GUI additions** (`aster_toolkit/gui.py`, installed by `run_aster.py`; the orchestral package itself is never modified): orchestral's page is re-served with `aster_toolkit/gui_static/aster_alert.{js,css}` injected first in `<head>`, so the script can wrap `WebSocket` before app.js connects. It only reads messages: an `asteralert(...)` tool panel whose response says `working...` shows the ASTER Alert card (telescope mascot sweeping), and the tool's first output line (`ASTER Alert · ...`) becomes the card's headline when it finishes. Keep that headline convention in every AsterAlert output. Also added: `GET /api/aster-alert/subscriptions` (the card's reminder bell) and the release-day email notifier thread, which sends subscribed emails whose date has arrived (`ASTER_ALERT_CHECK_SECONDS`, default 3600; 0 disables). Preview the card from the browser console with `AsterAlertFX.demo()`.

## Architecture

### Agent System

The agent system is built on `orchestral-ai` and configured in [run_aster.py](run_aster.py):
- Uses Claude or GPT as the LLM backend (configured via environment variables in `.env`)
- Provides a persistent command execution environment in the `workspace/` directory
- Includes safety hooks (`DangerousCommandHook`) to prevent destructive operations

### Tool Organization

Tools are organized in the `aster_toolkit/` package with clear separation of concerns:

**TauREx Tools** (`aster_toolkit/taurex/`):
- `forward_model.py` - `RunTaurexModelTool` for generating synthetic transmission spectra
- `retrieval.py` - `SimulateTaurexRetrieval` for atmospheric parameter fitting
- `set_paths.py` - `SetTaurexPaths` for configuring opacity/CIA data paths

**Data Acquisition** (`aster_toolkit/data_acquisition/`):
- `exoarchive.py` - `QueryExoplanetArchive` (one planet's parameters via `planet_name`, or a planet list via ADQL `conditions`) and `DownloadDataset` (reduced Firefly spectra)
- `mast.py` - `SearchMastJwstObservations` (the one tool for observation questions, counts included: cone or population search, MAST queried first; `population_preset` / `archive_conditions` join the observations to archive planets by position, `obs_types` keeps transit / eclipse / phase_curve rows classified per planet from its ephemeris, `group_by` / `distinct_fields` count in the same call, `rows_path` regroups a saved CSV without querying MAST; by default (`check_raw`) every result observation is checked for raw UNCAL science files with one batched `Mast.Caom.Products` request per 50 obsids (skipped above 1000) — rows get `raw_data` public / exclusive_access / partly_public / none, `raw_files`, `raw_public_files`, `release_date`, and the output counts observations and planets with public raw data; `calib_levels` should be left unset, since raw files live under level 2/3 observations; grating `filters` OR within a kind and AND a filter-wheel token with a disperser, so `['F290LP', 'G395H']` excludes G395M; unknown `group_by` columns fail before any query, and `event` is read as `obs_type`; population mode writes its full rows CSV), `DownloadMastJwstProducts` (list or download product files for a query — `planet_name` and/or `proposal_id`, narrowed by `instruments`, grating `filters` and `visits` (exoTEDRF `visit_nos`, numbered over sorted visit prefixes) — or `obsids`, or a `rows_path` CSV; `list_only=True` to preview; supersedes exoTEDRF's `download_observations`, which is not imported because exoTEDRF lives in its own pinned env), `GetJwstProgramInfo`; plus `archive_tap_query()` (used by the reduction tools for ephemerides)
- `alert.py` - **ASTER Alert**: an email on the day a JWST observation goes public, and only when the user asks for it in the GUI. The `AsterAlert` tool: `lookup` — when does `target` go public, any MAST-resolvable name such as `HD-12572b` (one MAST query; every executed observation carries `t_obs_release`); `subscribe` — store that release date and the user's address in `workspace/mast/alert/subscriptions.json`; `unsubscribe` / `subscriptions` / `test_email`; and `watchlist` — on request, what was released in the last `days_back` / goes public in the next `days_ahead` for the sub-Neptune preset or `planets`, ✦ marking a planet's first public JWST time-series data. Delivery is the stored date and nothing else: `deliver_due_subscriptions` emails each pending subscription whose `t_obs_release` has passed and marks it sent. It does not query MAST, so a release date MAST moves after subscribing is not followed, and an observation with no release date cannot be subscribed to. The GUI's notifier thread runs that pass at start-up and every `ASTER_ALERT_CHECK_SECONDS`; `python -m aster_toolkit.data_acquisition.alert --base-dir .` runs it once without the GUI. SMTP comes from `ASTER_ALERT_SMTP_HOST/_PORT/_USER/_PASSWORD/_FROM` and `_TLS` (`starttls` default, `ssl` on port 465, `none` for a local relay); `ASTER_ALERT_EMAIL_TO` is the default address. There is deliberately no scheduled job, population digest, `check` action or GitHub workflow: ASTER Alert never runs or emails on its own. Only *executed* observations are in CAOM — planned visits are not covered. The archive's TAP service refuses `CONTAINS(POINT, CIRCLE)` with HTTP 403, so positional planet lookups use an RA/Dec box (`planets_near`). `ASTER_ARCHIVE_TAP_URL` is a test-only override, like `ASTER_MAST_BASE_URL`.

ASTER exposes 24 tools with one tool per task — when adding a capability, extend the tool that owns the task (a mode or flag) rather than adding an overlapping tool. `tests/scripts/test_tool_consolidation.py` pins the registry.

**Data Reduction** (`aster_toolkit/data_reduction/`) — the Patchwork pipeline:
- `discover.py` - `DiscoverPatchworkVisits`: index a raw tree, identify planets, write target summaries
- `exotedrf.py` - `ReduceNirspecG395hTso` (always prints the uncal segment inventory first; `inspect_only=True` for just the inventory), `VerifyPatchworkEnvironment` (exoTEDRF environment check + optional contamination backends), `MakeUncalTestSubset` (Stages 1-3)
- `lightcurves.py` - `DetectTiltEvents` (Stage 4; pure numpy/astropy)
- `juliet.py` - `FitNirspecG395hWhiteLight`, `FitNirspecG395hTransmissionSpectrum`, `CombineNirspecG395hVisits` (Stages 5-6)
- `contamination.py` - `DetectLightCurveAnomalies` (Stage 5.5), `ModelStellarContamination` (Stage 6.5)
- `survey.py` - `RunPatchworkTarget` (end-to-end driver), `GenerateFirJobs` (Fir sbatch scripts: `job="patchwork"` or `job="optimizer"`)
- `optimize.py` - `OptimizeNirspecG395hReduction`, `SummarizeG395hOptimization`

### TauREx Path Configuration

TauREx requires opacity cross-sections and CIA (collision-induced absorption) files:

1. **Download line lists** (first time setup):
   ```bash
   python download_linelists.py
   ```
   This downloads molecular cross-sections (H2O, CO2, NH3, CH4, CO) to `workspace/linelists/xsec/` and CIA files (H2-H2, H2-He) to `workspace/linelists/cia/`

2. **Set paths before running models**:
   The agent must call `SetTaurexPaths` with absolute paths. The agent should:
   - First run `pwd` to get the current working directory
   - Then construct the full absolute paths to `linelists/xsec/` and `linelists/cia/`
   - Never hardcode or guess paths (e.g., `/app/linelists` is wrong)

   Example:
   ```python
   # If pwd returns /Users/username/project/workspace
   SetTaurexPaths(
       opacity_path='/Users/username/project/workspace/linelists/xsec',
       cia_path='/Users/username/project/workspace/linelists/cia'
   )
   ```

### Forward Modeling

`RunTaurexModelTool` generates synthetic transmission spectra given planet/star parameters:

Key parameters:
- Physical: `planet_radius` (RJup), `planet_mass` (MJup), `star_radius` (Rsun)
- Orbital: `orbital_period` (days), `semi_major_axis` (AU)
- Atmospheric: `planet_temp` (K), `atm_min_pressure`/`atm_max_pressure` (Pa, like the rest of TauREx)
- Star: `star_temp` (K, blackbody; default 5000)
- Chemistry: `molecular_abundances` (optional dict, e.g., `{'H2O': 0.02, 'CH4': 0.001}`)
- Output: `filename` (saves as `{filename}_spectrum.png`)

The tool uses:
- Isothermal temperature profile
- TaurexChemistry with H2/He background (ratio 0.17)
- Default molecular abundances (if not specified): H2O (0.02), CH4 (0.001), CO2 (0.0001), CO (0.001), NH3 (0.0001)
- Custom abundances can be specified via `molecular_abundances` parameter
- Absorption, Rayleigh, and CIA contributions

Output files in `workspace/`:
- `{filename}_spectrum.png` - Plot
- `fm_wavelength.npy`, `fm_spectrum.npy` - Raw data

**Important**: The forward model outputs spectra at full line-list resolution (~100k points). For visualization purposes, these should be binned to observational resolution. Unbinned spectra are too noisy to display meaningfully. Use numpy to bin wavelength and spectrum arrays before custom plotting.

### Atmospheric Retrieval

`SimulateTaurexRetrieval` fits atmospheric parameters to observed spectra using nested sampling.

**Retrieval Modes**:
- `"reduced"` (default) - Fits mixing ratios of 5 predefined molecules (H2O, CH4, CO2, CO, NH3)
- `"equilibrium"` - Fits metallicity and C/O ratio using ACE thermochemical equilibrium
- `"full"` - Fits custom list of molecules specified by user

**Key Parameters**:
- `observation_path` - **REQUIRED**. Path to 3-4 column spectrum file (wavelength μm, depth, error, [bin width]). Use exact path from DownloadDataset output or user-provided file.
- `fit_params` - Parameters to fit (minimum: `['planet_radius', 'T']` + chemistry params). Can be passed as a list or string representation.
- `bounds` - Dict of `{param: [low, high]}` bounds. Can be passed as a dict or string representation. **Optional** - if not provided, reasonable defaults are auto-generated.
- `optimizer` - `"nestle"` (recommended, always works) or `"multinest"` (faster but requires difficult installation)

**Important Notes**:
- Pressure units in TauREx are **Pascals**, not bars (default range: 1e-3 to 1e5 Pa)
- Molecular abundance bounds should be `[1e-9, 1e-2]`
- Standard `nlayers=100` (only change if user requests)
- **String parameters**: `fit_params`, `bounds`, and `molecular_abundances` accept both native Python objects and string representations (e.g., `"['H2O', 'CH4']"` or `['H2O', 'CH4']`). The tool will parse strings automatically.
- **Auto-generated bounds**: If `bounds` is not provided, the tool generates sensible defaults: planet_radius [0.5, 2.5] RJup, T [500, 3000] K, molecules [1e-9, 1e-2], metallicity [0.1, 10.0], c_o_ratio [0.1, 2.0]

**Outputs** (saved to `output_path` with `output_basename` prefix):
- `*_fit.png` - Observed vs best-fit comparison
- `*_corner.png` - Posterior distributions
- `*_samples.npy`, `*_weights.npy` - Full posterior samples
- `*_wavelength.npy`, `*_spectrum.npy` - Best-fit spectrum

### Data Acquisition

The `exoarchive.py` module provides access to NASA Exoplanet Archive data:

**Tools**:
- `QueryExoplanetArchive` - TAP queries against pscomppars / ps
  - One planet: `planet_name` (+ optional `columns`, default radius/mass/Teq)
  - A planet list: `conditions` (ADQL WHERE list) + `columns`, `distinct`, `limit`
  - `table`: "pscomppars" (default) or "ps" only

- `DownloadDataset` - Download and process spectra from NASA archive
  - **Three input methods** (provide only ONE):
    1. `wgets_file_path` - Path to file containing wget commands (user created)
    2. `wget_text` - Raw wget commands pasted directly into chat
    3. `wget_url` - URL to Firefly wget page (tool scrapes commands automatically) ⭐ EASIEST
  - Parameters: `output_dir` (default: "spectra")
  - **File organization**:
    - Working files: `workspace/download_dataset_tool/query{NNN}/` (for debugging)
    - Final spectra: `workspace/spectra/PLANET_NAME_3/DATASET_ID/spectrum.dat`
    - Each download gets unique query ID (query001, query002, etc.)
    - **Tool output shows full spectrum file paths** for use in retrievals
  - Firefly interface: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/atmospheres/nph-firefly

**Key Functions** (for advanced use):
- `get_exoplanet_params_tap()` - Direct TAP query function
- `process_wgets_file()` - Download IPAC tables from URLs
- `process_downloads()` - Convert raw data to spectrum.dat format

## JWST Data Reduction — Patchwork (`aster_toolkit/data_reduction/`)

Uniform reduction of JWST NIRSpec/G395H BOTS time-series (raw uncals →
transmission spectrum) for the Patchwork sub-Neptune survey. Chain:

```
uncals → inspect → exoTEDRF Stages 1-3 → Stage 4 lightcurves
      → juliet white fit → Stage 5.5 occulted-spot scan → masked refit + channels
      → visit combination → Stage 6.5 unocculted-spot check
```

### Module map

- **`discover.py`** — indexes a raw tree by **FITS headers only**;
  directory names are untrustworthy (obsid-only folders, concatenated
  multi-target names, duplicates). Filters to the survey definition
  (G395H / F290LP / SUB2048 / NRS_BRIGHTOBJ), so target-acquisition
  exposures and other gratings drop out on their own. Identifies each
  visit's planet by archive cone search at the header pointing **plus a
  transit-window overlap test** — a host may have several planets, and
  the planet name drives the ephemeris, so a guess yields a confidently
  wrong depth. Writes per-planet target summaries with cached archive priors.
- **`exotedrf.py`** — Stages 1-3 as a subprocess. Frozen
  `PATCHWORK_G395H_CONFIG`, environment check, CRDS pinning,
  per-visit baseline window.
- **`lightcurves.py`** — Stage 4, pure numpy/astropy (runs in the main
  ASTER env): MJD→BJD on load, out-of-transit normalization, constant-R
  binning, trace diagnostics, PCA regressors, red-noise beta, the
  transit-in-window guard, and tilt-event detection from the PSF
  diagnostics (see [Tilt events](#tilt-events--detect-in-the-psf-correct-with-a-heaviside)).
- **`juliet.py`** — Stages 5-6: white-light then per-channel fits with
  the orbit frozen to the white posterior; ExoTiC-LD priors; visit
  combination; NRS1-NRS2 offset; the same-band depth check.
- **`contamination.py`** — Stages 5.5 and 6.5, the two stellar
  contamination problems (pure numpy; `emcee` for the retrieval). See
  [Stellar contamination](#stellar-contamination--stages-55-and-65).
- **`survey.py`** — target-summary-driven driver (`inspect → reduce → fit →
  combine → contamination`), restartable by step, plus the Fir sbatch
  generator. `fit` is compound: white pass 1 → Stage 5.5 scan → masked
  white refit → channels.
- **`optimize.py`** — wraps the exoTEDRF coordinate-descent optimizer as
  a frozen, replayable rule generator (SHA-256 `config_hash` per run).
- **`soss.py`** — Patchwork II (G395H + NIRISS/SOSS): the DRAFT frozen
  SOSS config (`PATCHWORK_SOSS_CONFIG`, v0.x, so no survey products yet),
  order 1 only for every target, and the per-subarray background model
  (SUBSTRIP256 / SUBSTRIP96). Its docstring lists the open items before 1.0.
  Not wired into `run_reduction` or discovery yet.

### exoTEDRF environment — the hard constraints

**Two Python versions, unavoidable.** `orchestral` needs 3.12+; exoTEDRF
pins `numpy<2` / `jwst==1.17.1` and lives on 3.11. They cannot be merged,
so Stages 1-3 run as a **subprocess** in the pinned environment.

**`ASTER_EXOTEDRF_PYTHON` must point at a WRAPPER, not an interpreter.**
On DRAC, calling `<venv>/bin/python` by path leaves site-packages off
`sys.path` on a compute node — virtualenvs must be *activated*. Use
`scripts/patchwork/exotedrf-python`, which module-loads its own
python/opencv, activates the venv, prepends the exoTEDRF checkout, and execs.

**`ASTER_EXOTEDRF_REPO` selects which stage code runs.** When set it is
prepended to `PYTHONPATH` for every exoTEDRF subprocess, so a source
checkout overrides the installed release. Patchwork runs the **`optimizer`
branch**: reductions and optimizer sweeps must execute the *same* stage
code or tuned parameters do not transfer. Unset → installed release.
The tree actually used is recorded as `exotedrf.path` in every reduction
summary — it must match across all targets.

Required environment on Fir:

```bash
export PYTHONPATH=~/aster/maiea${PYTHONPATH:+:$PYTHONPATH}
export ASTER_EXOTEDRF_PYTHON=~/bin/exotedrf-python
export ASTER_EXOTEDRF_REPO=~/exoTEDRF          # optimizer branch
export CRDS_PATH=~/scratch/crds_cache
export CRDS_SERVER_URL=https://jwst-crds.stsci.edu
export CRDS_CONTEXT=jwst_1322.pmap             # pinned; part of the survey definition
export ASTER_EXOTIC_LD_DATA=~/scratch/exotic_ld_data
```

**A cleared `PYTHONPATH=` is for pip installs ONLY, never at runtime** —
at runtime it is how the `opencv` module delivers `cv2`, which
`stcal.jump` imports at module level (so JumpStep cannot run without it).

### Environment check — before committing any compute

```bash
python -c "from aster_toolkit.data_reduction.exotedrf import *; \
           print(format_environment_report(verify_exotedrf_environment()))"
```

Must print **READY** *and* name the intended source tree. Eight checks,
each traceable to a real failed job: `numpy<2`, pandas,
`jwst.__version_commit__`, `crds.jwst.locate`, `cv2`, stages 1-3,
`run_DMS.py`, BadPixStep resume guard. Also exposed as the
`VerifyPatchworkEnvironment` tool, and wired into `run_reduction` so it
raises before any compute.

### Environment patches

`scripts/patchwork/patch_exotedrf_env.py` applies import/resume fixes —
**none touch numerics**. Re-run after ANY `pip install` touching jwst /
stdatamodels / exotedrf, and after any `git pull` of the exoTEDRF
checkout: pip silently reverts patched files. Patch the tree that will
actually run — with `ASTER_EXOTEDRF_REPO` set, invoke it with
`PYTHONPATH=$ASTER_EXOTEDRF_REPO` so it targets the checkout rather than
site-packages.

Non-standard items, recorded so a stock reproduction knows why they
existed: numpy pinned 1.26.4; crds pinned 12.1.11; a
`stdatamodels.exceptions` shim; `__version_commit__ = ""` appended to
`jwst/__init__.py`; the BadPixStep resume guard; `PCAReconstructStep`
skipped (diagnostic-only, crashes with sklearn ≥1.3); OpenCV from the
`opencv/4.12.0` **module**, never pip (Alliance ships a deliberately
failing dummy wheel).

### Frozen versions

Changing any of these changes the survey definition. Bump the version,
and never mix old and new products in one analysis.

| constant | value | module |
|---|---|---|
| `PATCHWORK_CONFIG_VERSION` | 1.1 | `exotedrf.py` |
| `PATCHWORK_STAGE4_VERSION` | 1.3 | `lightcurves.py` |
| `PATCHWORK_FIT_VERSION` | 1.7 | `juliet.py` |
| `PATCHWORK_CONTAM_VERSION` | 1.1 | `contamination.py` |
| `PATCHWORK_OPTIMIZER_VERSION` | 1.0 | `optimize.py` |
| `PATCHWORK_SOSS_CONFIG_VERSION` | 0.1 (draft, Patchwork II) | `soss.py` |
| `DEFAULT_RESOLUTION` | 100 | `lightcurves.py` |
| `CRDS_CONTEXT` | `jwst_1322.pmap` | `exotedrf.py` |

Fit v1.2 added COMPASS-style relative-pixel-flux PCA regressors (Ahrer et
al. 2025, arXiv:2511.18196); a fit that could not build them is stamped
`-nopca`. Fit **v1.3** adds two things, both from the 2026-08-03 referee
feedback: the Stage 5.5 occulted-spot scan (confirmed crossings masked,
lightcurve refit) and the rewritten tilt handling below. A fit where the
spot scan did not run is stamped `-noscan`. The stamps compose, so
`1.3-nopca-noscan` is possible and is **not** a survey fit. "Scan ran and
found nothing" and "scan never ran" are different states — do not treat
an unstamped and a `-noscan` fit as equivalent.

Fit **v1.4** turned the Stage 5.5 steps into fitted erf-ramp regressors
(break time and width fitted, not taken from the flagged span's centre)
and modelled occulted crossings as Gaussians instead of masking them.
Fit **v1.5** changed one number-producing thing: per-channel limb
darkening is fixed to ExoTiC-LD when the white-fit impact parameter
exceeds `LD_FIX_IMPACT_PARAM = 0.80`. Near grazing, a free limb
darkening trades against depth (L 98-59 d moved 5%, with errors 2.5x
larger). Below 0.80, v1.5 runs the v1.4 code path, so v1.4 fits there were
**restamped, not refit** (2026-10-20, 13 targets; the restamp script
was removed once v1.6 made every target a refit). A restamped fit carries a `fit_restamps` record
in its summary and `v1.5 (restamped from v1.4)` in its CSV/DAT headers,
and it counts as a survey fit. A v1.4 fit with b > 0.80 was not uniform
and had to be refit.

Fit **v1.6** (2026-10-20) changes the model, so **every target is refit**
— nothing restamps to 1.6.
Two changes:
- **Joint NRS1+NRS2 white light** (`fit_white_lightcurve_joint`): one
  juliet fit per visit with P, t0, a/Rs, b shared (`JOINT_SHARED_PARAMS`)
  and depth `p_p1_NRS1`/`p_p1_NRS2`, limb darkening, jitter, baseline and
  regressors per detector. Fitted separately, HD 15337 c o019 put the two
  mid-transits 77 min apart (NRS2 caught ingress, missed egress, faked the
  recovery with its time slope). Each detector still gets its own
  `white_fit_summary.json` with its depth as `p_p1`; the joint products
  are in `fits/<visit>/joint/`. One t0 means `nrs1_nrs2_t0_offset_s` is
  no longer measured (`t0_shared_across_detectors: true` instead).
- **GP red noise**: celerite Matern-3/2 in time per detector on the final
  white fit and every channel (channels fit `GP_sigma`, `GP_rho` frozen to
  the white posterior like the orbit). Pass 1, which feeds the Stage 5.5
  scan, stays GP-free on purpose — a GP would absorb the spot bumps the
  scan must find. `rednoise` is measured without the GP term (comparable
  with every earlier version); `rednoise_after_gp` also removes the GP's
  conditional mean, which follows short-timescale noise, so it sits below
  1 by construction and only a value > ~1.5 means anything. celerite is
  required; the fit step refuses to start without it.
- **The GP never sees absolute BJD** (`gp_time_input`, origin = predicted
  mid-transit, recorded as `noise_model.gp_time_origin`). On 2026-10-20
  the first v1.6 run fed it BJD ~2.46e6; celerite's Matern approximation
  lost the precision to resolve a few-second cadence and failed to
  factorize (`LinAlgError`) on 15 of 22 targets. The 5 that finished are
  not trusted either and were refit; `verify_fits.py` STOPs any GP fit
  without `gp_time_origin`, and the channels refuse to reuse one.

New stamps: `-1det` (only one detector had Stage 3 products) and `-nogp`.
Neither is a survey fit.

Fit **v1.7** (2026-10-23) changes the model again, so **every target is
refit**. In five v1.6 fits the free GP took the transit:
K2-18 b, all four visits, 1009-2653 ppm against a published 2915-2983
(Schmidt+2025, arXiv:2507.12622) with t0 34-68 min off; TOI-836 b o010
339 vs 614 ppm; HD 15337 c o018 438 vs 815 ppm; TOI-125 b; TOI-270 c. A GP
with a 30-100 min timescale can draw a box, so "shifted transit + GP" fit
the data as well as the right answer. The GP-free pass 1 matched every
published value (depth ~1-6%, t0 < 0.2 min), and the GP mean equalled the
depth the transit model gave up. Changes:
- **GP hyperparameters trained out of transit, then FIXED**
  (`train_gp_out_of_transit`: Matern-3/2 + jitter, baseline by GLS under
  the same covariance). Out of transit = beyond T14/2 + 10 min of the
  **pass-1 fitted** transit, not the ephemeris. Channels keep the white
  rho and train their own amplitude the same way. Recorded as
  `noise_model.gp_frozen` / `gp_training`. Fewer than 200 out-of-transit
  integrations → no GP, stamped `-nogp`.
- **Pass 2's t0 prior is centred on pass 1** (σ 5 min) instead of the
  ephemeris (σ 14 min), so corrections cannot slide the transit.
- **The Stage 5.5 scan uses the pass-1 fitted transit** for in/out of
  transit (HD 15337 c o019: a ~60 min stale ephemeris put four "steps" on
  the real contacts, and the contact-straddle guard never saw them).
- **A scan step wholly inside transit is fitted only with trace support**
  (`trace_step_sources`: a trace FWHM/position/PCA series stepping within
  5 min, either detector). TOI-270 c's real in-transit tilt has it (NRS1
  FWHM); a mis-placed contact does not. Rejected steps are listed in
  `scan_steps_rejected_in_transit`, never fitted.

`verify_fits.py` STOPs a GP that was sampled (no `gp_frozen`), and pass 2
moving t0 > 10 min or the depth > 10% from pass 1 (it would have caught
all five v1.6 failures); it flags a/Rs or b disagreeing > 3σ between
visits of one planet.

**Companion transits** (still v1.7: a visit without companions runs the
same code path). When another planet of the system transits in the same
visit, declare it on the visit in the target summary:
`"companions": [{"planet_name": "TOI-270 d", "priors_override": {"t0": ...,
"period": ..., "source": "..."}}]`. It becomes juliet planet 2 in the white
and channel fits (own P, t0, a/Rs, b, per-detector depth; limb darkening
shared, since it belongs to the star; models combined as 1 + Σ(F_i − 1)),
its window is excluded from every out-of-transit mask, and its spectrum is
written under `spectro/companion_<slug>/`. A visit with a known overlap
that does not declare it refuses to fit. Check the companion ephemeris
against the data before fitting: for TOI-270 the archive default (Kaye+22)
is hours off and Kokori+23 / Van Eylen+21 are 30-40 min off at the 2024
visit (TTVs); ExoFOP matches both visits. `verify_fits.py` STOPs a
companion that is undetected or that moves between passes.

`-nopca` now carries a second meaning worth knowing: no PCA components
means no Stage 2 calints, which means no trace diagnostics, which means
the tilt search fell back to the out-of-transit flux and could not have
found an in-transit tilt. Treat `-nopca` as "this fit is blind to the
TOI-270 c failure mode", not merely as slightly worse detrending.

### Tilt events — detect in the PSF, correct with a Heaviside

A tilt event is a primary-mirror segment moving. Rare (~1 per day, so
~0.2 per visit — Loic Albert, 2026-08-26), and expensive when missed:
TOI-270 c's landed **inside** transit and left the depth unusable.

**Detection searches the trace diagnostics, not the flux.** A tilt
changes the PSF *shape* first and the aperture flux only in consequence.
Albert: *"the most direct effect that a tilt event has on the PSF is a
change in its FWHM, so PCA are good to catch that."* The KELT-7 b team
confirmed theirs as "a definite jump in the guide star **width**"
(arXiv:2509.12479); SOSSISSE catches tilts through its spatial-derivative
term for the same reason. `find_tilt_events` therefore step-searches
`trace_fwhm`, `trace_y`, `trace_x` and every PCA component, and requires
a coincident trigger in **≥2** of them — one series stepping alone is a
glitch in that series. Those series contain no transit, so the search
runs over the whole visit. The white flux is searched too but only out of
transit, since it is the one series the transit lives in.

This is the fix for the old `detect_tilt_events`, which searched the flux
alone and so had to mask the transit to stop ingress registering as a
step — making an in-transit tilt structurally undetectable. That function
is still there for single-series use, and its tests pin the old
behaviour, but it is not the survey path.

**Correction is a fitted Heaviside, not a mask or a split.** One step
regressor per event, amplitude free, break time fixed from the white fit
and reused per channel — the recipe all three KELT-7 b pipelines
(Eureka!, ExoTiC-JEDI, Tiberius) converged on: *"we also fixed the step
function's break point ... when fitting the wavelength-binned light
curves."* The amplitude must stay free **per channel and free in sign**:
the flux change is pixel-dependent and *"can be positive or negative and
varies between pixels"* (arXiv:2405.06737). Never reject a tilt for being
chromatic — unlike a spot crossing, chromaticity is expected.

Only `TILT_TRANSITION_MASK = 3` integrations are dropped at each
transition, because the integration straddling the tilt is a blend of two
PSF states that no Heaviside describes (same choice as the WASP-39 b
G395H analysis). Everything else is preserved: splitting the lightcurve
at the event would cost the joint constraint on the orbit, which is the
information the step is there to protect.

Cross-detector coincidence confirms an event (a segment tilt is a
telescope-level event, so it lands at the same instant in NRS1 and NRS2),
and the rate guard flags a visit with implausibly many detections rather
than fitting a step per false positive.

`extract_width` is fixed at 16 — never `'optimize'`, which silently
breaks per-target uniformity. The `overrides` argument to
`write_dms_config` / `run_reduction` exists for debugging single targets
only; production survey reductions must not use it.

### Stellar contamination — Stages 5.5 and 6.5

Two different problems, two different places in the chain. Added after
referee feedback on Patchwork 1 (2026-08-03).

**Stage 5.5 — occulted spots (`contamination.py`, inside the `fit` step).**
The planet crosses a spot; the lightcurve shows a positive bump *inside*
transit, which distorts the shape, inflates β, and biases the depth.
Visible only against a clean transit model, so the `fit` step is two
passes: white fit pass 1 (unmasked) → scan → masked white refit → the
spectroscopic channels, with the **same mask** on both. Detection is a
centred running mean over the residuals, long-window detrended, flagged
at ≥5 consecutive integrations beyond 3σ of the out-of-transit MAD.

Classification rules, and why each exists:
- **Both detectors, transient, in transit** → real crossing. Masked.
- **NRS2/NRS1 peak-amplitude ratio** is reported: a spot's contrast falls
  towards the infrared, so a ratio ≥ 0.9 is achromatic and argues
  instrumental despite the coincidence.
- **Persistent (level does not return)** → a tilt event, not stellar.
  Corrected with a step regressor, **never masked**.
- **One detector only** → detector systematics. Reported, never masked:
  masking it would drop integrations from one half of the spectrum only
  and corrupt the NRS1-NRS2 offset.

Masking (not modelling) is the survey default, on the referee's
recommendation — *"for a wholesale analysis like yours, masking
starspots seems a reasonable compromise between expediency and
accuracy."* `fit_spot_crossing_spotrod` is the per-target alternative
and its results are **not** uniform with the survey.

**Stage 6.5 — unocculted spots (the `contamination` step).** Spots
outside the transit chord never appear in the lightcurve but multiply
every depth by ε(λ) (Rackham+2018 transit light source effect). Fitted
as a flat intrinsic spectrum × ε(λ) — the null hypothesis, so the result
bounds how much structure the star alone could produce. Report
`delta_bic > 10` as a detection, otherwise quote the `f_het` upper limit.

Two limits, both load-bearing:
- `f_het` and `T_het` are **degenerate** over one G395H octave. Quote
  ε(λ) and the corrected spectrum, not `f_het` alone.
- Blackbody spot contrast at 3-5 µm is weak: a plausible M-dwarf spot
  moves the depth ~20 ppm across the band, below Patchwork's channel
  errors. Non-detection means *G395H cannot constrain this*, not that
  the star is quiet. Breaking either needs a bluer baseline (the ten
  targets with NIRISS SOSS overlap).

`spotrod`, `stctm` and `sage` are **optional** cross-check backends,
reported by `VerifyPatchworkEnvironment` and never imported at module
scope. Nothing in the survey path requires them.

### VERIFY PHYSICS, NOT EXIT CODES

The two most expensive failures in this project both exited 0 and
produced plausible-looking spectra:

1. **The fit returns the prior.** ~1800 ppm for every target with tiny
   scatter, errors larger than the signal, `b` and `a/Rs` sitting
   mid-prior. Cause: the transit is not in the data — a stale ephemeris
   or an unconverted MJD time axis. *Guarded*: `build_lightcurves`
   refuses, reporting the offset and the data span.
2. **juliet reloads old posteriors instead of refitting.** "COMPLETES"
   in minutes and reproduces numbers to twelve decimal places.
   *Guarded*: the fit step refuses when posteriors exist; clear with
   `force_refit=True` (CLI `--force-refit`, sbatch `FORCE_REFIT=1`).

Every white-light fit also records `rednoise.beta_median` (Pont+2006;
> ~1.2 means that target's depth errors need inflating) and
`depth_check`. Check these, not the exit status.

`depth_check` compares against the best available reference and says
which it used:
- **`band: same-band`** — a published JWST/G395H depth from
  `PUBLISHED_G395H_DEPTHS` in `juliet.py`. Tight tolerance (10%); a
  disagreement is `status: suspect` and worth stopping for. Add entries
  as the literature grows — each needs a citation.
- **`band: cross-band`** — the archive optical (Rp/Rs)², i.e. TESS
  discovery photometry for these targets. Different bandpass: limb
  darkening differs and unocculted spots move the two bands by different
  amounts. Verified-healthy Patchwork 1 fits ran +0.3% to +14% from
  TESS, so this can only be `status: indicative` and **never**
  `suspect`. The old check flagged healthy targets survey-wide on
  exactly this.

An error bar larger than half the expected depth is `suspect` in either
band — that is the prior-returning fit, and it is bandpass-independent.

### Compute discipline

- **Never run a reduction or fit in-process on a login node.**
  `RunPatchworkTarget`, `ReduceNirspecG395hTso`, and the fit tools are
  for quick local subset tests (`MakeUncalTestSubset`) only; real targets
  go through SLURM.
- Reduce with **2 CPUs** — exoTEDRF Stage 1 is effectively
  single-threaded, so a larger request only lengthens the queue wait.
- Submit from a shell with **no venv active**: SLURM exports the
  submitting environment and `module purge` cannot undo an activation.
  From inside the GUI, wrap submissions in
  `env -i HOME="$HOME" USER="$USER" bash -lc '...'`.
- **Never two jobs writing one output directory** — it corrupts outputs.
- Reduce is restartable (exoTEDRF skips completed stages); **the fit is
  not**.
- Measured rate: Stages 1+2+3 ≈ 20 min per visit × detector at 2753
  integrations. Fits are hours and not resumable.

### Campaign documents

- **`scripts/patchwork/CAMPAIGN.md`** — the survey runbook: one-time
  setup, wave order, per-target verification checklists, archiving.
- **`scripts/patchwork/AGENT_BRIEF.md`** — self-contained operating
  brief for an agent driving the campaign from the GUI (hard rules,
  per-session protocol, checklists, escalation list). Note the orchestral
  file tools are sandboxed to `workspace/`, so the brief documents which
  tool reaches what.
- **`scripts/patchwork/generate_survey_jobs.py`** — writes sized sbatch
  scripts and prints the submission plan. **Single source of truth for
  walltime and memory; never hand-write them.**
- **`scripts/patchwork/verify_fits.py`** — the after-fit checklist as a
  script (version, joint geometry, GP, betas, depth check, tilts, spots,
  Stage 6.5). Exit 1 on any STOP-level failure. Run it on the output
  root after every fit wave.
- `scripts/patchwork/patchwork_gj9827d.py` — a single-target, as-is
  baseline script. Do NOT generalize it to other targets; the toolkit is
  the target-agnostic path and has the guards.

### Testing

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/scripts/test_data_reduction.py -q
```

210 tests, no network and no exoTEDRF environment required (one
joint-fit test runs real juliet + celerite and skips without them). They
cover the transit-in-window and force-refit guards, MJD→BJD conversion,
constant-R binning, tilt detection (including that a real transit is not
flagged), planet resolution, staging deduplication, the frozen-config
assertions, and — for the contamination stages — injected spot and
facula crossings recovered across noise seeds, an **in-transit** step
still found (the TOI-270 c case, where a naive noise scale measures the
step height and the event hides itself), detrend lobes merged into one
event, two separated crossings kept separate, tilt steps and
single-detector excursions never masked, the chromatic amplitude ratio,
ε(λ) limits, and the same-band/cross-band depth-check logic.
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids an unrelated `pkg_resources`
breakage in the local pytest plugins.

## PLATON 7 retrievals on Fir (`scripts/platon/`)

Retrievals on the Patchwork spectral library use PLATON 7.0 (JAX, FP32,
GPU by default). It has **its own environment** and never goes into
`aster-env` or the exoTEDRF env: it needs `numpy>=2` and `jax[cuda12]`,
which would move numpy/scipy under the juliet survey fits, and exoTEDRF is
pinned to `numpy<2`.

| piece | where |
|---|---|
| venv | `~/envs/platon-env` (python/3.13.2, StdEnv/2023, same module as aster-env) |
| source | `/project/def-ncowan/wasi/platon`, tag `v7.0` = `202e939` |
| opacity data | `<source>/platon/data` (~11 GB zip, md5 `8a209c5a…`); on /project because home is too small and scratch is purged |
| lock | `scripts/platon/requirements-platon-fir.txt` (jax 0.12.1, CUDA 12 pip wheels) |
| interpreter | `~/bin/platon-python` (wrapper: module purge, clears `PYTHONPATH`, activates the venv) |

- **Build / rebuild**: `bash scripts/platon/setup_platon_fir.sh` on a
  **login node** (pip, git and the data download need the internet;
  compute nodes have none). Installs from the lock when it exists, so a
  rebuild gives the same versions. Deleting the lock is a deliberate
  upgrade; never mix retrievals across locks.
- **jax comes from PyPI**: the Alliance wheelhouse stops at jaxlib 0.4.28.
  Do not `module load cuda` with this env — jax ships its own CUDA
  libraries as pip wheels and a module would shadow them.
- **Verify**: `sbatch scripts/platon/verify_platon.sbatch` (one H100,
  `def-ncowan`) runs `verify_platon.py` (version, numpy, data md5, jax on
  the GPU, one G395H-range forward model; prints READY) and PLATON's
  transit-depth and retrieval tests. A job that got a GPU but whose jax
  fell back to CPU fails the check: that is ~100x slower. First run
  (2026-11-25, job 6032478): READY, opacity load 19 s, one binned
  forward model 1 ms, 17 passed / 2 skipped (skipped upstream).
- On a login node, `import jax` prints a `Jax plugin configuration error
  ... nanobind ... SystemError` traceback and falls back to CPU. That is
  the CUDA plugin finding no driver; harmless, and not seen on GPU nodes.
- Jobs request `--gpus-per-node=h100:1`; submit with no venv active.

**Retrieving the Patchwork spectra** — `scripts/platon/`:

```bash
bash ~/aster/maiea/scripts/platon/submit_platon_survey.sh            # dry run
bash ~/aster/maiea/scripts/platon/submit_platon_survey.sh --submit   # every planet
```

- One H100 job per planet (`retrieve_patchwork.sbatch`) runs three models
  in sequence with `retrieve_patchwork.py`: `flat` (featureless null:
  cloud deck at 10^-3.9 Pa, the top of PLATON's grid), `eq` (logZ, C/O in
  equilibrium) and `free` (log VMRs of H2O, CH4, CO2, CO, NH3, SO2, H2S in
  H2+He; `GASES` overrides). All fit Rp, `offset_nrs2` (NRS1 is the
  reference; the combine step only *measures* the detector offset) and
  `error_excess` (added in quadrature; combined spectra have chi2_red
  1.5-2.9); eq and free also fit isothermal T and a grey cloud top. Mp is
  fixed. 2-10 min per model.
- Input: `~/scratch/patchwork/<slug>/combined/combined_{nrs1,nrs2}_transmission_spectrum.csv`
  plus the planet's row in `scripts/patchwork/planet_params_v17.csv`; a
  planet missing from that CSV is skipped. `HOLD` skips planets that fail
  `verify_fits` (default TOI_125_c, TOI_561_b). The submitter skips planets
  with a live job or complete results; `FORCE=1` reruns.
- MODES/GASES contain commas, so they travel in the environment with
  `sbatch --export=ALL`, never `--export=VAR=a,b`.
- Outputs in `~/scratch/platon/<slug>/<mode>/`: `result.pkl`,
  `summary.json` (median ± 1σ, priors, offset and error excess in ppm,
  μ at 1 mbar from 300 posterior draws, best-fit χ², ln evidence),
  `posterior.npz`, `models.npz`, and PLATON's plots as `spectrum.pdf`,
  `corner.pdf`, `contrib.pdf` (runs before 2026-11-25 evening have PLATON's
  PNGs instead). Scratch is purged — copy off.
- Refuses to overwrite `result.pkl`; `--force` reruns the sampler,
  `--post-only` rebuilds the outputs from the saved result in seconds.
  `--n-eff` lowers nautilus's stopping point: a near-featureless spectrum
  with seven free gases can sample very slowly (GJ 3090 b free: N_eff 455
  after 1.9 M calls; rerun with `--n-eff 1000` finished in 9 min).
- `collect_platon_survey.py <root>` (numpy/scipy/matplotlib only, runs on
  the Mac) writes `platon_survey_table.{csv,md}` — ln B of eq and free
  against flat with the Benneke & Seager (2013) σ, logZ, C/O, μ, offset,
  error excess, and flags for prior-shaped parameters — plus
  `platon_spectra_atlas`, `platon_posteriors`, `platon_mu_teq` and
  `platon_abundances` (PDF only, house style via the local `exoplot.py`
  copy).
  `write_priors.py` backfills prior ranges into older summaries.
- `plot_platon_population.py <root> -o <out>` (Mac, needs `ln_like_max`
  from `write_priors.py`): `platon_detection_teq` (ln B of eq and free vs
  flat, σ on the right axis; ΔBIC of eq — the free model's ΔBIC is
  dominated by its parameter penalty, so it stays in the table),
  `platon_trend_grid` (Dang et al. 2025 style: retrieved quantity × system
  parameter, Pearson r over posterior draws, background shaded by |r|,
  grey linear fit except for the limit-dominated CH4 row), and
  `platon_{trend,setup,evidence,abundance}_table` as CSV/Markdown/LaTeX.
  Statistics use the 18-planet sample (R_p ≥ 1.75 R_E). T_eq and T★ are
  correlated in this sample (the cool planets orbit M dwarfs), so a trend
  with one is also a trend with the other.
- `plot_platon_stack.py <root> -o <out>`: the Sing-style stack of
  `scripts/patchwork/plot_sing_stack_v2.py` with each planet's
  equilibrium-retrieval median model overlaid; NRS2 data shifted by that
  retrieval's offset.
- `plot_platon_planets.py <root> --literature ~/Patchwork_v17_products/literature_spectra`:
  one PDF per planet (`planet_figures/<slug>.pdf`, all in `platon_planets.pdf`):
  (a) spectrum + equilibrium retrieval + flat model + the published G395H
  spectrum where deposited (aligned per detector: a shape comparison);
  (b) posterior of the free run's most significant gas, ranked by a
  Savage–Dickey ln B (absence = log X at the −12 floor; density in the
  lowest dex, counted in effective samples, so ln B ≳ 4–5 is a lower
  limit). Uses `free_9gas` (H2O CO CH4 CO2 OCS NH3 C2H2 SO2 H2S; submitted
  with `MODES=free GASES=... EXTRA="--tag 9gas --n-eff 2000" FORCE=1`)
  when present, else `free`. Also `platon_molecule_significance.{csv,md}`.
- `collect_platon_survey.load()` treats `free_9gas`, where present, as THE
  free run for every table and figure (the seven-gas run stays as
  `free_7gas`); the abundance figure shows all nine gases. All figures are
  built at printed AAS size (7.1 in full width, 3.5 in single column).
  Equilibrium `models.npz` carry 2σ bands (`band_p2/p97`) since 2026-11-25.
- `scripts/patchwork/plot_sing_stack_v2.py --align` now shifts NRS2 by the
  offset fitted on the **continuum only**: fitted over the whole spectrum,
  the CH4 band (wholly on NRS1) leaked ~1 H_eq into the offset for
  LTT 3780 c and K2-18 b and made their CH4 read as scatter.
- Paper figures always follow the figures4astro skill (exoplot.py house
  style, base font ≥ 10.5 pt, no captions in the figure) and are written
  as **PDF only** (`FORMATS` in `collect_platon_survey.py`); PNG/SVG only
  when asked. Upper limits are never arrows: where planets are categories
  (abundances, posteriors) the posterior is a violin — bounded in the
  species colour, a 95% upper limit pale, unconstrained grey — and in the
  trend grid a limit is a translucent bar from the axis floor to the 95%
  value with a cap; unconstrained posteriors are not drawn there. Violins
  on a continuous x axis with clustered planets (μ vs T_eq, the trend grid)
  became unreadable and were replaced by points or 68/95% interval bars.
- **Background gas and cloud options** in `retrieve_patchwork.py`:
  - PLATON's filler `H2-He` has molar mass **2.300 amu** (He/H2 = 0.167),
    measured from our posteriors. Its CIA is built from an 85/15 mix.
  - `--mode clr`: centred-log-ratio priors. `--bg-gases` (default
    `N2,H2-He`) compete as the background. The summary's
    `background.p_dominant` gives each gas's probability of dominating.
  - `--mode free --filler N2|H2O|CO2`: change the filler gas.
  - `--clouds patchy` (fits `cloud_fraction`).
  - `--clouds mie` with `--mie-species`: either an LX-MIE name, which is
    patched into `TransitDepthCalculator.compute_depths` (re-check after
    any PLATON upgrade), or `n=..,logk=..`. A named KCl/ZnS/Na2S/MnS/Cr/
    H2O_s run also writes `summary["am01"]` (f_sed, K_zz,
    `q_over_available`).
  - `--extra soss=<csv>`: another spectrum, with its own `offset_soss`.
  - Output directory: mode + `_patchy`/`_mie<sp>` + `_bg<filler>` +
    `_<extras>` + `_haze` + `_<tag>`. Pass the submitter the matching
    `SUFFIX`, or it skips planets whose plain `<mode>/` exists.
  - PLATON has CIA only for H2–H2 and H2–He, so N2/H2O/CO2 backgrounds
    have no continuum of their own (steam-world μ biased high).
- **Clouds or μ**: see `docs/patchwork_ii_muting.md`.
  - `cloud_physics.py`: pure numpy. Ackerman & Marley clouds, Mie,
    Morley+2012 condensation curves, Guillot T–P.
  - `muting_diagnosis.py <root> -o <root>/muting [--fingerprints <dir>]`:
    Mac, ~40 min wall (7 min CPU). The Bayes factor B_μ for μ ≥ 3.8 (posterior odds
    over prior odds; formal definitions in §2 of the doc), the deck an
    H2-rich envelope needs, condensate reach, B_cond(Z) (is a cloud alone
    enough at each metallicity; the old 1×/10×/56× median-deck ladder
    was prior-driven), the scale-or-clip and per-segment (chromatic) template
    tests, and B_μ when the deck may only be a condensate cloud with
    f_sed ≥ 0.1 or ≥ 1 (truncating the existing eq posterior and prior; no
    new runs). f_sed is a hypothesis, not a constant: brown dwarfs need
    1–4, flat Neptune spectra ~0.1.
  - `muting_fingerprints.py --all`: Fir, a CPU sbatch is enough. Writes
    mechanisms matched to the same G395H amplitude over 0.6–5.2 µm, and
    the clear template on each planet's channels.
  - `plot_muting.py`: the figures.
  - Tests: `tests/scripts/test_cloud_physics.py`.
- **Equilibrium vs photochemistry**: see `docs/patchwork_ii_photochemistry.md`
  (after Alderson et al. 2026, arXiv:2612.27513, Fig. 8).
  - Photochem 0.9.3 (Wogan et al. 2025) is conda-forge only, so on Fir
    it runs in an Apptainer image,
    `/project/def-ncowan/wasi/photochem/photochem-0.9.3.sif`
    (`photochem.def`), through `~/bin/photochem-python`. It never goes
    into platon-env or aster-env. `setup_photochem_fir.sh` builds it on a
    login node.
    - Build the image in the login node's /tmp: extracting onto /scratch
      crawls.
    - Install photochem in its own env inside the image. In the base env,
      `mamba clean` breaks, because mamba's libxml2 gets upgraded.
  - `photochem_grid.py`: one kinetics model per grid point, 48 per
    planet: logZ 0–3, K_zz 10^7/10^9/10^11, T_int 100/300 K, plus UV-off
    runs at 10^9.
    - Temperature: Guillot plus an adiabat. Stellar UV: MUSCLES.
    - `--prepare` needs the internet, so run it on a login node.
    - MAST cannot resolve `L-98-59` or `L-678-39` (GJ 357), so the script
      queries those by alias.
    - Cold planets with weak mixing quench at hundreds of bar. Photochem
      then refuses a 10³-bar climate grid, so the script retries at 10⁴
      and then 10⁵ bar.
    - Runs as a CPU array, `photochem_grid.sbatch`.
  - `photochem_spectra.py` (platon-env, one H100): PLATON spectra of the
    steady-state and equilibrium abundances of each model (PLATON 7
    `custom_abundances` takes per-layer profiles).
    - Each is fitted with R_p, the NRS2 offset and a grey-deck grid;
      errors are inflated by the eq retrieval's error_excess.
    - ΔBIC = BIC(photochem) − BIC(eq), with k = 4 / 5 (+1 for a deck).
    - Also reports the SO2 4.05 µm band S/N.
  - `submit_photochem.sh --submit` submits both, the spectra after the
    array. `plot_photochem.py` (Mac) writes the per-planet Fig. 8-style
    pages, the population figure and the table.
  - Tests: `tests/scripts/test_photochem.py`.
- logZ's upper prior (3, i.e. 1000× solar) is PLATON's grid limit: a
  posterior piled there is a lower bound, not a measurement. C/O is
  unconstrained by G395H alone for every Patchwork planet.
- Compare ln evidence only between runs on the same spectrum.
- GPU node `fc10512` failed JAX start-up with CUDA_ERROR_OUT_OF_MEMORY on
  2026-11-25; the sbatch now checks the GPU first and exits 3 naming the
  node, to resubmit with `--exclude`.

## Testing the agent end to end

Three layers, cheapest first:

1. **Unit / contract** — `pytest tests/scripts` (no network). Includes
   `test_tool_consolidation.py` (the 24-tool registry, per-call argument
   reset) and `test_exotedrf_parity.py` (DownloadMastJwstProducts vs the real
   exoTEDRF `download_observations`; set `ASTER_EXOTEDRF_REPO` to your
   exoTEDRF checkout or the parity half is skipped).
2. **GUI end to end** — `pytest tests/e2e` (~20 s, offline). Launches the
   unmodified `run_aster.py`, drives the web GUI over its `/ws` websocket like
   the browser, and checks natural-language requests ("which JWST
   observations of WASP-39 b used G395H…", "download those", "list visit 2,
   don't download") end in the right MAST queries and files on disk. The
   model is a deterministic stand-in (`tests/e2e/fake_openai_server.py`,
   reached through `OPENAI_BASE_URL`) that also rejects any call not
   matching the schemas ASTER sends; MAST is `tests/e2e/fake_mast_server.py`
   (reached through `ASTER_MAST_BASE_URL`, unset in normal use; it also
   serves the Exoplanet Archive's `/TAP/sync` via `ASTER_ARCHIVE_TAP_URL`).
   `test_aster_alert_gui.py` covers ASTER Alert in the GUI: the injected
   card, "when is HD-12572b going public", the sub-Neptune watchlist, and a
   subscription whose release date is a few seconds ahead so the GUI's own
   notifier emails a local fake SMTP server (`tests/scripts/fake_smtp.py`).
3. **Real-model routing** — `python scripts/eval_aster_nl.py` with your
   provider credentials in `.env`. Same GUI path, your actual model, graded
   on outcomes. Fake MAST by default; `--live-mast` runs the search/list
   scenarios against mast.stsci.edu. Use `--repeat N` (routing is stochastic)
   and run it after changing the system prompt or a tool docstring.

Writing a tool: import `AsterBaseTool as BaseTool, OptionalRuntimeField,
RuntimeField, StateField` from `aster_toolkit.tool_base` (copy the import
block from any tool module). Declare an optional argument with
`OptionalRuntimeField(description=...)` — NEVER `RuntimeField(default=None)`,
which ASTER treats as REQUIRED — and a required one with
`RuntimeField(description=...)`. `EXPECTED_REQUIRED` in
`tests/scripts/test_tool_consolidation.py` pins every tool's required list;
update it deliberately when the API changes. Blank-string arguments for
optional fields are treated as "not provided" centrally.

Two orchestral behaviours the GUI layer exposed, both handled in
`aster_toolkit/tool_base.py` (every ASTER tool subclasses `AsterBaseTool`):
tool instances live for the whole session and orchestral builds each call
from the previous call's values, so omitted optional arguments used to leak
between calls (now reset per call); and a failing `_run` could raise a
ValidationError out of `execute()` during rollback (now returns the error
text to the model). `AsterBaseTool` also owns the required-field rule
(`_get_required_fields`, `get_input_schema`, `get_tool_spec`): orchestral
changed it between releases (1.4.x counts `default=None` as optional, 1.8.0
as required) and the Mac `exo` env ships 1.4.0, so inheriting it gave the
same tool a different schema per machine. Tests pass on orchestral 1.4.0,
1.8.0 and 1.10.1. Also note orchestral shows tool names to the model
lower-cased with any `Tool` suffix dropped (`downloadmastjwstproducts`).

## Common Workflows

### Running a Forward Model

1. Ensure line lists are downloaded (`download_linelists.py`)
2. Set TauREx paths using absolute paths
3. Call `RunTaurexModelTool` with planet/star parameters
4. Output saved to `workspace/{filename}_spectrum.png`

### Running a Retrieval

1. **Read the skill file**: Agent must use ReadFileTool to read `skills/retrieval_best_practices.md` first
2. Ensure line lists downloaded and TauREx paths set (with `ls`/`pwd` to get absolute paths)
3. Obtain observed spectrum (via `DownloadDataset` tool or user-provided)
4. Choose retrieval mode and configure fit parameters/bounds (or use auto-generated defaults)
5. Call `SimulateTaurexRetrieval` with `optimizer="nestle"` (default, always works)
6. Review outputs: fit plot, corner plot, and posterior samples

**Important**: The agent should read the skill file before running ANY retrieval to understand optimizer selection and parameter bounds.

### Reducing a JWST NIRSpec/G395H Target (Patchwork)

Full detail in `scripts/patchwork/CAMPAIGN.md`. The sequence:

1. **Check the environment** — `VerifyPatchworkEnvironment` must print READY and name
   the intended exoTEDRF tree. Fix anything it flags with
   `patch_exotedrf_env.py` before spending compute.
2. **Discover** — `DiscoverPatchworkVisits` on the raw root (login node;
   it queries the archive) writes one target summary per planet. Supply
   `overrides` for any visit whose planet cannot be resolved; never guess.
3. **Generate jobs** — `generate_survey_jobs.py` writes sized sbatch
   scripts and prints the submission plan.
4. **Reduce** — submit `STEPS=inspect,reduce` alone, 2 CPUs.
5. **Verify the reduce** — 2 Stage 3 products per visit,
   `segments_complete: true`, identical `exotedrf.path` and
   `crds_context` across targets.
6. **Fit** — only after step 5 passes; `FORCE_REFIT=1` on any rerun.
   This one step runs white pass 1, the Stage 5.5 spot scan, the masked
   white refit, and the channels.
7. **Verify the science** — `depth_check.status` (`suspect` stops you;
   `indicative` is a cross-band note, not a problem),
   `rednoise.beta_median`, `ld_source`, `fit_version` (must not carry
   `-noscan` or `-nopca`), `tilt_handling` (events found, which
   diagnostics saw them, `rate_warning` empty),
   `spot_handling.n_masked`, channel counts,
   NRS1-NRS2 offset. Read `fits/<visit>/anomalies/anomaly_scan.pdf`:
   every masked span should be a bump the eye agrees with, and any
   `achromatic` or `single_detector` event should NOT have been masked.
8. **Contamination** — `STEPS=contamination` on the combined spectrum
   (seconds, no refit). Expect non-detections; see the Stage 6.5 limits.
9. **Archive** to durable storage (scratch is purged). Never flatten the
   directory tree: Stage 3 filenames repeat across visits, so the visit
   is encoded only in the directory name.

### Downloading Spectra

The `DownloadDataset` tool supports three input methods:

**Method 1: User provides URL (easiest)**
```
User: "Download spectra from https://exoplanetarchive.ipac.caltech.edu/staging/..."
Agent: DownloadDataset(wget_url="https://...")
```

**Method 2: User pastes wget text**
```
User: "Here are the wget commands: wget -O WASP_39_b.tbl '...'"
Agent: DownloadDataset(wget_text="wget -O WASP_39_b.tbl '...'")
```

**Method 3: User saves to file**
```
User: "I saved the wget commands to wgets.txt"
Agent: DownloadDataset(wgets_file_path="wgets.txt")
```

### Querying Exoplanet Data

Use `QueryExoplanetArchive` for programmatic access to archive data:
```python
# One planet's parameters
QueryExoplanetArchive(
    planet_name="WASP-39 b",
    columns=["pl_radj", "pl_bmassj", "st_rad", "st_teff"]
)
# A planet list
QueryExoplanetArchive(conditions=["sy_pnum >= 2"], columns=["pl_name", "pl_orbsmax"])
```

## Workspace Organization

```
workspace/
├── linelists/          # TauREx opacity/CIA data
│   ├── xsec/          # Molecular cross-sections (.h5 files)
│   └── cia/           # CIA files (.cia files)
├── tmp/               # Downloaded spectra and processed data
│   └── processed_data/PLANET_NAME_3/DATASET_ID/spectrum.dat
├── fm_*.npy           # Forward model outputs
└── *.png              # Plots
```

## Tool Usage Patterns

When working with the agent system:

1. **StateField vs RuntimeField**: Tools use `StateField` for agent-managed state (e.g., `base_directory`) and `RuntimeField` for user/LLM-provided inputs
2. **Streaming callbacks**: Retrieval functions support streaming output via `stream_callback` parameter for real-time progress
3. **Lazy imports**: The codebase uses lazy imports to speed startup time
4. **CamelCase naming**: All tool names follow Python class conventions (e.g., `RunTaurexModelTool`, not `run_taurex_model_tool`)

## Important Notes

**TauREx**
- Always use **absolute paths** for TauREx opacity/CIA configuration
- Pressure units in TauREx are **Pascals** (Pa), not bars
- For retrieval, use `"nestle"` optimizer by default (multinest requires complex installation)

**Data reduction**
- exoTEDRF writes the Time extension in **MJD**; ephemerides are **BJD**.
  `load_stage3_spectra` converts on load — anything reading a Stage 3
  product by another route must convert too. Getting this wrong costs
  hours of offset and yields a fit that returns the prior.
- Reduction pipeline paths are **absolute** everywhere; target summaries
  are copied between machines.
- Check the environment before compute; re-patch after any pip install or exoTEDRF
  `git pull`.
- Never edit the frozen config for a single target — that is a survey
  definition change requiring a version bump.
- Verify the depth against the archive expectation, not the exit code.

**General**
- The `.env` file contains API keys for LLM backends - never commit this file
- Planet names in archive queries use format like `"WASP-39 b"` (space, lowercase designation). Some targets keep a TOI candidate designation (e.g. `TOI-836.01`) — do not "correct" these, the archive returns nothing for the tidier name.
- The orchestral file tools (`ReadFileTool`, `EditFileTool`, `FileSearchTool`) are sandboxed to `base_directory` (`workspace/`) and reject absolute paths outside it; `RunCommandTool` is not restricted. Symlinks inside `workspace/` are followed out, since the check uses `abspath`, not `realpath`.
