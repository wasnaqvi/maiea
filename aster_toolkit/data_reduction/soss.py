"""Patchwork II: frozen exoTEDRF configuration for NIRISS/SOSS (DRAFT).

Patchwork II pairs each planet's G395H transits (Patchwork I, unchanged)
with its NIRISS/SOSS transits. This module holds the SOSS half of the
survey definition, kept apart from ``exotedrf.py`` so the frozen G395H
config cannot be touched by SOSS work.

Status: DRAFT (version 0.x). Nothing reduced with a 0.x config is a survey
product. Promote to 1.0 only after the open items below are settled on a
validation target, and bump the version on any later change, as for G395H.

Survey definition
-----------------
- ``observing_mode`` NIRISS/SOSS, ``filter_detector`` CLEAR. F277W
  exposures (taken by some programmes for order-0 contaminants) are not
  science and must be dropped at discovery.
- Both subarrays occur in the sample (MAST, 2026-11-24): SUBSTRIP256 for
  K2-18, TOI-1231, TOI-1468, LTT 3780, GJ 9827, GJ 3090, TOI-270 and
  TOI-451; SUBSTRIP96 for TOI-4336 A, L 98-59, TOI-1801, TOI-2076 and
  TOI-421. SUBSTRIP96 has no order 2, so the survey spectrum is **order 1
  only** (``SOSS_ORDERS_USED``) for every target, whichever subarray it
  used. Order 2 is still extracted where it exists, but never enters a
  survey spectrum.
- The only per-subarray input is the background model, which must have
  the subarray's shape (``soss_background_for_subarray``).
- Same CRDS context as G395H (``CRDS_CONTEXT``).

Choices carried over from G395H, for the same reasons
-----------------------------------------------------
- Box extraction at a FIXED width, never ``'optimize'`` (a per-target
  width breaks uniformity).
- ``oof_method = 'scale-achromatic'`` at group level, no integration-level
  1/f step.
- Jump detection in time (``flag_in_time``), not up the ramp, with the
  same thresholds; same spatial/temporal outlier thresholds.
- ``PCAReconstructStep`` skipped (diagnostic only; crashes with
  sklearn >= 1.3).
- ``baseline_ints`` computed per visit from the data.

Open items before 1.0
---------------------
1. ``extract_width = 30`` is exoTEDRF's SOSS default, not yet validated
   here. Validate on GJ 9827 d (published SOSS; also the G395H validation
   target) the way G395H v1.1 was.
2. Box extraction does not remove order-2 light that falls on order 1.
   Measure that contamination on a SUBSTRIP256 visit; if it matters,
   ATOCA (``extract_method = 'atoca'``) becomes the survey choice.
3. Check the SUBSTRIP96 background slice (``soss_background_for_subarray``)
   against a SUBSTRIP96 deep stack before trusting it.
4. Confirm that the optimizer branch runs SOSS end to end (Patchwork runs
   that branch for G395H; it has only been exercised on NIRSpec here).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    from aster_toolkit.data_reduction.exotedrf import (
        CRDS_CONTEXT,
        PATCHWORK_G395H_CONFIG,
        _yaml_scalar,
    )
except ModuleNotFoundError as _exc:  # loaded by file path, outside the package
    if _exc.name != "aster_toolkit":
        raise
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from aster_toolkit.data_reduction.exotedrf import (
        CRDS_CONTEXT,
        PATCHWORK_G395H_CONFIG,
        _yaml_scalar,
    )

__all__ = [
    "CRDS_CONTEXT",
    "PATCHWORK_SOSS_CONFIG",
    "PATCHWORK_SOSS_CONFIG_VERSION",
    "SOSS_FILTER",
    "SOSS_ORDERS_USED",
    "SOSS_SUBARRAYS",
    "soss_background_for_subarray",
    "write_soss_dms_config",
]

PATCHWORK_SOSS_CONFIG_VERSION = "0.1"  # DRAFT: no survey products until 1.0

SOSS_FILTER = "CLEAR"
SOSS_ORDERS_USED = (1,)
# Subarray name -> (SUBSIZE2, SUBSTRT2) in DMS orientation. SUBSTRT2 is
# 1-indexed in the full frame; the background model covers SUBSTRIP256.
SOSS_SUBARRAYS: dict[str, tuple[int, int]] = {
    "SUBSTRIP256": (256, 1793),
    "SUBSTRIP96": (96, 1803),
}
SOSS_DETECTOR_COLUMNS = 2048

PATCHWORK_SOSS_CONFIG: dict[str, Any] = {
    "observing_mode": "NIRISS/SOSS",
    "input_filetag": "uncal",
    # --- Stage 1 ---
    "DQInitStep": "run",
    "EmiCorrStep": "skip",        # MIRI only
    "SaturationStep": "run",
    "ResetStep": "skip",          # MIRI only
    "SuperBiasStep": "run",
    "RefPixStep": "run",          # SOSS: reference-pixel correction
    "DarkCurrentStep": "skip",    # exoTEDRF default for SOSS
    "OneOverFStep_grp": "run",    # group-level 1/f, as for G395H
    "LinearityStep": "run",
    "JumpStep": "run",
    "RampFitStep": "run",
    "GainScaleStep": "run",
    "hot_pixel_map": "None",
    "superbias_method": "crds",   # NIRSpec-only option; inert for SOSS
    # Set per visit by write_soss_dms_config (subarray-shaped model).
    "soss_background_file": "None",
    "oof_method": "scale-achromatic",
    # None: exoTEDRF estimates the white light curve from the data.
    "soss_timeseries": "None",
    "soss_timeseries_o2": "None",  # only used by 'scale-chromatic'
    "outlier_maps": "None",
    "soss_inner_mask_width": 40,
    "soss_outer_mask_width": 70,
    "nirspec_mask_width": 16,     # NIRSpec only; key is read regardless
    "miri_drop_groups": 12,
    "flag_up_ramp": False,
    "jump_threshold": 15,
    "flag_in_time": True,
    "time_jump_threshold": 10,
    "stage1_kwargs": {},
    # --- Stage 2 ---
    "AssignWCSStep": "run",
    "Extract2DStep": "skip",      # NIRSpec only
    "SourceTypeStep": "run",
    "WaveCorrStep": "skip",       # NIRSpec only
    "FlatFieldStep": "run",       # SOSS
    "BackgroundStep": "run",      # SOSS: scaled zodiacal background model
    "OneOverFStep_int": "skip",
    "BadPixStep": "run",
    "PCAReconstructStep": "skip",  # diagnostic only; crashes with sklearn >= 1.3
    "TracingStep": "run",
    "miri_trace_width": 20,
    "miri_background_width": 14,
    "miri_background_method": "median",
    "space_outlier_threshold": 15,
    "time_outlier_threshold": 10,
    "pca_components": 10,
    "remove_components": "None",
    "generate_lc": True,          # exoTEDRF SOSS default
    "smoothing_scale": "None",
    # Not every programme took an F277W exposure, so no order-0 mask
    # anywhere: uniform beats better-for-some.
    "generate_order0_mask": False,
    "f277w": "None",
    "stage2_kwargs": {},
    # --- Stage 3 ---
    "extract_method": "box",
    "extract_width": 30,          # fixed survey-wide; open item 1
    "extract_width_soss2": "None",  # order 2 uses the order-1 width
    "soss_specprofile": "None",   # ATOCA only
    "deepframe": "None",
    "stage3_kwargs": {},
    # --- General ---
    "save_results": True,
    "force_redo": False,
    "baseline_ints": [50, -50],   # replaced per visit
    "centroids": "None",
    "do_plots": True,
}


def soss_background_for_subarray(
    model256_path: str | os.PathLike[str],
    subarray: str,
    substrt2: int,
    out_path: str | os.PathLike[str],
) -> Path:
    """Write the background model for one SOSS subarray.

    ``model256_path`` is STScI's SUBSTRIP256 model (256 x 2048, DMS
    orientation). SUBSTRIP256 visits get it unchanged; SUBSTRIP96 visits
    get the 96 rows the subarray covers, located from the uncal header's
    ``SUBSTRT2`` and checked against ``SOSS_SUBARRAYS`` so an unexpected
    readout stops here instead of subtracting the wrong rows.
    """
    import numpy as np

    if subarray not in SOSS_SUBARRAYS:
        raise ValueError(
            f"Subarray {subarray!r} is not in the Patchwork II SOSS definition "
            f"({', '.join(SOSS_SUBARRAYS)})."
        )
    nrows, expected_start = SOSS_SUBARRAYS[subarray]
    if int(substrt2) != expected_start:
        raise ValueError(
            f"{subarray} header SUBSTRT2={substrt2}, expected {expected_start}."
        )
    model = np.load(model256_path)
    full_rows, full_start = SOSS_SUBARRAYS["SUBSTRIP256"]
    if model.shape != (full_rows, SOSS_DETECTOR_COLUMNS):
        raise ValueError(
            f"Background model has shape {model.shape}; expected the SUBSTRIP256 "
            f"model ({full_rows}, {SOSS_DETECTOR_COLUMNS})."
        )
    offset = int(substrt2) - full_start
    sliced = model[offset:offset + nrows]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, sliced)
    return out


def write_soss_dms_config(
    config_path: str | os.PathLike[str],
    *,
    input_dir: str,
    crds_cache_path: str,
    run_stages: list[int],
    soss_background_file: str,
    st_teff: float | None = None,
    st_logg: float | None = None,
    st_met: float | None = None,
    planet_letter: str = "b",
    output_tag: str = "",
    baseline_ints: list[int] | None = None,
    overrides: dict[str, Any] | None = None,
) -> Path:
    """Write an exoTEDRF run_DMS YAML from the frozen Patchwork II SOSS config.

    ``soss_background_file`` is required: BackgroundStep runs and needs a
    model shaped like the visit's subarray (``soss_background_for_subarray``).
    ``overrides`` is for debugging single targets only, never survey runs.
    """
    if not soss_background_file or str(soss_background_file) == "None":
        raise ValueError(
            "soss_background_file is required: BackgroundStep runs in the "
            "Patchwork II SOSS config."
        )
    config = dict(PATCHWORK_SOSS_CONFIG)
    config.update(
        {
            "crds_cache_path": crds_cache_path,
            "input_dir": input_dir,
            "filter_detector": SOSS_FILTER,
            "soss_background_file": str(soss_background_file),
            "st_teff": st_teff if st_teff is not None else "None",
            "st_logg": st_logg if st_logg is not None else "None",
            "st_met": st_met if st_met is not None else "None",
            "planet_letter": planet_letter,
            "output_tag": output_tag,
            "run_stages": run_stages,
        }
    )
    if baseline_ints is not None:
        config["baseline_ints"] = list(baseline_ints)
    if overrides:
        config.update(overrides)

    lines = [
        "# Auto-generated by aster_toolkit.data_reduction.soss",
        f"# Patchwork II SOSS config version {PATCHWORK_SOSS_CONFIG_VERSION} (DRAFT)",
        f"# CRDS context (set via environment): {CRDS_CONTEXT}",
    ]
    for key, value in config.items():
        lines.append(f"{key} : {_yaml_scalar(value)}")

    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


# Every key the G395H config emits is one run_DMS.py may read; the SOSS
# config must emit them all too (see the optimizer-branch KeyError history
# in tests/scripts/test_data_reduction.py).
assert set(PATCHWORK_G395H_CONFIG) <= set(PATCHWORK_SOSS_CONFIG), (
    sorted(set(PATCHWORK_G395H_CONFIG) - set(PATCHWORK_SOSS_CONFIG))
)
