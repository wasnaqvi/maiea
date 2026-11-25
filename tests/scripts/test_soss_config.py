"""Patchwork II NIRISS/SOSS frozen config (draft). No network, no exoTEDRF."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aster_toolkit.data_reduction.exotedrf import PATCHWORK_G395H_CONFIG  # noqa: E402
from aster_toolkit.data_reduction.soss import (  # noqa: E402
    PATCHWORK_SOSS_CONFIG,
    PATCHWORK_SOSS_CONFIG_VERSION,
    SOSS_ORDERS_USED,
    soss_background_for_subarray,
    write_soss_dms_config,
)


def test_version_is_draft():
    # 0.x = no survey products; promoting to 1.0 is a deliberate edit here.
    assert PATCHWORK_SOSS_CONFIG_VERSION == "0.1"


def test_frozen_values():
    c = PATCHWORK_SOSS_CONFIG
    assert c["observing_mode"] == "NIRISS/SOSS"
    assert c["extract_method"] == "box"
    assert c["extract_width"] == 30
    assert c["extract_width"] != "optimize"
    assert c["oof_method"] == "scale-achromatic"
    assert c["OneOverFStep_int"] == "skip"
    assert c["PCAReconstructStep"] == "skip"
    assert c["generate_order0_mask"] is False
    assert SOSS_ORDERS_USED == (1,)
    # SOSS-specific steps on, NIRSpec-only steps off
    for step in ("RefPixStep", "FlatFieldStep", "BackgroundStep"):
        assert c[step] == "run", step
    for step in ("Extract2DStep", "WaveCorrStep"):
        assert c[step] == "skip", step


def test_shared_choices_match_g395h():
    # Patchwork II applies the G395H detection thresholds to SOSS unchanged.
    for key in ("flag_up_ramp", "jump_threshold", "flag_in_time",
                "time_jump_threshold", "space_outlier_threshold",
                "time_outlier_threshold", "oof_method", "extract_method"):
        assert PATCHWORK_SOSS_CONFIG[key] == PATCHWORK_G395H_CONFIG[key], key


def test_emits_every_key_run_dms_reads():
    # The G395H config carries every key run_DMS.py dereferences
    # (pinned in test_data_reduction.py); SOSS must too.
    missing = set(PATCHWORK_G395H_CONFIG) - set(PATCHWORK_SOSS_CONFIG)
    assert not missing, sorted(missing)


def test_written_config(tmp_path):
    path = write_soss_dms_config(
        tmp_path / "run_DMS.yaml", input_dir="/data", crds_cache_path="/crds",
        run_stages=[1, 2, 3], soss_background_file="/bkg/model96.npy",
        baseline_ints=[120, -120],
    )
    text = path.read_text()
    assert "Patchwork II SOSS config version 0.1 (DRAFT)" in text
    assert "filter_detector : 'CLEAR'" in text
    assert "soss_background_file : '/bkg/model96.npy'" in text
    assert "baseline_ints : [120, -120]" in text
    for key in ("extract_width_soss2", "deepframe", "run_stages", "st_teff",
                "planet_letter"):
        assert f"{key} : " in text, key
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load(text)
    assert cfg["extract_width"] == 30
    assert cfg["observing_mode"] == "NIRISS/SOSS"


def test_background_required(tmp_path):
    with pytest.raises(ValueError, match="soss_background_file"):
        write_soss_dms_config(
            tmp_path / "run_DMS.yaml", input_dir="/data", crds_cache_path="/crds",
            run_stages=[1, 2, 3], soss_background_file="None",
        )


class TestBackgroundForSubarray:
    def _model(self, tmp_path):
        model = np.arange(256)[:, None] * np.ones((1, 2048))  # value = row index
        path = tmp_path / "model_background256.npy"
        np.save(path, model)
        return path

    def test_substrip256_unchanged(self, tmp_path):
        out = soss_background_for_subarray(
            self._model(tmp_path), "SUBSTRIP256", 1793, tmp_path / "o.npy")
        bkg = np.load(out)
        assert bkg.shape == (256, 2048)
        assert bkg[0, 0] == 0 and bkg[-1, 0] == 255

    def test_substrip96_rows(self, tmp_path):
        out = soss_background_for_subarray(
            self._model(tmp_path), "SUBSTRIP96", 1803, tmp_path / "o.npy")
        bkg = np.load(out)
        assert bkg.shape == (96, 2048)
        assert bkg[0, 0] == 10 and bkg[-1, 0] == 105

    def test_unexpected_substrt2_refused(self, tmp_path):
        with pytest.raises(ValueError, match="SUBSTRT2"):
            soss_background_for_subarray(
                self._model(tmp_path), "SUBSTRIP96", 1800, tmp_path / "o.npy")

    def test_unknown_subarray_refused(self, tmp_path):
        with pytest.raises(ValueError, match="not in the Patchwork II"):
            soss_background_for_subarray(
                self._model(tmp_path), "FULL", 1, tmp_path / "o.npy")

    def test_wrong_model_shape_refused(self, tmp_path):
        path = tmp_path / "bad.npy"
        np.save(path, np.zeros((96, 2048)))
        with pytest.raises(ValueError, match="shape"):
            soss_background_for_subarray(path, "SUBSTRIP96", 1803, tmp_path / "o.npy")
