"""Tests for scripts/patchwork/pca_muting_test.py (PCA muting injection test).

Synthetic calints only: no juliet, no network.

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/scripts/test_pca_muting.py -q
"""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "patchwork"))

import pca_muting_test as M  # noqa: E402
from aster_toolkit.data_reduction.lightcurves import pca_regressors  # noqa: E402

NINT, NROW, NCOL = 400, 12, 160


def _cube(seed=0):
    """A trace with a jittering position and width, plus photon noise."""
    rng = np.random.default_rng(seed)
    y = np.arange(NROW)[None, :, None]
    pos = 6.0 + 0.05 * np.sin(np.arange(NINT) / 37.0) + 0.01 * rng.standard_normal(NINT)
    wid = 1.5 + 0.02 * np.cos(np.arange(NINT) / 53.0)
    prof = np.exp(-0.5 * ((y - pos[:, None, None]) / wid[:, None, None]) ** 2)
    sed = np.linspace(2.0, 1.0, NCOL)[None, None, :]
    cube = 1e4 * prof * sed
    return cube + np.sqrt(cube) * rng.standard_normal(cube.shape)


def _transit():
    t = np.arange(NINT)
    return ((t > 150) & (t < 250)).astype(float)


def _write_calints(tmp_path, cube):
    from astropy.io import fits
    paths = []
    for k, part in enumerate(np.array_split(cube, 2)):
        p = tmp_path / f"seg{k}_nrs1_calints.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(part, name="SCI")]).writeto(p)
        paths.append(str(p))
    return paths


def test_survey_construction_reproduces_pca_regressors(tmp_path):
    cube = _cube()
    paths = _write_calints(tmp_path, cube)
    np.testing.assert_allclose(M.relative_pixel_pcs(cube), pca_regressors(paths), atol=1e-10)


def test_all_integration_basis_equals_survey():
    cube = _cube()
    full = M.relative_pixel_pcs(cube)
    basis = M.relative_pixel_pcs(cube, basis=np.ones(NINT, dtype=bool))
    # Same subspace; components agree up to sign.
    for k in range(full.shape[1]):
        assert abs(np.corrcoef(full[:, k], basis[:, k])[0, 1]) > 0.999


def test_a_grey_transit_leaves_the_components_unchanged():
    # Relative pixel flux divides by the total, so a wavelength-independent
    # dip cancels exactly: PCA muting can only ever be a chromatic effect.
    cube = _cube()
    grey = cube * (1.0 - 0.01 * _transit())[:, None, None]
    np.testing.assert_allclose(M.relative_pixel_pcs(grey), M.relative_pixel_pcs(cube),
                               atol=1e-8)


def test_a_chromatic_transit_reaches_the_components():
    cube = _cube()
    wave = np.linspace(2.9, 3.7, NCOL)
    dd = M.band_profile(wave, "NRS1", 0.02)
    injected = cube * (1.0 - dd[None, None, :] * _transit()[:, None, None])
    before = M.relative_pixel_pcs(cube)
    after = M.relative_pixel_pcs(injected)
    T = _transit() - _transit().mean()
    gain = max(abs(np.corrcoef(after[:, k], T)[0, 1]) - abs(np.corrcoef(before[:, k], T)[0, 1])
               for k in range(after.shape[1]))
    assert gain > 0.3


def test_band_profile_peaks_at_the_band_and_is_finite():
    wave = np.array([np.nan, 3.0, 3.32, 3.6])
    dd = M.band_profile(wave, "NRS1", 1e-4)
    assert dd[0] == 0.0 and np.argmax(dd) == 2 and dd[2] == pytest.approx(1e-4)


def test_read_priors_parses_fixed_and_lists(tmp_path):
    p = tmp_path / "priors.dat"
    p.write_text("t0_p1   fixed   2459965.4694\n"
                 "q1_NRS1 truncatednormal 0.1,0.1,0.0,1.0\n"
                 "theta0_NRS1 uniform -0.1,0.1\n")
    pr = M.read_priors(p)
    assert pr["t0_p1"] == {"distribution": "fixed", "hyperparameters": 2459965.4694}
    assert pr["q1_NRS1"]["hyperparameters"] == [0.1, 0.1, 0.0, 1.0]
    assert pr["theta0_NRS1"]["hyperparameters"] == [-0.1, 0.1]
