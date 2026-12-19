"""Equilibrium vs photochemistry: the pure-numpy parts of
scripts/platon/photochem_grid.py and photochem_spectra.py (no Photochem,
no PLATON needed)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "platon"))
import photochem_grid as pg  # noqa: E402
import photochem_spectra as ps  # noqa: E402


def test_profile_is_radiative_above_and_adiabatic_below():
    P = np.logspace(3, -8, 300)
    T, P_rcb = pg.guillot_rc_profile(P, 567.0, 11.1, 100.0)
    assert np.isfinite(P_rcb) and 1.0 < P_rcb < 1e3
    lnT, lnP = np.log(T[::-1]), np.log(P[::-1])
    grad = np.diff(lnT) / np.diff(lnP)
    deep = P[::-1][1:] > 2 * P_rcb
    assert np.allclose(grad[deep], pg.GRAD_AD, atol=1e-6)
    assert np.all(grad <= pg.GRAD_AD + 1e-9)
    # the upper atmosphere is near the Guillot skin value, not the adiabat
    assert 0.8 * 567 < T[-1] < 1.0 * 567


def test_hotter_interior_means_shallower_boundary_and_hotter_deep_layers():
    P = np.logspace(3, -8, 300)
    T1, rcb1 = pg.guillot_rc_profile(P, 567.0, 11.1, 100.0)
    T3, rcb3 = pg.guillot_rc_profile(P, 567.0, 11.1, 300.0)
    assert rcb3 < rcb1
    i10 = np.argmin(abs(P - 10.0))
    assert T3[i10] > T1[i10] + 100
    # T_int does not touch the photosphere probed by G395H (~1 mbar)
    i = np.argmin(abs(P - 1e-3))
    assert abs(T3[i] - T1[i]) < 0.03 * T1[i]


def test_profile_never_below_platon_grid():
    T, _ = pg.guillot_rc_profile(np.logspace(3, -8, 50), 120.0, 10.0, 30.0)
    assert T.min() >= pg.T_MIN


def test_grid_ids_unique_and_uv_off_only_at_one_kzz():
    pts = pg.grid_points()
    ids = [p["id"] for p in pts]
    assert len(ids) == len(set(ids)) == 48
    off = [p for p in pts if not p["uv"]]
    assert {p["logKzz"] for p in off} == {pg.LOGKZZ_NO_UV}
    assert pg.model_id(2.0, 9.0, 100.0, False) == "Z+2.0_K9.0_T100_noUV"


@pytest.mark.parametrize("name,host", [("TOI-270 d", "TOI-270"), ("TOI-836.01", "TOI-836"),
                                       ("TOI-4336 A b", "TOI-4336 A"), ("GJ 1214 b", "GJ 1214")])
def test_host_names(name, host):
    assert pg.host_name(name) == host


def test_chi2_offset_recovers_a_detector_offset():
    rng = np.random.default_rng(1)
    model = 1e-3 + 1e-5 * np.sin(np.linspace(0, 6, 40))
    data = model.copy()
    data[20:] -= 4e-5                     # NRS2 data low = model offset of -40 ppm
    w = np.full(40, 1.0 / (1e-5) ** 2)
    chi2, off = ps.chi2_offset(model, data, w, (20, 40))
    assert chi2 == pytest.approx(0.0, abs=1e-9)
    assert off == pytest.approx(-4e-5)
    # no NRS2 segment: no offset
    chi2, off = ps.chi2_offset(model, data, w, (0, 0))
    assert off == 0.0 and chi2 > 100


def test_abundances_interpolated_in_log_and_held_beyond_the_model():
    model = dict(pressure_bar=np.array([1e2, 1.0, 1e-2, 1e-4]),
                 species=np.array(["H2O", "SO2", "XYZ"]),
                 mix=np.array([[1e-2, 1e-2, 1e-4, 1e-4], [0, 1e-8, 1e-6, 1e-6], [1, 1, 1, 1]]),
                 mix_eq=np.zeros((3, 4)))
    P_pa = np.array([1e-3, 1.0, 1e4, 1e5, 1e7, 1e8])
    ab = ps.platon_abundances(model, "diseq", {"H2O", "SO2"}, P_pa)
    assert set(ab) == {"H2O", "SO2"}        # unknown species dropped
    assert ab["H2O"][0] == pytest.approx(1e-4)   # above the top: held
    assert ab["H2O"][-1] == pytest.approx(1e-2)  # below the bottom: held
    assert ab["SO2"][2] == pytest.approx(1e-7, rel=1e-6)   # 0.01 bar: log midpoint
    assert ps.platon_abundances(model, "eq", {"H2O"}, P_pa) == {}


def _fits():
    def rec(logZ, kzz, uv, chi_eq, chi_d, deck_eq="clear", deck_d="clear"):
        return dict(params=dict(logZ=logZ, logKzz=kzz, Tint=100.0, uv=uv, converged=True),
                    eq=dict(chi2=chi_eq, chi2_clear=chi_eq + (5 if deck_eq != "clear" else 0),
                            best_deck=deck_eq),
                    diseq=dict(chi2=chi_d, chi2_clear=chi_d, best_deck=deck_d))
    return {"a": rec(0.0, 9.0, True, 60.0, 80.0),
            "b": rec(2.0, 9.0, True, 50.0, 40.0, deck_eq="-3"),
            "c": rec(2.0, 9.0, False, 60.0, 45.0)}


def test_bic_comparison_counts_the_deck_and_the_kzz_axis():
    n = 51
    c = ps.compare(_fits(), n, [0.0, 2.0])
    e, d = c["best"]["eq"], c["best"]["diseq"]
    assert e["model"] == "b" and e["k"] == ps.K_EQ + 1
    assert d["model"] == "b" and d["k"] == ps.K_DISEQ
    assert c["best"]["delta_bic"] == pytest.approx(
        (40 + 5 * math.log(n)) - (50 + 5 * math.log(n)))
    # clear only: the eq deck no longer helps
    assert c["clear"]["eq"]["chi2"] == 55.0
    # per metallicity
    assert c["per_logZ"]["+0.0"]["delta_bic"] == pytest.approx(20 + math.log(n))
    # photolysis on vs off at the UV-off Kzz
    assert c["photolysis"]["delta_bic"] == pytest.approx(-5.0)


def test_unconverged_models_do_not_count_as_photochemistry():
    fits = _fits()
    fits["b"]["params"]["converged"] = False
    c = ps.compare(fits, 51, [0.0, 2.0])
    assert c["best"]["diseq"]["model"] == "a"
    assert c["per_logZ"]["+2.0"]["diseq"] is None
    # its equilibrium abundances still count
    assert c["best"]["eq"]["model"] == "b"


ROW = dict(pl_name="GJ 1214 b", rp_rearth="2.74", mp_mearth="8.17", rstar_rsun="0.215",
           teff_k="3250", a_au="0.0149")


def _save(d, mid, converged):
    np.savez(d / f"{mid}.npz", converged=converged)


def test_unconverged_lists_only_models_short_of_steady_state(tmp_path):
    d = tmp_path / "GJ_1214_b"
    d.mkdir()
    _save(d, "Z+0.0_K7.0_T100", True)
    _save(d, "Z+1.0_K7.0_T100", False)
    _save(d, "Z+2.0_K9.0_T100_noUV", False)
    assert pg.unconverged("GJ_1214_b", tmp_path) == ["Z+1.0_K7.0_T100", "Z+2.0_K9.0_T100_noUV"]
    assert pg.unconverged("TOI_270_d", tmp_path) == []


def test_partial_run_updates_grid_record_instead_of_replacing_it(tmp_path):
    import json
    d = tmp_path / "GJ_1214_b"
    d.mkdir()
    points = pg.grid_points(pg.LOGZ_GRID, pg.LOGKZZ_GRID, pg.TINT_GRID, pg.LOGKZZ_NO_UV)
    a, b = points[0], points[1]
    (d / "grid.json").write_text(json.dumps(dict(
        grid=[a, b], results=[dict(id=a["id"], status="converged"),
                              dict(id=b["id"], status="time limit")])))
    _save(d, b["id"], False)
    # b's file exists and force is off, so nothing runs: Photochem is not needed
    pg.run_planet(ROW, [b], tmp_path, workers=1, force=False)
    rec = json.loads((d / "grid.json").read_text())
    assert {p["id"] for p in rec["grid"]} == {a["id"], b["id"]}
    status = {r["id"]: r["status"] for r in rec["results"]}
    assert status == {a["id"]: "converged", b["id"]: "exists"}
