"""The settings a ground-state run hands to TeNPy, written out in full.

A default that moves in ``chi_ramp``, ``ichi_ramp``, ``Schedule`` or the TeNPy backend changes one of these
dictionaries, also where every energy of the other tests still agrees. TeNPy's engine is replaced by a class that
stops the run and keeps the options it was given, so nothing is computed.

TeNPy counts a sweep once it is done and stops when the count exceeds ``max_sweeps``: a schedule of n bond dimensions
(one per sweep) runs with max_sweeps = n - 1. ``max_hours`` is in hours, ``Schedule.stop_after_s`` in seconds."""
import copy
import math

import pytest

from dmrg_suite import lattice as L, model as M, run
from dmrg_suite.backends import Schedule, ichi_ramp, tenpy_backend

pytestmark = [pytest.mark.tier0, pytest.mark.engines("tenpy")]


class Stopped(Exception):
    """Raised where TeNPy's engine would start; ``args[0]``: the options it was given."""


class Engine:
    def __init__(self, psi, model, options, **kw):
        raise Stopped(options)


@pytest.fixture
def options(monkeypatch):
    """options(spec, schedule): what TeNPy's engine is given by ``run.ground_state``."""
    monkeypatch.setattr(tenpy_backend, "_dmrg_engine", lambda orthogonal: Engine)       # finite MPS
    monkeypatch.setattr(tenpy_backend, "_logged_engine", lambda: Engine)                # infinite MPS

    def given(spec, schedule=None):
        with pytest.raises(Stopped) as stop:
            run.ground_state(spec, "tenpy", schedule)
        return stop.value.args[0]
    return given


def chain():
    return M.j_xxz(L.chain(4), (1.0,), 1.0)


# ---- finite MPS ---------------------------------------------------------------------------------------------------
def test_finite_default_ramp(options):
    """No schedule given: ``chi_ramp(256)``."""
    assert options(chain()) == {
        "trunc_params": {"chi_max": 256, "svd_min": 1e-12},
        "chi_list": {0: 32, 1: 64, 2: 128, 3: 256, 4: 256, 5: 256, 6: 256},
        "mixer": True, "mixer_params": {"amplitude": 1e-5, "decay": 1.0, "disable_after": 4},
        "max_sweeps": 6, "min_sweeps": 6, "max_E_err": 0.0, "max_S_err": 0.0,
        "lanczos_params": {"E_tol": 1e-10}, "max_trunc_err": None, "chi_list_reactivates_mixer": False}


FINITE_NO_MIXER = {
    "trunc_params": {"chi_max": 16, "svd_min": 1e-12}, "chi_list": {0: 8, 1: 16, 2: 16},
    "mixer": None, "mixer_params": {"amplitude": 1e-5, "decay": 1.0, "disable_after": 1},
    "max_sweeps": 2, "min_sweeps": 2, "max_E_err": 0.0, "max_S_err": 0.0,
    "lanczos_params": {"E_tol": 1e-10}, "max_trunc_err": None, "chi_list_reactivates_mixer": False}


def test_finite_mixer_off(options):
    assert options(chain(), Schedule(chi=[8, 16, 16])) == FINITE_NO_MIXER


def test_finite_wall_time_budget(options):
    assert options(chain(), Schedule(chi=[8, 16, 16], stop_after_s=1800)) == {**FINITE_NO_MIXER, "max_hours": 0.5}


# ---- infinite MPS -------------------------------------------------------------------------------------------------
def test_infinite_default_ramp(options):
    assert options(M.xxz_chain_infinite(2), ichi_ramp([16, 32])) == {
        "trunc_params": {"chi_max": 32, "svd_min": 1e-12},
        "chi_list": {**{k: 16 for k in range(10)}, **{k: 32 for k in range(10, 30)}},
        "mixer": True, "mixer_params": {"amplitude": 1e-5, "decay": 1.0, "disable_after": 20},
        "max_sweeps": 29, "min_sweeps": 29, "max_E_err": 0.0, "max_S_err": 0.0,
        "lanczos_params": {"E_tol": 1e-10}, "max_trunc_err": None, "chi_list_reactivates_mixer": False}


def test_infinite_mixer_off(options):
    assert options(M.xxz_chain_infinite(2), Schedule(chi=[8, 16, 16])) == {
        "trunc_params": {"chi_max": 16, "svd_min": 1e-12}, "chi_list": {0: 8, 1: 16, 2: 16},
        "mixer": None, "mixer_params": {"amplitude": 1e-5, "decay": 1.0, "disable_after": 1},
        "max_sweeps": 2, "min_sweeps": 2, "max_E_err": 0.0, "max_S_err": 0.0,
        "lanczos_params": {"E_tol": 1e-10}, "max_trunc_err": None, "chi_list_reactivates_mixer": False}


def test_infinite_stop_rule_and_multiplets(options):
    """``E_tol`` alone: at least the sweeps below the last bond dimension run, and the entropy is no condition."""
    sch = Schedule(chi=[8] * 3 + [16] * 5, E_tol=1e-9, degeneracy_tol=1e-8, check_every=4)
    assert options(M.xxz_chain_infinite(2), sch) == {
        "trunc_params": {"chi_max": 16, "svd_min": 1e-12, "degeneracy_tol": 1e-8},
        "chi_list": {0: 8, 1: 8, 2: 8, 3: 16, 4: 16, 5: 16, 6: 16, 7: 16},
        "mixer": None, "mixer_params": {"amplitude": 1e-5, "decay": 1.0, "disable_after": 1},
        "max_sweeps": 7, "min_sweeps": 3, "max_E_err": 1e-9, "max_S_err": math.inf, "N_sweeps_check": 4,
        "lanczos_params": {"E_tol": 1e-10}, "max_trunc_err": None, "chi_list_reactivates_mixer": False}


def test_infinite_raw_options_unchanged(options):
    """``raw_options`` go to TeNPy as they are: no field of the schedule is added, and the caller's dictionary stays."""
    want = {"trunc_params": {"chi_max": 20, "svd_min": 1e-9}, "chi_list": {0: 10, 4: 20}, "mixer": False,
            "max_sweeps": 8, "N_sweeps_check": 2, "lanczos_params": {"N_max": 5}}
    raw = copy.deepcopy(want)
    sch = Schedule(chi=[64] * 4, mixer_sweeps=2, E_tol=1e-9, degeneracy_tol=1e-8, check_every=4, raw_options=raw)
    assert options(M.xxz_chain_infinite(2), sch) == want
    assert raw == want
