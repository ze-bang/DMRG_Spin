"""Tier 0: lattice counts and the alias check, ModelSpec round trip and symmetry checks, the block2 convention
regressions, every installed backend against ED, cross-backend agreement, threading guards, provenance, the command
line, and a 64-site chain from a Neel start. Rows that need an engine that is not installed are skipped."""
import contextlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dmrg_suite import ed, lattice as L, model as M, provenance, run
from dmrg_suite.backends import Schedule, Unsupported, available_backends, chi_ramp, get_backend

pytestmark = pytest.mark.tier0
TOL = 1e-9
HAVE = available_backends()


def needs(*backends):
    missing = [b for b in backends if b not in HAVE]
    return pytest.mark.skipif(bool(missing), reason=f"needs {', '.join(missing)} installed")


any_backend = pytest.mark.skipif(not HAVE, reason="needs tenpy or block2 installed")


# ---- lattice ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind,z,plaq", [
    ("square", (4, 4, 4), {"square": 1}),
    ("triangular", (6, 6, 6), {"triangle": 2}),
    ("honeycomb", (3, 6, 3), {"hexagon": 0.5}),
    ("kagome", (4, 4, 6), {"triangle": 2 / 3, "hexagon": 1 / 3}),
])
def test_lattice_counts_torus(kind, z, plaq):
    lat = L.build(kind, 6, 6, "torus", nshells=3)
    assert [lat.coordination(k) for k in (1, 2, 3)] == list(z)
    for k, per_site in plaq.items():
        assert len(lat.plaquettes[k]) == round(per_site * lat.N)
    for perm in lat.translations.values():       # translations map bonds onto bonds
        assert sorted(perm) == list(range(lat.N))
        b = {tuple(sorted(x)) for x in lat.bonds[1]}
        assert {tuple(sorted((perm[i], perm[j]))) for i, j in b} == b


def test_lattice_open_and_cylinder_counts():
    lat = L.triangular(6, 4, "cylinder")          # YC4: per column 4 vertical + 4 + 4 diagonal bonds
    assert len(lat.bonds[1]) == 6 * 4 + 5 * 8                  # a2; a1 and a1 - a2
    assert len(lat.bonds[2]) == 5 * 4 + 4 * 4 + 5 * 4          # a1 + a2; 2 a1 - a2; a1 - 2 a2
    assert L.chain(10).bonds[1] == [(i, i + 1) for i in range(9)]
    assert len(L.square(4, 3, "open").bonds[1]) == 3 * 3 + 4 * 2
    assert lat.momenta()["Ty"][1] == pytest.approx(np.pi / 2)


def test_chain_shells_are_along_the_chain():
    """Regression (2026-12-03): chains took their shells from the square lattice (shell 2 at sqrt 2), so an open
    chain had no shell-2 bonds and j_xxz(chain(L), (J1, J2)) dropped J2. Shell k is at distance k: L - k bonds
    open, L on a ring; the J1-J2 terms equal the explicit bond list's; a one-shell chain records the same lattice as
    before (so its spec hash is unchanged); a chain is one row."""
    lat = L.chain(10, nshells=3)
    assert lat.radii == pytest.approx([1.0, 2.0, 3.0])
    assert [lat.bonds[k] for k in (1, 2, 3)] == [[(i, i + k) for i in range(10 - k)] for k in (1, 2, 3)]
    assert len(L.chain(10, nshells=2).bonds[2]) == 8
    ring = L.chain(10, "ring", nshells=2)
    assert ring.radii == pytest.approx([1.0, 2.0]) and [len(ring.bonds[k]) for k in (1, 2)] == [10, 10]
    t, _ = M.canonical_terms(M.j_xxz(L.chain(10), (1.0, 0.25), 1.0))
    bonds = [(i, i + 1, 1.0) for i in range(9)] + [(i, i + 2, 0.25) for i in range(8)]
    ref, _ = M.canonical_terms(M.bond_list(10, bonds))
    assert [k for _, k in t] == [k for _, k in ref]
    assert np.allclose([c for c, _ in t], [c for c, _ in ref], rtol=0, atol=1e-14)
    assert L.chain(10, nshells=1).summary() == {"kind": "chain", "Lx": 10, "Ly": 1, "boundary": "open",
                                                  "order": "column", "N": 10, "nshells": 1, "radii": [1.0],
                                                  "nbonds": {"1": 9}, "aliased": False}
    for Ly, bc in ((2, "open"), (1, "cylinder"), (1, "torus")):
        with pytest.raises(ValueError):
            L.build("chain", 6, Ly, bc)


def test_alias_refused():
    with pytest.raises(L.AliasError):
        L.triangular(4, 4, "cylinder", nshells=3)     # 2 a2 and -2 a2 reach the same site on YC4
    with pytest.raises(L.AliasError):
        L.square(4, 2, "cylinder", nshells=1)
    lat = L.square(4, 2, "cylinder", nshells=1, allow_alias=True)
    assert lat.aliases


# ---- model ------------------------------------------------------------------------------------------------------
def test_modelspec_roundtrip_and_hash():
    spec = M.j_xxz(L.triangular(3, 4), (1.0, 0.2), 0.7)
    again = M.ModelSpec.from_json(spec.to_json())
    assert again.to_json() == spec.to_json() and again.hash() == spec.hash()
    assert spec.symmetry == ["U1:Sz"]
    spec2 = M.j_xxz(L.triangular(3, 4), (1.0, 0.2), 0.7 + 1e-7)
    assert spec2.hash() != spec.hash()


def test_canonical_expands_sx_sy():
    s = M.ModelSpec(N=2, terms=[(1.0, (("Sx", 0), ("Sx", 1))), (1.0, (("Sy", 0), ("Sy", 1)))])
    terms, c = M.canonical_terms(s)
    d = {ops: v for v, ops in terms}
    assert d == {(("Sp", 0), ("Sm", 1)): pytest.approx(0.5), (("Sm", 0), ("Sp", 1)): pytest.approx(0.5)}


def test_symmetry_checks():
    field_x = M.ModelSpec(N=4, terms=M.ss_terms(0, 1) + [(0.3, (("Sx", 2),))], symmetry=["U1:Sz"])
    with pytest.raises(M.SymmetryError):
        M.check_symmetry(field_x, "U1:Sz")
    xxz = M.j_xxz(L.chain(6), (1.0,), 0.5)
    with pytest.raises(M.SymmetryError):            # not declared
        M.check_symmetry(xxz, "SU2")
    xxz.symmetry.append("SU2")
    with pytest.raises(M.SymmetryError):            # declared but false
        M.check_symmetry(xxz, "SU2")


def test_su2_numerical():
    heis = M.j_xxz(L.triangular(2, 4), (1.0, 0.3), 1.0)   # 8 sites
    assert ed.s2_commutator_norm(heis) < 1e-10
    assert ed.s2_commutator_norm(M.j_xxz(L.triangular(2, 4), (1.0, 0.3), 0.5)) > 1e-3


# ---- backends against ED ----------------------------------------------------------------------------------------
def _claims(spec):
    return run.claims(spec)


@any_backend
@pytest.mark.parametrize("Lc", [8, 12, 14])
def test_chains_against_ed(Lc):
    spec = M.j_xxz(L.chain(Lc), (1.0, 0.25), 1.0)
    rows = run.spec_gate(spec, tol=TOL, chi=128)
    expect = {("tenpy", "U1:Sz"), ("tenpy", "none"), ("block2", "U1:Sz"), ("block2", "SU2")}
    assert {(r["backend"], r["symmetry"]) for r in rows} == {p for p in expect if p[0] in HAVE}


@any_backend
def test_xxz_chain_sz1_sector():
    spec = M.j_xxz(L.chain(12), (1.0,), 0.5)
    E1 = ed.ground_state(spec, twoSz=2)[0]
    for be in HAVE:
        gs, _, _ = run.ground_state(spec, be, chi_ramp(64, chi0=16), symmetry="U1:Sz", sector=2)
        assert abs(gs.energy - E1) < TOL


@needs("tenpy")
def test_tenpy_starts_in_the_requested_sector():
    """Regression: TeNPy's U(1) spin-1/2 start states are the states asked for. Before the fix (0.1.0) every one was
    spin-flipped (``from_product_state`` read the charge-sorted indices in
    the unsorted basis): sector 2 S^z = s ran as -s and ``init`` lists ran reversed. A field along z makes sectors +2
    and -2 differ by 0.6, so a flipped run lands on the wrong energy."""
    spec = M.j_xxz(L.chain(8), (1.0,), 1.0)
    spec.terms += [(-0.3 + 0j, (("Sz", i),)) for i in range(8)]
    E = {s: float(ed.ground_state(spec, twoSz=s)[0]) for s in (2, -2)}
    assert E[2] < E[-2] - 0.5
    for s in (2, -2):
        gs, _, _ = run.ground_state(spec, "tenpy", chi_ramp(16, chi0=16, solver_tol=1e-12), symmetry="U1:Sz",
                                    sector=s)
        assert abs(gs.energy - E[s]) < TOL, (s, gs.energy, E)
        assert abs(np.sum(gs.psi.expectation_value("Sz")) - s / 2) < 1e-9
    # init lists, finite and infinite, U(1) and no symmetry: the product state is the one named
    be = get_backend("tenpy")
    start = [0.5] * 7 + [-0.5]
    for sp, sz in ((spec, start), (M.xxz_chain_infinite(4), [0.5, 0.5, -0.5, 0.5])):
        for sym in ("U1:Sz", None):
            mod, _ = be.build(sp, sym)
            psi = be._product_state(sp, mod, Schedule(chi=[4], init=sz), 0)
            assert np.allclose(psi.expectation_value("Sz"), sz), (sp.name, sym)
    gs, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[4], init=start, mixer=0.0), symmetry="U1:Sz",
                                sector=6)
    assert abs(np.sum(gs.psi.expectation_value("Sz")) - 3.0) < 1e-9


@needs("tenpy")
def test_tenpy_finite_run_truncated_above_1e4_returns():
    """Regression: a finite TeNPy run whose last sweep discards more than 1e-4 at some bond returns its truncated
    state with TeNPy's TenpyInconsistencyWarning. Before the fix TeNPy 1.1 raised TenpyInconsistencyError at the end
    of the run (its option ``max_trunc_err``, default 1e-4, which the iDMRG path already set to None) and the state
    and sweep record were lost. Case: the Heisenberg model on a 3 x 4 square-lattice cylinder (3 open columns of 4
    periodic rows, 12 sites) at chi 16; at chi 32 its last sweep discards 1.04e-4 (the reported case), at chi 16 more.
    (A 12-site open chain at chi 8 discards only 4.5e-6 and does not reach the check.)"""
    from tenpy.tools.misc import TenpyInconsistencyWarning
    spec = M.j_xxz(L.build("square", 3, 4, "cylinder", nshells=1), (1.0,), 1.0)
    E = ed.ground_state(spec, twoSz=0, k=2)
    sch = chi_ramp(16, chi0=16, final_sweeps=4)
    with pytest.warns(TenpyInconsistencyWarning, match="Maximum truncation error"):
        gs, _, _ = run.ground_state(spec, "tenpy", sch, symmetry="U1:Sz", sector=0)
    assert gs.sweeps[-1]["max_discarded_weight"] > 1e-4 and gs.sweeps[-1]["chi"] == 16
    assert len(gs.sweeps) == len(sch.chi) and not gs.extra["stopped_early"]
    assert E[0] - 1e-9 < gs.energy < E[0] + 0.05      # variational, a truncated state
    assert max(gs.psi.chi) == 16
    with pytest.warns(TenpyInconsistencyWarning, match="Maximum truncation error"):
        states, _ = run.excited(spec, "tenpy", sch, symmetry="U1:Sz", sector=0, n_states=2)
    assert len(states) == 2 and states[0].sweeps[-1]["max_discarded_weight"] > 1e-4
    assert E[0] - 1e-9 < states[0].energy < states[1].energy < E[1] + 0.05


_SWEEP_LINE = re.compile(r"(tenpy i?DMRG(?: state \d+)?) sweep (\d+)/(\d+): chi (\d+), (E|E/site) (\S+), dE (\S+), "
                         r"max discarded weight (\S+), S\(bond (\d+)\) (\S+), ([\d.]+) s(, check)?$")


def _progress(caplog):
    recs = [r for r in caplog.records if r.name == "dmrg_suite.backends.tenpy_backend"]
    return recs, [(r, _SWEEP_LINE.search(r.getMessage())) for r in recs if " sweep " in r.getMessage()]


@pytest.fixture
def no_env_log():
    """The tests below read the lines through pytest's root handler: undo DMRG_SUITE_LOG if the session set it. (A
    library without the switch, dmrg_suite 1.2.0 and earlier, has nothing to undo: its runs write no lines.)"""
    try:
        from dmrg_suite import _log
    except ImportError:
        yield
        return
    _log.configure_from_env("0")
    yield
    _log.configure_from_env()


@needs("tenpy")
def test_tenpy_finite_progress_line_per_sweep(caplog, no_env_log):
    """Regression (a long run wrote nothing until it returned): a finite TeNPy run writes, on the dmrg_suite logger, a
    start line, one INFO line per finished sweep, in order, and an end line; each sweep line carries that sweep's
    index, bond dimension and energy as recorded in gs.sweeps, the change from the line before, its discarded weight
    and the middle-bond entropy; the seconds add up to the run's wall time. Excited states write their own lines,
    energies without the shift. TeNPy's own logger stays at WARNING."""
    import logging
    spec = M.j_xxz(L.chain(12), (1.0,), 1.0)
    sch = chi_ramp(32, chi0=8, final_sweeps=3)
    with caplog.at_level(logging.INFO, logger="dmrg_suite"):
        gs, _, _ = run.ground_state(spec, "tenpy", sch, symmetry="U1:Sz", sector=0)
    recs, lines = _progress(caplog)
    assert recs, "the run wrote no progress line"
    assert "tenpy DMRG start: 12 sites" in recs[0].getMessage() and "tenpy DMRG done: " in recs[-1].getMessage()
    assert len(lines) == len(gs.sweeps) == len(sch.chi) and all(m for _, m in lines)
    for k, ((_, m), row) in enumerate(zip(lines, gs.sweeps)):
        assert m[1] == "tenpy DMRG" and int(m[2]) == row["sweep"] == k + 1 and int(m[3]) == len(sch.chi)
        assert int(m[4]) == row["chi"] and m[5] == "E" and abs(float(m[6]) - row["energy"]) < 1e-11
        assert abs(float(m[8]) - row["max_discarded_weight"]) <= 1e-3 * row["max_discarded_weight"] + 1e-300
        assert int(m[9]) == 6 and 0 < float(m[10]) < 2 and m[12] is None
        if k:
            assert abs(float(m[7]) - (row["energy"] - gs.sweeps[k - 1]["energy"])) < 1e-11 + 1e-3 * abs(float(m[7]))
    assert sorted(r.created for r in recs) == [r.created for r in recs]
    assert abs(sum(float(m[11]) for _, m in lines) - gs.wall_s) < 0.05 * len(lines) + 0.5
    assert logging.getLogger("tenpy").level == logging.WARNING
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dmrg_suite"):
        states, _ = run.excited(spec, "tenpy", sch, symmetry="U1:Sz", sector=0, n_states=2)
    _, lines = _progress(caplog)
    one = [m for _, m in lines if m[1] == "tenpy DMRG state 1"]
    assert len(lines) == 2 * len(sch.chi) and len(one) == len(sch.chi)
    assert abs(float(one[-1][6]) - states[1].energy) < 1e-11


@needs("tenpy")
def test_tenpy_idmrg_progress_line_per_sweep(caplog, no_env_log):
    """Regression (a long run wrote nothing until it returned): iDMRG writes one INFO line per finished sweep, not
    only per convergence check: here 12 sweeps checked every 3 give 12 lines, numbered 1 to 12; the lines of the 4
    checks ("check") carry the energies per site recorded in gs.sweeps, the others TeNPy's estimate from that sweep."""
    import logging
    spec = M.xxz_chain_infinite(2)
    sch = Schedule(chi=[16] * 6 + [32] * 6, mixer_sweeps=4, check_every=3)
    with caplog.at_level(logging.INFO, logger="dmrg_suite"):
        gs, _, _ = run.ground_state(spec, "tenpy", sch, symmetry="U1:Sz", sector=0)
    recs, lines = _progress(caplog)
    assert recs, "the run wrote no progress line"
    assert "tenpy iDMRG start: 2 sites per unit cell" in recs[0].getMessage()
    assert "tenpy iDMRG done: 12 sweeps" in recs[-1].getMessage()
    assert all(m for _, m in lines) and [int(m[2]) for _, m in lines] == list(range(1, 13))
    checks = [m for _, m in lines if m[12]]
    assert [int(m[2]) for m in checks] == [row["sweep"] for row in gs.sweeps] == [3, 6, 9, 12]
    for m, row in zip(checks, gs.sweeps):
        assert m[5] == "E/site" and abs(float(m[6]) - row["energy"]) < 1e-11 and int(m[4]) == row["chi"]
    e_bethe = 0.25 - np.log(2)
    assert all(m[6] != "n/a" and abs(float(m[6]) - e_bethe) < 0.05 for _, m in lines[1:])
    assert int(lines[-1][1][4]) == 32 and int(lines[-1][1][9]) == 0 and float(lines[-1][1][10]) > 0
    assert abs(gs.energy - e_bethe) < 1e-2
    assert sorted(r.created for r in recs) == [r.created for r in recs]
    assert logging.getLogger("tenpy").level == logging.WARNING


def test_dmrg_suite_log_switch(capsys):
    """DMRG_SUITE_LOG=info: importing dmrg_suite attaches one handler that writes the progress lines to stderr with a
    timestamp (not passed on to the root logger, so they are not printed twice); "0" removes it and restores the
    logger; a value not understood warns and attaches nothing; unset attaches nothing."""
    import logging
    from dmrg_suite import _log
    lg = logging.getLogger("dmrg_suite")
    mine = lambda: [h for h in lg.handlers if h.get_name() == _log._HANDLER]
    try:
        h = _log.configure_from_env("info")
        assert mine() == [h] and lg.level == logging.INFO and not lg.propagate
        h2 = _log.configure_from_env("1")
        assert mine() == [h2] and h2 is not h
        logging.getLogger("dmrg_suite.backends.tenpy_backend").info("probe line %d", 7)
        assert re.search(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ dmrg_suite.backends.tenpy_backend INFO probe line 7$",
                         capsys.readouterr().err, re.M)
    finally:
        assert _log.configure_from_env("0") is None
    assert mine() == [] and lg.propagate and lg.level == logging.NOTSET
    with pytest.warns(UserWarning, match="DMRG_SUITE_LOG"):
        assert _log.configure_from_env("loud") is None
    assert mine() == []
    code = "import logging, dmrg_suite; logging.getLogger('dmrg_suite.x').info('hello %d', 3); print('ok')"
    env = {k: v for k, v in os.environ.items() if k != _log.ENV}
    out = subprocess.run([sys.executable, "-c", code], env={**env, _log.ENV: "info"}, capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "ok" and "dmrg_suite.x INFO hello 3" in out.stderr
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "ok" and "hello" not in out.stderr


@needs("block2")
def test_su2_triplet_sector():
    """block2 SU2 mode takes the target 2S from spin=, not heis_twosz (regression)."""
    spec = M.j_xxz(L.chain(12), (1.0,), 1.0)
    E1 = ed.ground_state(spec, twoSz=2)[0]
    gs, _, _ = run.ground_state(spec, "block2", chi_ramp(64, chi0=16, solver_tol=1e-12), symmetry="SU2", sector=2)
    assert abs(gs.energy - E1) < TOL


@any_backend
def test_triangular_yc4_16_against_ed():
    """16-site triangular YC4 cylinder, J2 = 0.125: an independent ED gave -8.329757951490729."""
    spec = M.j_xxz(L.triangular(4, 4), (1.0, 0.125), 1.0)
    E0 = ed.ground_state(spec)[0]
    assert abs(E0 - (-8.329757951490729)) < 1e-12
    rows = run.spec_gate(spec, tol=TOL, chi=256)
    assert len(rows) == 2 * len(HAVE)


def test_unsupported_is_an_error():
    spin1 = M.aklt_chain(6)
    with pytest.raises(Unsupported):
        run.ground_state(spin1, "block2", chi_ramp(32), symmetry="U1:Sz")
    with pytest.raises(Unsupported):
        run.ground_state(M.j_xxz(L.chain(6), (1.0,), 1.0), "tenpy", chi_ramp(32), symmetry="SU2")


def test_block2_convention_regressions():
    """SGB mode and finalize(adjust_order=False) for SU2 are what make block2 run spin models;
    the (T+T)0 coefficient -sqrt(3)/2 J is checked by the SU2 rows of the ED tests. Pin the code paths (in ``_run``,
    which ``ground_state`` and ``excited`` share)."""
    import inspect
    from dmrg_suite.backends import block2_backend as b
    assert "self._run(" in inspect.getsource(b.Block2Backend.ground_state)
    src = inspect.getsource(b.Block2Backend._run)
    assert "SymmetryTypes.SGB" in src and "finalize(adjust_order=False)" in src and "-np.sqrt(3) / 2 * J" in src


@any_backend
def test_cutoff_means_singular_values_on_every_backend():
    """Schedule.cutoff discards singular values below it (TeNPy svd_min). block2's own cutoff is on squared singular
    values; it used to receive the value unsquared (discarded weight 1.9e-4 and dE 6e-4 here, against 2e-8 and
    1e-7 now). Every discarded weight is below cutoff^2, so a bond loses at most (d chi) cutoff^2."""
    spec = M.j_xxz(L.chain(12), (1.0,), 1.0)
    E0 = float(ed.ground_state(spec, twoSz=0)[0])
    c, chi = 1e-4, 64
    E = {}
    for be in HAVE:
        gs, _, _ = run.ground_state(spec, be, chi_ramp(chi, chi0=8, final_sweeps=2, cutoff=c), threads=2)
        assert gs.sweeps[-1]["max_discarded_weight"] < 2 * chi * c ** 2, be
        assert 0 <= gs.energy - E0 < 1e-6, be
        E[be] = gs.energy
    assert max(E.values()) - min(E.values()) < 1e-6


@needs("block2")
def test_block2_runs_flexiblas_serial_backend_at_one_thread(monkeypatch):
    """block2 calls BLAS from inside its own threads. Where numpy and block2 link FlexiBLAS with a multithreaded
    BLIS-family backend (AOCL-BLAS, BLIS), every block2 thread opened its own BLAS team and runs stalled. The
    backend must run block2 on a FlexiBLAS backend that is serial inside block2's threads, at one thread, and
    restore the backend and the count afterwards. Without FlexiBLAS (PyPI's block2 wheel bundles MKL) only the first
    assertion has content."""
    import block2  # noqa: F401  (loads FlexiBLAS where block2 links it)
    from dmrg_suite.backends import block2_backend as b
    seen, real = [], b.blas_for_block2

    @contextlib.contextmanager
    def spy():
        with real() as recs:
            seen.append([(b.flexiblas_backend(lib), lib.flexiblas_get_num_threads()) for lib in b.loaded_flexiblas()])
            yield recs

    monkeypatch.setattr(b, "blas_for_block2", spy)
    libs = b.loaded_flexiblas()
    old = [lib.flexiblas_get_num_threads() for lib in libs]
    outside = [b.flexiblas_backend(lib) for lib in libs]
    try:
        for lib in libs:
            lib.flexiblas_set_num_threads(4)
        gs, _, _ = run.ground_state(M.j_xxz(L.chain(8), (1.0,), 1.0), "block2", chi_ramp(16, chi0=8), threads=2)
        assert len(seen) == 1                                  # the whole block2 run sits inside the guard
        for name, n in seen[0]:                                # on a serial-in-parallel backend at one thread
            assert n == 1 and not any(k in name.upper() for k in b.NESTING_BACKENDS), seen
        assert [b.flexiblas_backend(lib) for lib in libs] == outside                    # backend restored after
        assert [lib.flexiblas_get_num_threads() for lib in libs] == [4] * len(libs)    # and the thread count
        assert [(r["outside"], r["threads_outside"]) for r in gs.extra["flexiblas"]] == [(o, 4) for o in outside]
    finally:
        for lib, n in zip(libs, old):
            lib.flexiblas_set_num_threads(n)


@needs("block2")
def test_block2_leaves_openmp_as_found():
    """block2 turns nested OpenMP on (max-active-levels 1 -> 2) and sets the thread count for the whole process. On
    a BLIS-family LAPACK (AOCL) that made every later eigh or SVD open a team inside each of its own threads (ED,
    TeNPy and later tests crawled). The backend must hand back every OpenMP runtime as it found it, block2's own
    included (PyPI's wheel carries its own copy of libgomp)."""
    import block2  # noqa: F401  (its runtime is loaded from here on)
    from dmrg_suite.backends import block2_backend as b
    libs = b.loaded_openmp()
    before = [b.openmp_state(lib) for _, lib in libs]
    gs, _, _ = run.ground_state(M.j_xxz(L.chain(8), (1.0,), 1.0), "block2", chi_ramp(16, chi0=8), threads=2)
    assert [b.openmp_state(lib) for _, lib in libs] == before
    assert [r["outside"] for r in gs.extra["openmp"]] == before


@needs("block2")
def test_openmp_guard_covers_every_runtime():
    """The guard must see every OpenMP runtime in the process, block2's own included, also on the first block2 run
    (when block2 was loaded only inside the guard, its runtime was missed) and whichever runtime a build links (GNU,
    Intel or LLVM). threadpoolctl's list of OpenMP runtimes is the reference."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    import block2  # noqa: F401
    from dmrg_suite.backends import block2_backend as b
    ref = {os.path.realpath(d["filepath"]) for d in threadpoolctl.threadpool_info() if d["user_api"] == "openmp"}
    assert ref <= {os.path.realpath(p) for p, _ in b.loaded_openmp()}


def test_block2_stack_memory_is_checked(monkeypatch):
    """block2 aborts the whole process when its stack is too small (a batch script computed 0 GB from an unset
    memory variable); the backend refuses such a value with a message instead."""
    from dmrg_suite.backends.block2_backend import stack_memory_gb
    monkeypatch.delenv("DMRG_SUITE_B2_MEM_GB", raising=False)
    assert stack_memory_gb() == 4
    monkeypatch.setenv("DMRG_SUITE_B2_MEM_GB", "12.5")
    assert stack_memory_gb() == 12.5
    for bad in ("0", "-3", "", "lots", "nan"):
        monkeypatch.setenv("DMRG_SUITE_B2_MEM_GB", bad)
        with pytest.raises(ValueError, match="DMRG_SUITE_B2_MEM_GB"):
            stack_memory_gb()


_LAPACK_AFTER_B2 = """
import json, time
import numpy as np
from dmrg_suite import lattice as L, model as M
from dmrg_suite.backends import chi_ramp, get_backend
rng = np.random.default_rng(0)
H = rng.random((924, 924)); H = H + H.T; S = rng.random((400, 400))
def lapack_s():
    t = time.time()
    for _ in range(3):
        np.linalg.eigh(H)
    for _ in range(5):
        np.linalg.svd(S)
    return time.time() - t
lapack_s()                      # warm-up
before = min(lapack_s() for _ in range(3))
get_backend("block2").ground_state(M.j_xxz(L.chain(12), (1.0, 0.25), 1.0), chi_ramp(64, chi0=16))
after = [lapack_s()]
while len(after) < 3 and min(after) >= 5 * before + 1:     # a nesting stall slows every call, a passing hiccup one
    after.append(lapack_s())
print(json.dumps([before, after]))
"""


@needs("block2")
def test_lapack_after_block2_is_not_slowed():
    """Regression: after a block2 run in the process, numpy's eigh and SVD on AOCL nested a BLIS team in every
    LAPACK thread (a 924^2 eigh: 22 s against 0.07 s before). Three 924^2 eighs and five 400^2
    SVDs after block2 must take less than 5 x their time before + 1 s (best of three before; after, up to three
    tries, since a stall slows every try while a busy machine can slow one). A subprocess with a timeout, so a stall
    fails the test instead of hanging the suite."""
    env = dict(os.environ, OMP_NUM_THREADS=str(min(8, len(os.sched_getaffinity(0)))))
    try:
        out = subprocess.run([sys.executable, "-c", _LAPACK_AFTER_B2], env=env, timeout=240, capture_output=True,
                             text=True, check=True, cwd=Path(__file__).parents[1])
    except subprocess.TimeoutExpired:
        pytest.fail("eigh/SVD after a block2 run did not finish in 240 s")
    before, after = json.loads(out.stdout.strip().splitlines()[-1])
    assert min(after) < 5 * before + 1, \
        f"LAPACK after block2: {', '.join(f'{t:.2f}' for t in after)} s against {before:.2f} s before"


_B2_TIMING = """
import json, sys
import numpy as np
from dmrg_suite import lattice as L, model as M
from dmrg_suite.backends import Schedule, get_backend
if sys.argv[2] == "1":      # earlier BLAS work in the process (numpy, TeNPy) broke a one-thread FlexiBLAS hold:
    a = np.random.default_rng(0).random((3000, 3000))     # three 3000^2 products trigger it, one 2000^2 does not
    for _ in range(3):
        a @ a
spec = M.j_xxz(L.triangular(6, 4), (1.0, 0.125), 1.0)
sched = Schedule(chi=[64, 128, 256, 256], mixer_sweeps=3)
gs = get_backend("block2").ground_state(spec, sched, threads=int(sys.argv[1]))
print(json.dumps(sum(s["wall_s"] for s in gs.sweeps)))
"""


def _block2_sweep_seconds(threads, timeout, numpy_first=False):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    try:
        out = subprocess.run([sys.executable, "-c", _B2_TIMING, str(threads), str(int(numpy_first))], env=env,
                             timeout=timeout,
                             capture_output=True, text=True, check=True, cwd=Path(__file__).parents[1])
    except subprocess.TimeoutExpired:
        return float("inf")
    return json.loads(out.stdout.strip().splitlines()[-1])


@needs("block2")
@pytest.mark.parametrize("numpy_first", [False, True], ids=["fresh", "after-numpy-blas"])
def test_block2_threads_do_not_stall(numpy_first):
    """Regression for block2 threads times a multithreaded FlexiBLAS backend (AOCL-BLAS): on the 24-site YC4 at chi
    up to 256, eight block2 threads must take less than 3 x one thread + 5 s. First stall: eight threads did not
    finish in 45 s where one thread took 1.3 s. Second, with FlexiBLAS only held at one thread: after numpy BLAS work
    earlier in the process, AOCL still opened teams inside block2's threads, 100x slower on 16 sites. A one-thread
    hold fails the second case (timeout) and passes the first. Each run is a subprocess with a timeout, so a stall
    fails the test instead of hanging the suite."""
    n = min(8, len(os.sched_getaffinity(0)))
    t1 = _block2_sweep_seconds(1, timeout=300, numpy_first=numpy_first)
    assert t1 < float("inf"), "one-thread block2 run timed out"
    tn = _block2_sweep_seconds(n, timeout=max(60.0, 10 * t1), numpy_first=numpy_first)
    assert tn < 3 * t1 + 5, f"block2 on {n} threads: {tn:.1f} s against {t1:.1f} s on one"


@needs("block2")
@pytest.mark.slow
def test_block2_u1_reaches_su2_on_24_site_cylinder():
    """At the default cutoff the U(1) run at chi 1024 must not be cutoff-limited: it agrees with SU(2) at 512
    multiplets to 1e-9 (the unsquared-cutoff bug left it 2.9e-9 high; fixed: 2.1e-10)."""
    spec = M.j_xxz(L.triangular(6, 4), (1.0, 0.125), 1.0)
    E = {sym: run.ground_state(spec, "block2", chi_ramp(chi, chi0=64, final_sweeps=4, solver_tol=1e-12),
                               symmetry=sym, threads=8)[0].energy for sym, chi in (("U1:Sz", 1024), ("SU2", 512))}
    assert abs(E["U1:Sz"] - E["SU2"]) < 1e-9


@needs("tenpy", "block2")
@pytest.mark.slow
def test_cross_backend_24_site_cylinder():
    spec = M.j_xxz(L.triangular(6, 4), (1.0, 0.125), 1.0)
    sch = chi_ramp(512, chi0=32, final_sweeps=3)
    rows, spread = run.cross_backend(spec, sch, tol=1e-7,           # each backend's automatic thread count
                                     pairs=[("tenpy", "U1:Sz"), ("block2", "U1:Sz"), ("block2", "SU2")])
    assert spread < 1e-7


@any_backend
def test_chain64_neel_regression():
    """A Lanczos solver without a breakdown guard crashes here (64-site chain from a Neel start, chi 128)."""
    spec = M.j_xxz(L.chain(64), (1.0,), 1.0)
    sch = chi_ramp(128, chi0=16, final_sweeps=3)
    e = [run.ground_state(spec, be, sch, symmetry="U1:Sz")[0].energy for be in HAVE]
    assert np.all(np.isfinite(e)) and max(e) - min(e) < 1e-6
    assert -0.4431 < e[0] / 64 < -0.43   # above the bulk 1/4 - ln 2 = -0.44315 by the open-end correction


# ---- schedule and provenance ------------------------------------------------------------------------------------
@any_backend
def test_schedule_is_followed():
    spec = M.j_xxz(L.chain(10), (1.0,), 1.0)
    sch = chi_ramp(32, chi0=8, final_sweeps=2)
    assert sch.chi == [8, 16, 32, 32]
    for be in HAVE:
        gs, _, _ = run.ground_state(spec, be, sch)
        assert len(gs.sweeps) == len(sch.chi)
        assert all(set(s) == {"sweep", "energy", "max_discarded_weight", "chi", "wall_s"} for s in gs.sweeps)
        assert [s["chi"] for s in gs.sweeps] == sch.chi and all(s["wall_s"] > 0 for s in gs.sweeps)


@needs("block2")
def test_block2_sweeps_continue_one_state():
    """block2 runs the schedule on one DMRG object, sweep after sweep: the sweeps continue the same state (the
    energy after the ramp only goes down, to the ED value), and a schedule split differently reaches the same
    energy."""
    spec = M.j_xxz(L.chain(16), (1.0, 0.25), 1.0)
    E0 = float(ed.ground_state(spec)[0])
    for sym in ("U1:Sz", "SU2"):
        gs, _, _ = run.ground_state(spec, "block2", chi_ramp(128, chi0=16, final_sweeps=4, solver_tol=1e-12),
                                    symmetry=sym)
        tail = [s["energy"] for s in gs.sweeps[3:]]
        assert all(b <= a + 1e-12 for a, b in zip(tail, tail[1:])), (sym, tail)
        assert abs(gs.energy - E0) < 1e-10, sym


@needs("tenpy")
def test_provenance_keys_and_files(tmp_path):
    spec = M.j_xxz(L.chain(8), (1.0,), 1.0)
    gs, obs, rec = run.ground_state(spec, "tenpy", chi_ramp(16, chi0=8), measure=["Sz", "SzSz"],
                                    out=tmp_path / "r.h5", allow_dirty=True)
    import h5py
    with h5py.File(tmp_path / "r.h5") as f:
        prov = json.loads(f.attrs["provenance"])
        assert f.attrs["schema"] == provenance.SCHEMA and f["observables/SzSz"].shape == (8, 8)
        assert M.ModelSpec.from_json(f.attrs["model"]).hash() == prov["model_hash"] == spec.hash()
    assert all(k in prov for k in provenance.REQUIRED_KEYS)
    assert json.loads((tmp_path / "r.json").read_text())["energy"] == gs.energy
    back = provenance.read_result(tmp_path / "r.h5")
    assert back["energy"] == gs.energy and back["provenance"]["model_hash"] == spec.hash()
    assert np.allclose(back["observables"]["SzSz"], obs["SzSz"])
    assert [s["energy"] for s in back["sweeps"]] == [s["energy"] for s in gs.sweeps]
    assert provenance.read_result(tmp_path / "r.json")["energy"] == gs.energy


@any_backend
def test_dirty_tree_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "suite_commit", lambda: ("0" * 40, True))
    spec = M.j_xxz(L.chain(6), (1.0,), 1.0)
    with pytest.raises(provenance.DirtyTreeError):
        run.ground_state(spec, HAVE[0], chi_ramp(16, chi0=8), out=tmp_path / "x.h5")
    gs, _, rec = run.ground_state(spec, HAVE[0], chi_ramp(16, chi0=8), out=tmp_path / "x.h5", allow_dirty=True)
    assert rec["dirty"] and rec["allow_dirty"]


@any_backend
def test_installed_copy_without_git_writes_results(tmp_path, monkeypatch):
    """A pip-installed copy has no git tree: it records commit "unknown" and its version, and is not refused."""
    monkeypatch.setattr(provenance, "REPO", tmp_path / "site-packages")
    monkeypatch.setattr(provenance, "__file__", str(tmp_path / "site-packages" / "dmrg_suite" / "provenance.py"))
    assert provenance.suite_commit() == ("unknown", None)
    spec = M.j_xxz(L.chain(6), (1.0,), 1.0)
    _, _, rec = run.ground_state(spec, HAVE[0], chi_ramp(16, chi0=8), out=tmp_path / "y.h5")
    assert rec["suite_commit"] == "unknown" and rec["dirty"] is None and rec["suite_version"]


def test_package_list_is_read_once_and_hashed():
    pk = provenance.installed_packages()
    assert any(p.lower().startswith("numpy==") for p in pk)
    assert provenance.installed_packages() is pk                      # cached: no second scan
    assert len(provenance._pip_lock_hash()) == 64


# ---- backends: availability and threads -------------------------------------------------------------------------
def test_missing_backend_is_a_clear_error(monkeypatch):
    from dmrg_suite import backends as B
    monkeypatch.setattr(B, "installed", lambda name: False)
    with pytest.raises(B.BackendNotInstalled, match="pip install"):
        B.get_backend("block2")
    with pytest.raises(Unsupported):                     # BackendNotInstalled is an Unsupported (and ImportError)
        B.get_backend("tenpy")
    with pytest.raises(Unsupported, match="unknown backend"):
        B.get_backend("itensor")
    assert B.available_backends() == []


def test_julia_backends_check_without_julia(monkeypatch):
    """The ITensorMPS backends say what they claim without Julia (``check`` is pure Python, so spin_model's support
    table and the refusal tests work on a machine without it); a run that needs the Julia process raises
    BackendNotInstalled, which names the missing binary."""
    from dmrg_suite import backends as B
    from dmrg_suite.backends import itensors_backend as IB
    monkeypatch.setenv("DMRG_SUITE_JULIA", "/nonexistent/julia")
    monkeypatch.setattr(IB, "_SESSIONS", {})
    spec = M.j_xxz(L.chain(6), (1.0,), 1.0)
    for name in B.JULIA_BACKENDS:
        try:
            be = get_backend(name)
        except B.BackendNotInstalled as e:         # caught here: conftest would report it as a skip
            pytest.fail(f"get_backend({name!r}) needs julia: {e}")
        be.check(spec, "U1:Sz")
        with pytest.raises(Unsupported, match="finite MPS only"):
            be.check(M.aklt_chain_infinite(), "U1:Sz")
        with pytest.raises(Unsupported, match="SU2 runs on block2"):
            be.check(spec, "SU2")
        with pytest.raises(B.BackendNotInstalled, match="julia was not found"):
            be.ground_state(spec, chi_ramp(8, chi0=8))
    assert IB._SESSIONS == {}


def test_resolve_threads(monkeypatch):
    from dmrg_suite.backends import resolve_threads
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert resolve_threads(None) == 3 and resolve_threads(5) == 5
    assert resolve_threads(None, auto_max=2) == 2 and resolve_threads(5, auto_max=2) == 5   # explicit: not capped
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert resolve_threads(None) == len(os.sched_getaffinity(0))


@needs("tenpy")
def test_tenpy_records_its_blas_threads():
    gs, _, _ = run.ground_state(M.j_xxz(L.chain(8), (1.0,), 1.0), "tenpy", chi_ramp(16, chi0=8), threads=2)
    assert gs.extra["threads"] == 2 and gs.extra["blas_threads"]["requested"] == 2


@needs("tenpy")
def test_tenpy_automatic_threads_are_capped(monkeypatch):
    """TeNPy gains little from BLAS threads and slows down beyond a few (a 48-site cylinder at chi 1024: 255 s per
    sweep on 4 threads, 481 s on 8, 2288 s on 16 with a multithreaded BLIS-family BLAS), so the automatic count is at
    most AUTO_MAX_THREADS = 4 (it was every allocated CPU). An explicit thread count is used as given."""
    from dmrg_suite.backends import tenpy_backend
    spec, sch = M.j_xxz(L.chain(8), (1.0,), 1.0), chi_ramp(16, chi0=8)
    assert tenpy_backend.AUTO_MAX_THREADS == 4
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    gs, _, _ = run.ground_state(spec, "tenpy", sch)
    assert gs.extra["threads"] == 4 and gs.extra["blas_threads"]["requested"] == 4
    gs, _, _ = run.ground_state(spec, "tenpy", sch, threads=6)
    assert gs.extra["threads"] == 6
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert run.ground_state(spec, "tenpy", sch)[0].extra["threads"] == 2


@needs("block2")
def test_block2_runs_are_reproducible():
    """Two block2 runs with the same seed reach the same energy bit for bit. block2 reads seed 0 as "seed from the
    clock", so with the default seed 0 passed through, every run started from another random state (16-site chain,
    one sweep at chi 8: -6.9072 and -6.8967 on two runs)."""
    spec = M.j_xxz(L.chain(16), (1.0,), 1.0)
    sch = Schedule(chi=[8], mixer_sweeps=0, solver_tol=1e-6)
    e = [run.ground_state(spec, "block2", sch, threads=1)[0].energy for _ in range(2)]
    assert e[0] == e[1], e


def test_block2_seed_mapping():
    """block2's generator gets the schedule's seed unchanged (runs seeded before 0.1.0 start from the same state),
    except 0, which block2 reads as "seed from the clock" and which becomes a fixed nonzero seed."""
    from dmrg_suite.backends.block2_backend import SEED0, block2_seed
    assert [block2_seed(s) for s in (1, 2, 7, 12345)] == [1, 2, 7, 12345]
    assert block2_seed(0) == SEED0 != 0


def test_blas_guards_do_nothing_without_their_libraries(monkeypatch):
    """The FlexiBLAS and OpenMP guards of the block2 backend touch nothing where those libraries are not loaded."""
    from dmrg_suite.backends import block2_backend as b
    monkeypatch.setattr(b, "loaded_flexiblas", lambda: [])
    monkeypatch.setattr(b, "loaded_openmp", lambda: [])
    with b.blas_for_block2() as blas, b.openmp_restored() as omp:
        assert blas == [] and omp == []
    assert blas == [] and omp == []


# ---- command line -----------------------------------------------------------------------------------------------
def test_cli_refuses_unknown_keys_with_a_suggestion():
    from dmrg_suite import cli
    with pytest.raises(cli.ConfigError, match="did you mean 'chi_max'"):
        cli.check_config({"schedule": {"chimax": 64}})
    with pytest.raises(cli.ConfigError, match="did you mean 'boundary'"):
        cli.check_config({"model": {"lattice": {"kind": "chain", "Lx": 8, "boundry": "open"}}})
    with pytest.raises(cli.ConfigError, match="did you mean 'schedule'"):
        cli.check_config({"schedul": {}})
    full = cli.check_config({})
    assert full["schedule"]["chi_max"] == 256 and full["run"]["backend"] == "tenpy"


def test_cli_help_lists_every_key():
    from dmrg_suite import cli
    text = cli.keys_help()
    for sec, keys in cli.KEYS.items():
        assert f"[{sec}]" in text
        for k in keys:
            assert f"    {k} " in text, k


@any_backend
def test_cli_run_end_to_end(tmp_path):
    cfg = tmp_path / "c.toml"
    sym = "SU2" if HAVE[0] == "block2" else "U1:Sz"
    cfg.write_text(f'[model]\nlattice = {{kind = "chain", Lx = 10}}\nJ = [1.0]\n'
                   f'[run]\nbackend = "{HAVE[0]}"\nsymmetry = "{sym}"\nout = "{tmp_path / "r.h5"}"\nallow_dirty = true\n'
                   f'[schedule]\nchi_max = 32\nchi0 = 8\n')
    out = subprocess.run([sys.executable, "-m", "dmrg_suite.cli", "run", str(cfg)], capture_output=True, text=True,
                         check=True).stdout
    res = json.loads(out.strip().splitlines()[-1])
    E0 = float(ed.ground_state(M.j_xxz(L.chain(10), (1.0,), 1.0))[0])
    assert abs(res["energy"] - E0) < 1e-9
    assert provenance.read_result(tmp_path / "r.h5")["energy"] == res["energy"]
    bad = tmp_path / "bad.toml"
    bad.write_text("[run]\nbakend = \"tenpy\"\n")
    r = subprocess.run([sys.executable, "-m", "dmrg_suite.cli", "run", str(bad)], capture_output=True, text=True)
    assert r.returncode != 0 and "did you mean 'backend'" in r.stderr


def test_version_is_the_release_in_pyproject():
    """Releases (stage S6, v1.0): ``dmrg_suite.__version__`` is pyproject's version and at least 1.0, so the release
    tag ``v<version>`` and the commit every result records name the same code."""
    import tomllib

    import dmrg_suite
    meta = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert dmrg_suite.__version__ == meta["project"]["version"]
    assert int(dmrg_suite.__version__.split(".")[0]) >= 1
