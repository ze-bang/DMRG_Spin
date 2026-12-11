"""Frequency-domain dynamics on the frozen DDMRG_FT_Spin engine (vendor/ddmrg_ft: DDMRG_FT_Spin 49d795c with two
fixes, vendor/ddmrg_ft/VENDORED.txt; the engine is kept as a module used only for the correction vector).

- ``to_chain(spec)``: a dmrg_suite ModelSpec (or spin_model file through ``spinmodel.load``) as a DDMRG_FT_Spin SpinChain:
  finite, any S (one per site), U(1) or no symmetry, any-range terms; several factors on one site become one named
  operator. The constant is dropped (``const`` returned): energies shift by it, log Z by -beta const.
- ``thermal_spectrum``: I_A(omega) = -(1/pi) Im <Psi_beta| A^dag (omega + i eta - L)^-1 A |Psi_beta> by purification
  (TEBD on nearest-neighbour chains, else TDVP with DDMRG_FT_Spin's warm-up) and the correction vector
  (Jeckelmann's functional, ``solver="ddmrg"``, or the complex correction vector, ``"krylov"``), with DDMRG_FT_Spin's own
  diagnostics: the sum rule, the stationarity residual, detailed balance, the QFI.
- ``ground_state_spectrum``: the same at T = 0: DDMRG_FT_Spin's ground state (with the Lanczos fix), then the correction
  vector of H - E0 on the physical chain.

Importing ddmrg_ft pins BLAS to one thread (its own policy; threadpoolctl when installed, else environment variables
by setdefault), so this module imports it lazily, inside each function."""
from __future__ import annotations

import warnings

import numpy as np

from .backends import Unsupported
from .model import ModelSpec, canonical_terms, merged_site_ops

# The engine's source commit as results record it; the same code is DDMRG_FT_Spin 49d795c, plus the two fixes.
DDMRG_FT_COMMIT = "0a64713+dmrg_suite-lanczos-fix"


def _site(S, conserve):
    from ddmrg_ft.mps.site import SpinHalfSite, SpinSite
    return SpinHalfSite(conserve) if S == 0.5 else SpinSite(S, conserve)


def to_chain(spec: ModelSpec, symmetry="U1:Sz"):
    """(DDMRG_FT_Spin SpinChain, constant)."""
    from ddmrg_ft.models.spin_chain import SpinChain
    if spec.infinite:
        raise Unsupported("ddmrg: finite specs only")
    if spec.N < 2:
        raise Unsupported(f"ddmrg: 2 or more sites (DDMRG_FT_Spin's engine sweeps a two-site block; on a single site "
                          f"its T = 0 spectrum is NaN; this spec has {spec.N})")
    conserve = "Sz" if symmetry == "U1:Sz" else None
    if symmetry not in ("U1:Sz", "none", None):
        raise Unsupported(f"ddmrg: symmetry {symmetry!r} (U1:Sz or none)")
    by = {S: _site(S, conserve) for S in sorted(set(spec.S_list))}
    sites = [by[S] for S in spec.S_list]
    terms, const = canonical_terms(spec)
    out = []
    for c, ops in terms:
        loc = []
        for s, fac in merged_site_ops(ops):
            name = fac[0] if len(fac) == 1 else "_".join(fac)
            site = sites[s]
            if name not in site.opnames:
                m = np.eye(site.dim, dtype=complex)
                for f in fac:
                    m = m @ site.get_dense(f)
                site.add_op(name, m.real if np.max(np.abs(m.imag)) < 1e-15 else m)
            loc.append((s, name))
        out.append((complex(c), loc))
    if all(abs(np.imag(c)) < 1e-15 for c, _ in out):
        out = [(float(np.real(c)), loc) for c, loc in out]
    return SpinChain(spec.N, sites, out, boundary="open", name=spec.name or "spec"), float(np.real(const))


def thermal_spectrum(spec: ModelSpec, beta, omegas, eta, coeffs=None, momentum=None, opname="Sz", symmetry="U1:Sz",
                     chi_thermal=256, chi_cv=128, dbeta=0.02, solver="auto", n_sweeps=6, n_jobs=1,
                     evolution="auto", trotter_order=4, cutoff=1e-12) -> dict:
    """DDMRG_FT_Spin's ``finite_temperature_spectral_function`` on the spec (grand canonical). Returns the spectrum, the
    diagnostics and the thermal state's numbers (energy and log Z with the spec's constant restored).

    Limited by ``chi_cv``: on the 12-site Heisenberg chain at beta 2, eta 0.1 (chi_thermal 256) the spectrum was 9% of
    the peak off the exact one at chi_cv 128 (6 or 16 sweeps) and 3% at chi_cv 256 (10 sweeps), also at frequencies the
    solver marked converged; "converged" is the solver's residual at fixed chi_cv. Check a chi_cv partner, or use the
    time-domain route (``dynamics.thermal_correlator`` + ``spectrum_from_time``: 2.2e-4 there at chi 256). Validated
    where it converged: the 10-site XX chain at beta 2 (7e-5 of the peak), DDMRG_FT_Spin's 8-site chain and 6-site triangle
    (docs/validation.md)."""
    from ddmrg_ft.algorithms.spectral import ThermalDDMRG
    chain, const = to_chain(spec, symmetry)
    run = ThermalDDMRG(chain, mode="diff")
    run.thermalize([float(beta)], dbeta=dbeta, chi_max=chi_thermal, cutoff=cutoff, method=evolution,
                   order=trotter_order)
    res = run.spectrum(float(beta), omegas, eta, opname=opname, momentum=momentum, coeffs=coeffs, chi_max=chi_cv,
                       cutoff=max(cutoff, 1e-11), solver=solver, n_sweeps=n_sweeps, n_jobs=n_jobs,
                       chi_source=chi_thermal)
    conv = np.asarray(res.converged, dtype=bool)
    if not np.all(conv):
        bad = np.asarray(res.omegas, dtype=float)[~conv]
        warnings.warn(f"ddmrg.thermal_spectrum: {len(bad)} of {len(conv)} correction vectors did not converge in "
                      f"{n_sweeps} sweeps (chi_cv {chi_cv}; omega = {bad[:4].tolist()}...). On the 12-site Heisenberg "
                      f"chain at beta 2, eta 0.1 the spectrum was 9% of the peak off at chi_cv 128 and 3% at "
                      f"chi_cv 256 (converged frequencies included): check a chi_cv partner, or use the time-domain "
                      f"route (dynamics.thermal_correlator + spectrum_from_time)")
    st = run.thermal_state(float(beta))
    return {"omegas": res.omegas, "I": res.I, "I_direct": res.I_direct, "ReG": res.ReG, "chi": res.chi,
            "converged": res.converged, "sum_rule": res.sum_rule(),
            "stationarity_residual": res.stationarity_residual,
            "detailed_balance_residual": res.detailed_balance_residual(), "meta": res.meta,
            "energy": float(st.energy) + const, "logZ": float(st.logZ) - float(beta) * const, "beta": float(beta),
            "eta": float(eta), "engine": "ddmrg_ft " + DDMRG_FT_COMMIT, "result": res}


def thermal_state(spec: ModelSpec, betas, symmetry="U1:Sz", chi=256, dbeta=0.02, method="auto", order=4,
                  cutoff=1e-12) -> dict:
    """DDMRG_FT_Spin's purification alone: {beta: (energy, log Z)} with the spec's constant restored."""
    from ddmrg_ft.algorithms.spectral import ThermalDDMRG
    chain, const = to_chain(spec, symmetry)
    run = ThermalDDMRG(chain, mode="diff")
    out = run.thermalize([float(b) for b in betas], dbeta=dbeta, chi_max=chi, cutoff=cutoff, method=method,
                         order=order)
    return {b: (float(s.energy) + const, float(s.logZ) - b * const) for b, s in out.items()}


def ground_state_spectrum(spec: ModelSpec, omegas, eta, coeffs, opname="Sz", symmetry="U1:Sz", chi_gs=128,
                          gs_sweeps=10, chi_cv=128, solver="auto", n_sweeps=8, tol=1e-8, init=None,
                          **cv_kw) -> dict:
    """T = 0: I(omega) = -(1/pi) Im <0| A^dag (omega + i eta - (H - E0))^-1 A |0>, A = sum_j coeffs_j opname_j, on
    DDMRG_FT_Spin's engine (two-site DMRG ground state with the Lanczos fix, then one correction vector per omega,
    warm-started from the previous one). ``init``: S^z per site of the product start (default Neel). ``solver``:
    "ddmrg" (Jeckelmann's functional with (H - E0)^2: a lower bound, error second order in the state's), "krylov"
    (the complex correction vector), or "auto" = DDMRG_FT_Spin's own rule (``ThermalDDMRG.choose_solver``): "ddmrg" when
    the squared MPO is narrow (D^2 <= 1200), else "krylov". ``cv_kw`` go to DDMRG_FT_Spin's DDMRGSolver (e.g.
    ``krylov_dim``, ``krylov_tol``, ``cg_maxiter``). Trap: the Krylov solver's local space is capped at
    ``krylov_dim`` = 120 vectors; on the 16-site XX chain at chi_cv 128 it never converged and was 9e-4 of the peak
    off, where "ddmrg" gave 1e-7 (and "krylov" with krylov_dim = 400, 3e-7). Frequencies that did not converge within
    ``n_sweeps`` are listed in ``converged`` and raise a warning."""
    from ddmrg_ft.algorithms.ddmrg import correction_vector
    from ddmrg_ft.algorithms.dmrg import dmrg_ground_state
    from ddmrg_ft.mps.mpo import MPOGraph, identity_mpo, mpo_add
    from ddmrg_ft.mps.mps import MPS
    chain, const = to_chain(spec, symmetry)
    sites = chain.sites
    sz = init if init is not None else [(S if i % 2 == 0 else -S) for i, S in enumerate(spec.S_list)]
    vecs = []
    for s, z in zip(sites, sz):
        d = np.real(np.diag(s.get_dense("Sz")))
        v = np.zeros(s.dim)
        v[int(np.argmin(abs(d - z)))] = 1.0
        vecs.append(v)
    psi = MPS.from_product_state(sites, vecs)
    E0, info = dmrg_ground_state(psi, chain.H, chi_max=chi_gs, n_sweeps=gs_sweeps)
    Lm = mpo_add(chain.H, identity_mpo(sites) * (-float(E0)), name="H-E0")
    A = MPOGraph.from_terms(sites, [(complex(c), [(j, opname)]) for j, c in enumerate(coeffs) if abs(c) > 0],
                            name="A")
    src = A.apply(psi, chi_max=chi_gs, cutoff=1e-12, compress="variational")
    if solver == "auto":
        solver = "ddmrg" if Lm.max_bond ** 2 <= 1200 else "krylov"
    if solver == "ddmrg" and "L2_mpo" not in cv_kw:
        from ddmrg_ft.mps.mpo import mpo_multiply
        cv_kw["L2_mpo"] = mpo_multiply(Lm, Lm, name="L^2").compress(1e-13)     # once, for every frequency
    rows, prev = [], None
    for w in np.asarray(omegas, dtype=float):
        r = correction_vector(Lm, src, float(w), float(eta), chi_max=chi_cv, solver=solver, n_sweeps=n_sweeps,
                              tol=tol, psi0=prev, **cv_kw)
        prev = r.get("Y")
        rows.append(r)
    bad = [float(r["omega"]) for r in rows if not r.get("converged", False)]
    if bad:
        warnings.warn(f"ddmrg.ground_state_spectrum: {len(bad)} of {len(rows)} correction vectors did not converge "
                      f"in {n_sweeps} sweeps ({solver}; omega = {bad[:4]}...): raise n_sweeps or chi_cv, or use "
                      f"solver='ddmrg'")
    return {"omegas": np.asarray(omegas, dtype=float), "I": np.array([r["I"] for r in rows]),
            "I_direct": np.array([r.get("I_direct", np.nan) for r in rows]),
            "converged": np.array([bool(r.get("converged", False)) for r in rows]),
            "chi": np.array([int(r.get("chi", 0)) for r in rows]), "E0": float(E0) + const,
            "gs_info": {k: v for k, v in info.items() if k != "energies"}, "m0_exact": float(src.overlap(src).real),
            "eta": float(eta), "solver": solver, "engine": "ddmrg_ft " + DDMRG_FT_COMMIT}
