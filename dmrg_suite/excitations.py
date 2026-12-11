"""Excitations above an infinite-MPS ground state: the plane-wave (quasiparticle) ansatz (Haegeman et al., PRB 85,
100408 (2012); Vanderstraeten, Haegeman, Verstraete, SciPost Phys. Lect. Notes 7 (2019)), run by TeNPy's
``PlaneWaveExcitationEngine`` on the iDMRG state turned into a uniform MPS.

The ansatz state at momentum k is sum_n exp(i k n) |... A A B(n) A A ...> with one excited tensor per site of the
MPS unit cell (B = V_L X, X the variational parameters, V_L the complement of A_L, so every such state is
orthogonal to the ground state); its energy above the ground state is the lowest eigenvalue of an effective
Hamiltonian for X. ``excitations`` returns the n lowest per momentum in a Delta S^z sector, with the residual of each
eigenvector of that effective Hamiltonian.

Momentum along the cylinder. TeNPy's p is per MPS site, the phase per unit cell exp(i p L). A unit cell of several
columns folds the zone: the states at kx and kx + 2 pi j / columns share the phase per cell, so on such a cell the
ansatz returns the lowest level over all of them. When the state is invariant under a one-column shift
(``infinite.column_shift``) and so is the Hamiltonian (``model.one_column``), the ansatz runs on the one-column
uniform MPS instead, and kx is resolved in [0, 2 pi). Otherwise each row is marked ``folded`` with the momenta it
stands for.

Momentum around the cylinder (ky) is not resolved: the single-site tangent space of an MPS whose sites wind around
the cylinder is not mapped into itself by the translation around it, so ansatz states are not exact ky eigenstates
at finite bond dimension. The energies are the lowest over all ky; ``infinite.transfer_momenta`` gives exact ky labels
for the transfer-matrix modes.

The effective Hamiltonian sums the excitation over all distances with geometric series of transfer matrices; this
module sets the number of terms TeNPy sums (``sum_iterations``) from the slowest decay of the state's transfer matrix,
so that the dropped tail is below ``sum_tol`` (TeNPy's default of 100 terms is too few near a transition).

Gauge. The uniform MPS is built by polar decompositions (``uniform_from_right``), never by dividing by Schmidt values;
TeNPy's own conversion does divide, and on a state whose tensors and Schmidt values come from different
decompositions (the one-column state) it gave energies off by up to 1e-2.

Cost. TeNPy applies the effective Hamiltonian with O(L^2) environment steps for a cell of L sites (it rebuilds the
left environments for every site), each O(chi^3 D d) for an MPO of bond dimension D: a one-column cell is cheaper than
a folded multi-column one, and wide cylinders are expensive (24-site kagome cell, BFG MPO, chi 8: 1.3 s per Lanczos
step on 4 cores, 56 steps). Momenta that fold onto the same phase per cell are computed once."""
from __future__ import annotations

import math
import time
import warnings

import numpy as np

from . import infinite as I
from .backends import Unsupported
from .model import ModelSpec, columns_of, one_column

TWO_PI = 2 * np.pi
LANCZOS = {"N_min": 2, "N_max": 200, "E_tol": 1e-12, "P_tol": 1e-14}
# TeNPy's plane-wave engine refuses a uniform MPS whose norm test (left isometry of AL, right isometry of AR) exceeds
# this (MPOTransferMatrix: "psi should be in canonical form!")
NORM_TOL = 1e-10


def _xs_inner(a, b) -> complex:
    import tenpy.linalg.np_conserved as npc
    return complex(sum(npc.inner(x, y, axes="labels", do_conj=True) for x, y in zip(a, b)))


def _residual(eng, p, X):
    """(E above the ground state from <X|H_eff|X> / <X|X>, ||H_eff X - E_raw X|| / ||X||) at momentum p."""
    from tenpy.linalg.sparse import SumNpcLinearOperator
    H = SumNpcLinearOperator(eng.aligned_H, eng.Unaligned_Effective_H(eng, p))
    HX = H.matvec(X)
    nn = _xs_inner(X, X).real
    E_raw = _xs_inner(X, HX).real / nn
    R = [h - E_raw * x for h, x in zip(HX, X)]
    res = math.sqrt(max(_xs_inner(R, R).real, 0.0) / nn)
    return float(E_raw - np.real(eng.lambda_C1) - eng.energy_density * eng.L), res


def _gradient(eng) -> list:
    """Norm of H|psi> projected onto the tangent space at each site (zero for a variationally optimal state); as
    TeNPy logs it."""
    import tenpy.linalg.np_conserved as npc
    from tenpy.algorithms.plane_wave_excitation import append_left_env
    out = []
    for i in range(eng.L):
        t = append_left_env([eng.VLs[i]], [eng.ACs[i]], eng.GS_env.get_LP(i), Ws=[eng.Ws[i]])
        t = npc.tensordot(t, eng.GS_env.get_RP(i), axes=(["wR", "vR*"], ["wL", "vL*"]))
        out.append(float(npc.norm(t)))
    return out


def uniform_from_right(sites, ARs, Ss, unit_cell_width):
    """A TeNPy UniformMPS from right-canonical tensors AR_i and the Schmidt values S_i on the bond left of each site:
    C_i = diag(S_i), AC_i = C_i AR_i, and AL_i the isometric polar part of AC_i (as a (vL p) x vR matrix; C_{i+1} is
    positive diagonal, so its polar part is 1). This is the gauge fixing of VUMPS (Vanderstraeten, Haegeman, Verstraete
    2019, sec. 3): it never divides by Schmidt values. TeNPy's ``UniformMPS.from_MPS`` builds AL = S B S^-1, which
    is exact only when B and S come from the same decomposition; on a state assembled from another (the one-column
    state of a two-column TFI chain at chi 15, whose shift map rotates near-degenerate Schmidt pairs of ~1e-8) its
    AL were 2e-3 from left-canonical and the plane-wave energies 2e-3 to 1e-2 off. Returns (uMPS, max_i ||AC_i -
    AL_i C_{i+1}||)."""
    import tenpy.linalg.np_conserved as npc
    from tenpy.networks.uniform_mps import UniformMPS
    L = len(ARs)
    ARs = [A.copy().itranspose(["vL", "p", "vR"]) for A in ARs]
    Cs = [npc.diag(np.asarray(Ss[i], dtype=float), ARs[i].get_leg("vL"), labels=["vL", "vR"]) for i in range(L)]
    ACs = [npc.tensordot(Cs[i], ARs[i], axes=("vR", "vL")).itranspose(["vL", "p", "vR"]) for i in range(L)]
    ALs, err = [], 0.0
    for i in range(L):
        Mx = ACs[i].combine_legs([["vL", "p"], ["vR"]], qconj=[+1, -1])
        U, _, VH = npc.svd(Mx, inner_labels=["i", "i*"])
        AL = npc.tensordot(U, VH, axes=("i", "i*")).split_legs().itranspose(["vL", "p", "vR"])
        ALs.append(AL)
        ALC = npc.tensordot(AL, Cs[(i + 1) % L], axes=("vR", "vL")).itranspose(["vL", "p", "vR"])
        err = max(err, float(npc.norm(ALC - ACs[i])))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = UniformMPS(sites, ALs, ARs, ACs, Cs, 1.0, unit_cell_width=unit_cell_width)
    u.diagonal_gauge = True
    u._S = [np.asarray(Ss[i], dtype=float) for i in range(L)]
    return u, err


def schmidt_fixed_point(ARs, Ss, tol=1e-14, maxiter=1000):
    """The Schmidt values that right-canonical tensors AR_i (a uniform MPS of len(ARs) sites) imply, for a state whose
    given Ss are not quite its own: the one-column state cut from a two-column iMPS keeps the first column's Schmidt
    values, which differ from the second column's by the iMPS's breaking of the one-column shift (~1e-10 on the TFI
    chain at chi 15), and TeNPy's plane-wave engine refuses a uniform MPS whose norm test exceeds NORM_TOL.

    The left fixed point rho of the cell's transfer map rho -> sum_s AR^s+ rho AR^s, by power iteration from
    diag(S_0^2) (already close; trace 1), carried through the cell, rho_i = W_i diag(lambda_i) W_i^+ on every bond;
    returns (AR_i' = W_i^+ AR_i W_{i+1}, right isometries again, S_i' = sqrt(lambda_i), {"iterations", "residual"}).
    The state is unchanged; only its gauge and its Schmidt values are made consistent."""
    import tenpy.linalg.np_conserved as npc
    L = len(ARs)
    ARs = [A.copy().itranspose(["vL", "p", "vR"]) for A in ARs]

    def through(rho, A):
        t = npc.tensordot(rho, A, axes=("vL", "vL"))
        t = npc.tensordot(t, A.conj(), axes=[["vL*", "p"], ["vL*", "p*"]])
        return t.ireplace_labels(["vR", "vR*"], ["vL", "vL*"])

    def normed(rho):
        return rho / npc.trace(rho, "vL", "vL*")

    rho = normed(npc.diag(np.asarray(Ss[0], dtype=float) ** 2, ARs[0].get_leg("vL").conj(), labels=["vL", "vL*"]))
    res, it = np.inf, 0
    while it < maxiter and res > tol:
        new = rho
        for A in ARs:
            new = through(new, A)
        new = normed(new)
        res = float(np.max(np.abs(new.to_ndarray() - rho.to_ndarray())))
        rho, it = new, it + 1
    rhos = [rho]
    for A in ARs[:-1]:
        rhos.append(normed(through(rhos[-1], A)))
    Vs, Snew = [], []
    for r in rhos:
        r = (r + r.conj().itranspose(["vL", "vL*"])) / 2          # Hermitian part (roundoff)
        w, V = npc.eigh(r)
        V.iset_leg_labels(["a", "k"])
        Vs.append(V)
        Snew.append(np.sqrt(np.clip(np.real(w), 0.0, None)))
    out = []
    for i, A in enumerate(ARs):
        t = npc.tensordot(Vs[i], A, axes=("a", "vL")).ireplace_label("k", "vL")
        t = npc.tensordot(t, Vs[(i + 1) % L].conj(), axes=("vR", "a*")).ireplace_label("k*", "vR")
        out.append(t.itranspose(["vL", "p", "vR"]))
    return out, Snew, {"iterations": it, "residual": res}


def one_column_state(psi, columns, tol=1e-6):
    """The one-column state of an iMPS invariant under a one-column shift (``infinite.column_shift``): the first
    column's right-canonical tensors (the last with the shift map's unitary polar part appended) and the Schmidt
    values on its bonds. Returns ((tensors, Schmidt values) or None, check)."""
    Bs, check = I.column_shift(psi, columns)
    reasons = []
    if Bs is None:
        reasons.append(check.get("reason", "no shift map"))
    else:
        if 1 - check["overlap_cell"][0] > tol:
            reasons.append(f"1 - |overlap per cell| = {1 - check['overlap_cell'][0]:.3g} > {tol}")
        if check["unitarity_weighted"] > math.sqrt(tol):
            reasons.append(f"shift map not unitary on the weighted Schmidt states ({check['unitarity_weighted']:.3g} > "
                           f"{math.sqrt(tol):.3g})")
        if check.get("charge") and any(check["charge"]):
            reasons.append(f"the shift map carries charge {check['charge']} (columns not neutral)")
    check["ok"] = not reasons
    if reasons:
        check["reason"] = "; ".join(reasons)
        return None, check
    spc = psi.L // columns
    return (Bs, [psi.get_SL(i) for i in range(spc)]), check


def check(spec: ModelSpec):
    """The refusal ``excitations`` makes from the spec alone, before it looks at a state: a finite spec (ValueError).
    ``spinmodel.support_answer`` asks the same function."""
    if not spec.infinite:
        raise ValueError("excitations: spec is not infinite (the plane-wave ansatz runs on infinite MPS; excited "
                         "states of a finite MPS: run.excited)")


def excitations(spec: ModelSpec, psi, dsz: int = 0, kx=(0.0,), n: int = 1, ky=None, columns: int | None = None,
                shift_tol: float = 1e-6, lanczos: dict | None = None, sum_tol: float = 1e-10,
                max_sum_iterations: int = 20000, sum_method: str = "explicit", options: dict | None = None,
                resolve: bool = True) -> dict:
    """Lowest ``n`` excitation energies (above the ground state) of the infinite spec ``spec`` at each momentum in
    ``kx`` (per column, as ``lattice["Ty"]``'s cylinders count them; per site on a chain), in the sector that changes
    S^z by ``dsz`` (U(1) states; a state without charges has one sector, dsz = 0), by the plane-wave ansatz on the
    ground state ``psi`` (an iDMRG state of this spec, e.g. ``gs.psi``; not modified), turned into a uniform MPS by
    ``uniform_from_right``.

    ``ky`` must be None (module docstring: the energies are the lowest over all ky). ``columns``: columns in the unit
    cell (default ``model.columns_of``); ``resolve=False`` keeps the cell as it is (folded momenta). ``lanczos``:
    options of TeNPy's Lanczos/Arnoldi for the effective Hamiltonian (defaults ``LANCZOS``; with n > 1 TeNPy runs
    Arnoldi with N_max vectors kept). ``options``: further
    PlaneWaveExcitationEngine options. ``sum_tol``, ``max_sum_iterations``, ``sum_method``: the geometric sums
    (module docstring; "explicit" or TeNPy's "GMRES").

    Returns {"dsz", "columns", "resolved" (kx resolved by the one-column state), "column_shift" (its check),
    "norm_test" (TeNPy's norm test of the uniform MPS built from psi), "schmidt_refixed" (None, or, where that test
    exceeded NORM_TOL, the recomputation's iterations, residual and new norm test: ``schmidt_fixed_point``),
    "sum_iterations", "eta_max" (slowest transfer-matrix decay per cell of the state used), "gradient" (per site),
    "e0_per_site" (the engine's ground-state energy per site, without the spec's constant), "rows": [{"kx", "p",
    "phase_per_cell", "energies", "energies_check", "residuals", "lanczos_iterations", "wall_s", "warnings",
    "folded", "kx_equivalent"}]}."""
    from tenpy.algorithms.plane_wave_excitation import PlaneWaveExcitationEngine
    from .backends.tenpy_backend import TenpyBackend
    check(spec)
    if psi.finite or psi.L != spec.N:
        raise ValueError(f"excitations: psi must be an infinite MPS with the spec's unit cell ({spec.N} sites)")
    if ky is not None:
        raise Unsupported("excitations: ky is not resolved by the single-site ansatz on a cylinder MPS (module "
                          "docstring); pass ky=None for the lowest level over all ky")
    charged = psi.chinfo.qnumber > 0
    if dsz and not charged:
        raise Unsupported("excitations: the state has no S^z charges; only dsz = 0 (all sectors) is possible")
    symmetry = "U1:Sz" if charged else "none"
    columns = columns_of(spec) if columns is None else int(columns)
    psi = psi.copy()
    I._canonical(psi)
    shift = {"columns": columns}
    spec1, cols1 = spec, columns
    ARs, Ss = [psi.get_B(i, "B") for i in range(psi.L)], [psi.get_SL(i) for i in range(psi.L)]
    if columns > 1 and resolve:
        p1, shift = one_column_state(psi, columns, shift_tol)
        if p1 is not None:
            try:
                spec1 = one_column(spec, columns)
                (ARs, Ss), cols1 = p1, 1
            except ValueError as err:
                shift["ok"] = False
                shift["reason"] = str(err)
    L1 = len(ARs)
    M, _ = TenpyBackend().build(spec1, symmetry)
    # the slowest decay of the state's transfer matrix (per cell of psi, then per cell used) sets how many terms
    # the geometric sums need
    sp = I.transfer_spectrum(psi.copy(), dsz=sorted({0, abs(int(dsz))}), n=1)
    eta_cell = max([rec["abs_eta"][0] for q, rec in sp.items() if rec.get("abs_eta")] or [0.0])
    eta_max = eta_cell ** (L1 / psi.L)
    if 0 < eta_max < 1:
        iters = int(math.ceil(math.log(sum_tol) / math.log(eta_max))) + 10
    else:
        iters = max_sum_iterations
    sum_capped = iters > max_sum_iterations
    iters = min(iters, max_sum_iterations)
    lp = dict(LANCZOS, **(lanczos or {}))
    opts = {"lanczos_params": lp, "sum_method": sum_method, "sum_tol": sum_tol, "sum_iterations": iters}
    opts.update(options or {})
    upsi, gauge_err = uniform_from_right(psi.sites[:L1], ARs, Ss, unit_cell_width=L1)
    # the one-column state keeps the first column's Schmidt values; where they miss the AR's own by more than TeNPy's
    # bar (1.0016e-10 on the TFI chain at chi 15 with numpy's OpenBLAS), they are recomputed (schmidt_fixed_point);
    # states that pass are used unchanged
    norm_test = float(np.linalg.norm(upsi.norm_test()))
    refixed = None
    if norm_test > NORM_TOL:
        ARs, Ss, refixed = schmidt_fixed_point(ARs, Ss)
        upsi, gauge_err = uniform_from_right(psi.sites[:L1], ARs, Ss, unit_cell_width=L1)
        refixed["norm_test"] = float(np.linalg.norm(upsi.norm_test()))
        if refixed["norm_test"] > NORM_TOL:
            raise ValueError(f"excitations: the uniform MPS fails TeNPy's canonical-form test ({norm_test:.3g}, and "
                             f"{refixed['norm_test']:.3g} with the Schmidt values recomputed: {refixed}); converge "
                             f"the ground state further")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eng = PlaneWaveExcitationEngine(upsi, M, opts)
    setup_s = time.time() - t0
    grad = _gradient(eng)
    rows, done = [], {}
    for k in kx:
        k = float(k)
        phase = (k * cols1) % TWO_PI
        p = phase / L1
        key = round(phase, 12) % round(TWO_PI, 12)
        if key in done:          # the same phase per cell (kx folded onto an earlier one): the same problem
            row = dict(done[key], kx=k, same_as=done[key]["kx"])
            if cols1 > 1:
                row["kx_equivalent"] = sorted(float((k + TWO_PI * j / cols1) % TWO_PI) for j in range(cols1))
            rows.append(row)
            continue
        qch = [2 * int(dsz)] if charged else None
        t0 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Es, states, N = eng.run(p, qtotal_change=qch, num_ev=int(n))
        wall = time.time() - t0
        # MomentumMPS.get_X fails in TeNPy 1.1.1 (it reads an attribute L the class never sets): read _X
        checks = [_residual(eng, p, list(st._X)) for st in states]
        row = {"kx": k, "p": p, "phase_per_cell": phase, "energies": [float(np.real(e)) for e in np.atleast_1d(Es)],
               "energies_check": [c[0] for c in checks], "residuals": [c[1] for c in checks],
               "lanczos_iterations": int(N), "wall_s": wall,
               "warnings": sorted({str(w.message) for w in caught})[:5], "folded": cols1 > 1}
        if cols1 > 1:
            row["kx_equivalent"] = sorted(float((k + TWO_PI * j / cols1) % TWO_PI) for j in range(cols1))
        rows.append(row)
        done[key] = row
    return {"dsz": int(dsz), "columns": columns, "resolved": cols1 == 1, "column_shift": shift,
            "spec_used": spec1.name, "spec_hash_used": spec1.hash(), "cell_sites_used": L1, "gauge_err": gauge_err,
            "norm_test": norm_test, "schmidt_refixed": refixed,
            "sum_iterations": iters, "sum_capped": sum_capped, "eta_max": float(eta_max), "sum_tol": sum_tol,
            "lanczos": lp, "gradient": grad, "e0_per_site": float(np.real(eng.energy_density)),
            "setup_s": setup_s, "rows": rows}
