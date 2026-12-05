r"""Trotter (TEBD) and TDVP imaginary-time evolution.

TEBD is used for the nearest-neighbour chains that dominate this workflow;
:func:`tdvp_imaginary_time` is the fallback for long-range or periodic models,
where a Trotter splitting does not exist.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from ..linalg.symtensor import SymTensor, tensordot
from ..mps.mpo import MPO, MPOEnvironment, OneSiteEffH, TwoSiteEffH, split_two_site
from ..mps.mps import MPS
from .dmrg import two_site_theta
from .krylov import lanczos_expm

__all__ = ["bond_hamiltonians", "make_gates", "tebd_sweep", "tebd_imaginary_time",
           "tdvp_imaginary_time", "taylor_imaginary_step"]


def bond_hamiltonians(sites, terms, L: int):
    """Split a term list into per-bond dense operators ``h[i]`` on sites ``(i, i+1)``.

    On-site terms are assigned to a neighbouring bond (each exactly once).
    Raises if any term is not nearest-neighbour.
    """
    d = [s.dim for s in sites]
    h = [np.zeros((d[i] * d[i + 1],) * 2, dtype=complex) for i in range(L - 1)]
    for strength, ops in terms:
        js = sorted(j for j, _ in ops)
        if len(ops) == 1:
            j = js[0]
            b = j if j < L - 1 else L - 2
            o = sites[j].get_dense(ops[0][1])
            left = (j == b)
            h[b] += strength * (np.kron(o, np.eye(d[b + 1])) if left
                                else np.kron(np.eye(d[b]), o))
        elif len(ops) == 2 and js[1] - js[0] == 1:
            b = js[0]
            od = {j: name for j, name in ops}
            h[b] += strength * np.kron(sites[b].get_dense(od[b]),
                                       sites[b + 1].get_dense(od[b + 1]))
        else:
            raise ValueError(f"TEBD needs nearest-neighbour terms; got sites {js}. "
                             "Use method='tdvp' for this model.")
    return h


def make_gates(sites, h_bonds, dt: complex):
    """``exp(dt * h_b)`` for every bond, as ``SymTensor``\\s ``[p0,p1,p0*,p1*]``."""
    gates = []
    for b, h in enumerate(h_bonds):
        d0, d1 = sites[b].dim, sites[b + 1].dim
        U = expm(dt * h)
        if np.max(np.abs(U.imag)) < 1e-14:
            U = U.real.copy()
        U = U.reshape(d0, d1, d0, d1)
        legs = [sites[b].leg, sites[b + 1].leg, sites[b].leg.conj(), sites[b + 1].leg.conj()]
        g = SymTensor.from_ndarray(U, legs, labels=["p0", "p1", "p0*", "p1*"])
        lost = np.linalg.norm(U - g.to_ndarray())
        if lost > 1e-9 * max(np.linalg.norm(U), 1.0):
            raise RuntimeError(f"gate on bond {b} breaks the charge rule (lost {lost:.2e})")
        gates.append(g)
    return gates


def _apply_gate(psi: MPS, b: int, gate: SymTensor, chi_max, cutoff, direction="right"):
    psi.move_center_to(b if direction == "right" else b + 1, chi_max=chi_max, cutoff=cutoff)
    theta = two_site_theta(psi, b)
    theta = tensordot(gate, theta, (["p0*", "p1*"], ["p0", "p1"]))
    theta = theta.transpose(["vL", "p0", "p1", "vR"]).iset_leg_labels(
        ["vL", "p0", "p1", "vR"])
    return split_two_site(psi, b, theta, direction, chi_max, cutoff)


def tebd_sweep(psi: MPS, gates_even, gates_odd, chi_max, cutoff, order: int = 2):
    """One Trotter step.  ``gates_*`` already contain the right time-step fractions."""
    L = psi.L
    even = list(range(0, L - 1, 2))
    odd = list(range(1, L - 1, 2))
    err = 0.0
    for group, gates in ((even, gates_even), (odd, gates_odd), (even, gates_even)):
        for b in group:
            err += _apply_gate(psi, b, gates[b], chi_max, cutoff)
    return err


def _trotter_schedule(dt: float, order: int):
    """Return the list of ``(parity, fraction)`` sub-steps of one Trotter step."""
    if order == 1:
        return [("even", 1.0), ("odd", 1.0)]
    if order == 2:
        return [("even", 0.5), ("odd", 1.0), ("even", 0.5)]
    if order == 4:
        # Suzuki's fractal decomposition: U2(s dt)^2 U2((1-4s) dt) U2(s dt)^2
        s = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
        seq = []
        for f in (s, s, 1 - 4 * s, s, s):
            seq += [("even", 0.5 * f), ("odd", f), ("even", 0.5 * f)]
        # merge adjacent even steps
        merged = []
        for p, f in seq:
            if merged and merged[-1][0] == p == "even":
                merged[-1] = (p, merged[-1][1] + f)
            else:
                merged.append((p, f))
        return merged
    raise ValueError(f"unsupported Trotter order {order}")


def tebd_imaginary_time(psi: MPS, h_bonds, tau: float, dtau: float = 0.05,
                        chi_max: int = 200, cutoff: float = 1e-12, order: int = 2,
                        normalize: bool = True, callback=None):
    r"""Evolve ``psi`` by :math:`e^{-\tau H}` in steps of ``dtau``.

    Returns ``(psi, info)``; the accumulated log-norm is tracked so that
    partition functions can be reconstructed.
    """
    n_steps = int(round(tau / dtau))
    dtau = tau / max(n_steps, 1)
    sched = _trotter_schedule(dtau, order)
    cache: dict[float, list] = {}
    for _, f in sched:
        if f not in cache:
            cache[f] = make_gates(psi.sites, h_bonds, -dtau * f)
    L = psi.L
    even = list(range(0, L - 1, 2))
    odd = list(range(1, L - 1, 2))
    log_norm = 0.0
    trunc = 0.0
    for step in range(n_steps):
        for parity, f in sched:
            group = even if parity == "even" else odd
            gates = cache[f]
            for b in group:
                trunc += _apply_gate(psi, b, gates[b], chi_max, cutoff)
        if normalize:
            psi.move_center_to(0, chi_max=chi_max, cutoff=cutoff)
            n = psi.get_T(0).norm()
            psi.set_T(0, psi.get_T(0) / n)
            log_norm += np.log(n)
        if callback is not None:
            callback(step + 1, (step + 1) * dtau, psi, log_norm)
    return psi, {"log_norm": log_norm, "trunc_err": trunc, "n_steps": n_steps,
                 "dtau": dtau, "chi": psi.max_chi}


def taylor_imaginary_step(psi: MPS, H: MPO, dtau: float, order: int = 4,
                          chi_max: int = 200, cutoff: float = 1e-12) -> MPS:
    r"""One step of :math:`e^{-\delta\tau H}` by a Taylor series in the MPO.

    Each term is one MPO application followed by a compression, so the bond
    dimension grows by a factor :math:`D` per order and is then truncated --
    unlike TDVP, which is confined to the two-site tangent space and can only
    add :math:`d` per sweep.  That is exactly what a cold start needs.

    Accurate while :math:`\delta\tau\,\lVert H\rVert \lesssim 1`, so it is used
    with small steps and only for the warm-up.
    """
    total = psi.copy()
    term = psi.copy()
    coef = 1.0
    for k in range(1, order + 1):
        term = H.apply(term, chi_max=chi_max, cutoff=cutoff)
        coef *= -dtau / k
        total = total.add(term, 1.0, coef, chi_max=chi_max, cutoff=cutoff)
    return total


def tdvp_imaginary_time(psi: MPS, H: MPO, tau: float, dtau: float = 0.05,
                        chi_max: int = 200, cutoff: float = 1e-12,
                        normalize: bool = True, krylov_dim: int = 20, callback=None,
                        warmup_steps: int = 4, warmup_dtau: float | None = None,
                        warmup_order: int = 4, warmup_chi: int = None):
    r"""Two-site TDVP for :math:`e^{-\tau H}`: works for any MPO (long range, PBC).

    Each two-site block is evolved forward by ``dtau/2`` and the shared single
    site backward, the standard symmetric 2TDVP sweep.  With a complete manifold
    this is exact to machine precision per step.

    **Warm-up.** Started from a product state, two-site TDVP grows each bond by
    at most a factor :math:`d` per sweep.  For a nearest-neighbour Hamiltonian
    that keeps up; for a long-ranged one (any 2D lattice mapped onto a chain) it
    does not, and the weight it cannot represent is :math:`O(\delta\tau)` -- a
    one-off error that degrades the whole run from second to *first* order, and
    which neither ``chi_max`` nor ``cutoff`` can repair (measured: with the
    *complete* manifold the error is unchanged).  ``warmup_steps`` Taylor steps
    are therefore taken first, since an MPO application multiplies the bond
    dimension by :math:`D` rather than adding :math:`d`.  Set
    ``warmup_steps=0`` to disable.  ``warmup_dtau`` defaults to ``dtau/5``;
    more warm-up is *not* monotonically better -- on the 6-site triangular
    cluster 16 steps at 0.01 was 5.5e-2, seventy times worse than 4 steps, so
    the knob to reach for is a smaller step, not more of them.
    """
    L = psi.L
    log_norm = 0.0
    n_warm = 0
    if warmup_steps > 0 and tau > 0:
        # A handful of *untruncated* Taylor steps: starting from chi = 1 the
        # bond dimension grows by a factor D per MPO application, so three or
        # four steps reach the working chi while each one is still cheap.  This
        # is what opens the directions two-site TDVP cannot reach on its own.
        # The warm-up step size must SCALE WITH dtau, or it silently becomes the
        # accuracy floor: with it pinned at 0.01 the 6-site triangular cluster
        # sat at 5.4e-4 in <H>_T no matter how small dtau got (0.02, 0.01 and
        # 0.005 all gave 5.42e-4), because shrinking dtau never touched the
        # warm-up.  Dropping the warm-up step to 0.002 took the same run to
        # 3.0e-5.  A fifth of dtau is small enough to stay out of the way while
        # still opening the bond directions in a few applications.
        dw = dtau / 5.0 if warmup_dtau is None else warmup_dtau
        dw = min(dw, tau / warmup_steps)
        # Each MPO application inflates the bond dimension by D before it is
        # compressed, so the warm-up is the most expensive part of a step --
        # roughly 2-3x the cost of the sweep.  Capping it is tempting but was
        # measured to cost accuracy badly (on an L=8 J1-J2 chain a cap of 32
        # took the result from 8e-6 back to 7e-4), so the default keeps the
        # full `chi_max` and `warmup_chi` is left as an explicit lever.
        wchi = chi_max if warmup_chi is None else min(chi_max, warmup_chi)
        for _ in range(warmup_steps):
            if tau <= 1e-14:
                break
            psi = taylor_imaginary_step(psi, H, dw, order=warmup_order,
                                        chi_max=wchi, cutoff=cutoff)
            psi.canonical_form(chi_max=wchi, cutoff=cutoff, normalize=False)
            if normalize:
                psi.move_center_to(0, chi_max=wchi, cutoff=cutoff)
                n = psi.get_T(0).norm()
                psi.set_T(0, psi.get_T(0) / n)
                log_norm += np.log(n)
            tau -= dw
            n_warm += 1
        if tau <= 1e-14:
            return psi, {"log_norm": log_norm, "n_steps": n_warm, "dtau": dw,
                         "chi": psi.max_chi, "warmup_steps": n_warm}

    n_steps = int(round(tau / dtau))
    dtau = tau / max(n_steps, 1)
    for step in range(n_steps):
        psi.canonical_form(chi_max=chi_max, cutoff=cutoff, normalize=False)
        env = MPOEnvironment(psi, H, psi)
        for direction, rng in (("right", range(L - 1)), ("left", range(L - 2, -1, -1))):
            for i in rng:
                psi.move_center_to(i if direction == "right" else i + 1,
                                   chi_max=chi_max, cutoff=cutoff)
                theta = two_site_theta(psi, i)
                heff = TwoSiteEffH(env, i)
                theta = lanczos_expm(heff.matvec, theta, -0.5 * dtau, n_max=krylov_dim)
                split_two_site(psi, i, theta, direction, chi_max, cutoff)
                env.del_LP(i + 1)
                env.del_RP(i + 1)
                # backward evolution of the single site shared by consecutive bonds
                j = i + 1 if direction == "right" else i
                last = (direction == "right" and i == L - 2) or (direction == "left" and i == 0)
                if not last:
                    psi.move_center_to(j)
                    heff1 = OneSiteEffH(env, j)
                    t = lanczos_expm(heff1.matvec, psi.get_T(j), +0.5 * dtau, n_max=krylov_dim)
                    psi.set_T(j, t)
                    env.del_LP(j + 1)
                    env.del_RP(j)
        if normalize:
            psi.move_center_to(0, chi_max=chi_max, cutoff=cutoff)
            n = psi.get_T(0).norm()
            psi.set_T(0, psi.get_T(0) / n)
            log_norm += np.log(n)
        if callback is not None:
            callback(step + 1, (step + 1) * dtau, psi, log_norm)
    return psi, {"log_norm": log_norm, "n_steps": n_steps, "dtau": dtau,
                 "chi": psi.max_chi, "warmup_steps": n_warm}
