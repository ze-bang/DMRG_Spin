r"""Ground-state DMRG (two-site, Lanczos) -- used for :math:`T=0` reference runs
and as a consistency check on the purification machinery."""

from __future__ import annotations

import numpy as np

from ..linalg.symtensor import SymTensor, tensordot
from ..mps.mpo import MPO, MPOEnvironment, TwoSiteEffH, split_two_site
from ..mps.mps import MPS
from .krylov import lanczos_ground_state

__all__ = ["two_site_theta", "dmrg_ground_state"]


def two_site_theta(psi: MPS, i: int) -> SymTensor:
    """Contract sites ``i, i+1`` into a tensor labelled ``['vL','p0','p1','vR']``."""
    A = psi.get_T(i).replace_label("p", "p0")
    B = psi.get_T(i + 1).replace_label("p", "p1")
    return tensordot(A, B, (["vR"], ["vL"]))


def dmrg_ground_state(psi: MPS, H: MPO, chi_max: int = 100, n_sweeps: int = 10,
                      cutoff: float = 1e-12, tol: float = 1e-10, lanczos_max: int = 40,
                      verbose: bool = False):
    """Two-site DMRG.  Modifies ``psi`` in place and returns ``(E, info)``."""
    psi.canonical_form(chi_max=chi_max, cutoff=cutoff)
    env = MPOEnvironment(psi, H, psi)
    L = psi.L
    E = np.inf
    hist = []
    for sweep in range(n_sweeps):
        E_sweep = np.inf
        max_err = 0.0
        for direction, rng in (("right", range(L - 1)), ("left", range(L - 2, -1, -1))):
            for i in rng:
                psi.move_center_to(i if direction == "right" else i + 1,
                                   chi_max=chi_max, cutoff=cutoff)
                theta = two_site_theta(psi, i)
                heff = TwoSiteEffH(env, i)
                E_loc, theta, _ = lanczos_ground_state(heff.matvec, theta, n_max=lanczos_max)
                err = split_two_site(psi, i, theta, direction, chi_max, cutoff)
                max_err = max(max_err, err)
                env.del_LP(i + 1)
                env.del_RP(i + 1)
                E_sweep = min(E_sweep, E_loc)
        hist.append(E_sweep)
        if verbose:
            print(f"  [dmrg] sweep {sweep + 1}: E = {E_sweep:.12f}, "
                  f"chi = {psi.max_chi}, trunc = {max_err:.2e}")
        if abs(E_sweep - E) < tol * max(abs(E_sweep), 1.0):
            E = E_sweep
            break
        E = E_sweep
    psi.canonical_form(chi_max=chi_max, cutoff=cutoff)
    return E, {"sweeps": len(hist), "energies": hist, "chi": psi.max_chi}
