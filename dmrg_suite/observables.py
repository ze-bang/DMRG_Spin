"""Observables built from measured correlations: the static structure factor."""
from __future__ import annotations

import numpy as np


def structure_factor(positions, C, qs) -> np.ndarray:
    """S(q) = (1/N) sum_ij exp(i q . (r_i - r_j)) C_ij for each q of ``qs`` (C: an N x N correlation matrix, e.g.
    <S^z_i S^z_j>; positions: (N, 2)). Real for a symmetric real C."""
    r = np.asarray(positions, float)
    C = np.asarray(C)
    out = []
    for q in qs:
        ph = np.exp(1j * r @ np.asarray(q, float))
        out.append(np.real(ph @ C @ ph.conj()) / len(r))
    return np.array(out)
