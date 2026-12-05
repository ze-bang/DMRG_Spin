r"""``ddmrg_ft`` -- finite-temperature spectral functions by purification + DDMRG.

The workflow computes

.. math::
    I_A(k,\omega) = -\frac1\pi \mathrm{Im}\,
    \langle\Psi_T| A_k^\dagger \frac{1}{\omega+i\eta-\mathcal L} A_k |\Psi_T\rangle,
    \qquad \mathcal L = H_P - H_Q,

directly in the frequency domain, where :math:`|\Psi_T\rangle =
e^{-\beta H_P/2}|\Psi_\infty\rangle` is the purified thermal state and
:math:`\mathcal L` is the Liouvillian on the doubled Hilbert space, whose
eigenvalues are the energy *differences* :math:`E_m - E_n`.

Quick start
-----------
>>> from ddmrg_ft import HeisenbergChain, finite_temperature_spectral_function
>>> import numpy as np
>>> model = HeisenbergChain(L=20)
>>> res = finite_temperature_spectral_function(
...     model, beta=2.0, omegas=np.linspace(0, 4, 41), eta=0.1,
...     momentum=np.pi/2, chi_thermal=200, chi_cv=100, n_jobs=8)
>>> res.sum_rule()                                       # doctest: +SKIP
"""

import os as _os

from .parallel import blas_threads, get_blas_threads, set_blas_threads

# Block-sparse contractions issue many *small* BLAS calls; a multi-threaded
# BLAS then spends all its time in thread handover.  Pin it to one thread and
# take the parallelism over frequencies instead (`n_jobs`).  See parallel.py.
set_blas_threads(int(_os.environ.get("DDMRG_FT_BLAS_THREADS", "1")))

from .linalg.charges import ChargeInfo, LegCharge, LegPipe
from .linalg.symtensor import SymTensor
from .mps.site import FermionSite, PurificationSite, Site, SpinHalfSite, SpinSite
from .mps.mps import MPS
from .mps.mpo import MPO, MPOGraph, identity_mpo
from .models.spin_chain import (HeisenbergChain, PurifiedModel, SpinChain,
                                StaggeredFieldChain, TransverseFieldIsing, XXChain,
                                XXZChain)
from .algorithms.dmrg import dmrg_ground_state
from .algorithms.tebd import tebd_imaginary_time, tdvp_imaginary_time
from .algorithms.ddmrg import DDMRGSolver, correction_vector
from .algorithms.spectral import (SpectralResult, ThermalDDMRG, ThermalState,
                                  finite_temperature_spectral_function)
from .benchmark.ed_reference import (EDReference, ed_spectral_function,
                                     momentum_operator_dense, qed_spectral_function)

__version__ = "0.1.0"

__all__ = [
    "ChargeInfo", "LegCharge", "LegPipe", "SymTensor",
    "Site", "SpinHalfSite", "SpinSite", "FermionSite", "PurificationSite",
    "MPS", "MPO", "MPOGraph", "identity_mpo",
    "SpinChain", "PurifiedModel", "XXZChain", "HeisenbergChain", "XXChain",
    "StaggeredFieldChain", "TransverseFieldIsing",
    "dmrg_ground_state", "tebd_imaginary_time", "tdvp_imaginary_time",
    "DDMRGSolver", "correction_vector",
    "ThermalDDMRG", "ThermalState", "SpectralResult",
    "finite_temperature_spectral_function",
    "set_blas_threads", "get_blas_threads", "blas_threads",
    "EDReference", "ed_spectral_function", "momentum_operator_dense",
    "qed_spectral_function",
    "__version__",
]
