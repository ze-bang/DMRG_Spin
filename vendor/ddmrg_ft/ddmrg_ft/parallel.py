r"""Thread and process parallelism policy.

Block-sparse tensor networks do *many small* BLAS calls, not a few big ones.
On a many-core machine the thread pool inside OpenBLAS/MKL then costs far more
than it saves -- on the development machine a :math:`109\times109`
``np.linalg.solve`` took **2.3 s** with the default thread pool and **0.08 ms**
pinned to one thread, a factor of nearly :math:`3\times10^4`.

So the package pins BLAS to a single thread by default and gets its parallelism
where it is embarrassingly available instead: every frequency of a spectral
function is an independent variational problem (``n_jobs`` in
:meth:`ThermalDDMRG.spectrum`).

Override with the environment variable ``DDMRG_FT_BLAS_THREADS`` or by calling
:func:`set_blas_threads` explicitly.
"""

from __future__ import annotations

import os

__all__ = ["set_blas_threads", "get_blas_threads", "blas_threads"]

_CURRENT = None


def set_blas_threads(n: int = 1) -> int:
    """Limit BLAS/LAPACK to ``n`` threads.  Returns the value actually applied."""
    global _CURRENT
    n = max(1, int(n))
    applied = False
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(limits=n)
        applied = True
    except Exception:                                        # pragma: no cover
        pass
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, str(n))
    _CURRENT = n if applied else None
    return n


def get_blas_threads():
    """The limit this module applied, or ``None`` if it could not be enforced."""
    return _CURRENT


class blas_threads:
    """Context manager: temporarily change the BLAS thread limit."""

    def __init__(self, n: int):
        self.n = n
        self._ctx = None

    def __enter__(self):
        try:
            import threadpoolctl
            self._ctx = threadpoolctl.threadpool_limits(limits=self.n)
        except Exception:                                    # pragma: no cover
            self._ctx = None
        return self

    def __exit__(self, *exc):
        if self._ctx is not None:
            self._ctx.__exit__(*exc)
        return False
