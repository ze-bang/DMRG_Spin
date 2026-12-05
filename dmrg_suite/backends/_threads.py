"""BLAS thread control for engines that thread through BLAS (TeNPy).

``blas_threads(n)`` holds every BLAS library loaded in the process at ``n`` threads inside the block and restores the
previous counts after it. It uses threadpoolctl when installed; without it, it can still set FlexiBLAS (through its C
interface); otherwise it changes nothing and says so in its record, and the count is whatever the BLAS library read
from the environment (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS) at start-up.
"""
from __future__ import annotations

import contextlib


@contextlib.contextmanager
def blas_threads(n: int):
    """Yields a record {"requested", "method", "libraries": [{"api", "library", "threads_before"}]}."""
    rec = {"requested": int(n), "method": "none", "libraries": []}
    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError:
        threadpool_limits = None
    if threadpool_limits is not None:
        rec["method"] = "threadpoolctl"
        rec["libraries"] = [{"api": d.get("user_api"), "library": d.get("internal_api"),
                             "threads_before": d.get("num_threads")} for d in threadpool_info()
                            if d.get("user_api") == "blas"]
        with threadpool_limits(limits=int(n), user_api="blas"):
            yield rec
        return
    from .block2_backend import loaded_flexiblas      # ctypes only; does not import block2
    libs = loaded_flexiblas()
    if not libs:
        yield rec
        return
    rec["method"] = "flexiblas"
    before = [lib.flexiblas_get_num_threads() for lib in libs]
    rec["libraries"] = [{"api": "blas", "library": "flexiblas", "threads_before": b} for b in before]
    try:
        for lib in libs:
            lib.flexiblas_set_num_threads(int(n))
        yield rec
    finally:
        for lib, b in zip(libs, before):
            lib.flexiblas_set_num_threads(b)
