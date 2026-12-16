"""Progress lines of long runs, on the ``dmrg_suite`` logger, and the one switch that prints them.

While a TeNPy ground-state search runs (finite DMRG, excited states, iDMRG), the backend writes one INFO line per
finished sweep, plus one at the start and one at the end of the run (``backends/tenpy_backend.py``, "Progress lines");
``anyons.flux_ramp`` writes one per flux step. Each line is written when its sweep finishes. Python shows INFO lines
only where logging is configured, so do one of these:

- configure logging in the driver, e.g. ``logging.basicConfig(level=logging.INFO)`` (the lines then go wherever the
  driver's logging goes, with its format);
- or set the environment variable ``DMRG_SUITE_LOG=info`` (also ``1``, ``on``, ``true``, ``yes``; ``debug`` for
  DEBUG lines too). Importing dmrg_suite then attaches a handler to the ``dmrg_suite`` logger that writes each line to
  stderr with a timestamp and flushes it at once. Those lines stop there (they are not passed on to the root logger),
  so a driver that also configures logging does not print them twice.

Unset, empty, ``0``, ``off``, ``false`` or ``no`` (the default) attaches nothing, and the output is as before. TeNPy's
own logger (``tenpy``) stays at WARNING either way: each TeNPy run sets it, as earlier versions did.
"""
from __future__ import annotations

import logging
import os
import sys
import warnings

ENV = "DMRG_SUITE_LOG"
_LEVELS = {"1": logging.INFO, "on": logging.INFO, "true": logging.INFO, "yes": logging.INFO, "info": logging.INFO,
           "debug": logging.DEBUG}
_OFF = {"", "0", "off", "false", "no"}
FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"
_HANDLER = "dmrg_suite:DMRG_SUITE_LOG"      # name of the handler this module attaches


def configure_from_env(value: str | None = None) -> logging.Handler | None:
    """Apply ``DMRG_SUITE_LOG`` (or ``value``, if given) to the ``dmrg_suite`` logger and return the stderr handler it
    attached, or None. Importing dmrg_suite calls it once; calling it again replaces what an earlier call attached (and
    with an "off" value removes it, restoring the logger's level and propagation)."""
    raw = os.environ.get(ENV, "") if value is None else value
    key = str(raw).strip().lower()
    log = logging.getLogger("dmrg_suite")
    old = [h for h in log.handlers if h.get_name() == _HANDLER]
    for h in old:
        log.removeHandler(h)
    if old:
        log.setLevel(logging.NOTSET)
        log.propagate = True
    if key in _OFF:
        return None
    if key not in _LEVELS:
        warnings.warn(f"{ENV}={raw!r} is not understood (use info, debug or 0); no progress lines are printed",
                      stacklevel=2)
        return None
    handler = logging.StreamHandler(sys.stderr)        # flushes after every line
    handler.set_name(_HANDLER)
    handler.setFormatter(logging.Formatter(FORMAT))
    log.addHandler(handler)
    log.setLevel(_LEVELS[key])
    log.propagate = False
    return handler
