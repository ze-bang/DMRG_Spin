"""Shared test settings: a test that needs an engine this environment lacks is skipped, not failed.

With both engines (physics-tenpy and block2) installed every test runs. With one of them, a test is skipped when

- it is marked ``@pytest.mark.engines("tenpy", "block2")`` and one of the named engines is missing (tests that compare
  the engines, or list what each one claims), or
- it raises ``BackendNotInstalled``, or imports a missing engine's module, while it runs: the engine is chosen inside
  the test, often by its parameters (``test_x[block2-SU2]``).

The same holds for the two optional packages: a test that imports a missing ``ddmrg_ft`` (the correction-vector
engine, ``pip install ./vendor/ddmrg_ft``) or ``spin_model`` (``pip install ".[models]"``) is skipped. A missing engine
or optional package is the only failure turned into a skip; with everything installed nothing is skipped this way.
"""
import pytest

from dmrg_suite.backends import BackendNotInstalled, available_backends

HAVE = set(available_backends())
ENGINE_MODULES = {"tenpy": "tenpy", "pyblock2": "block2", "block2": "block2"}
OPTIONAL_MODULES = {"ddmrg_ft": "pip install ./vendor/ddmrg_ft", "spin_model": 'pip install ".[models]"'}


def _importable(name):
    import importlib.util
    return importlib.util.find_spec(name) is not None


def pytest_configure(config):
    config.addinivalue_line("markers", "engines(*names): needs these engines installed ('tenpy', 'block2')")


def pytest_runtest_setup(item):
    for mark in item.iter_markers("engines"):
        missing = [b for b in mark.args if b not in HAVE]
        if missing:
            pytest.skip(f"needs {', '.join(missing)} installed")


def missing_engine(exc) -> str | None:
    """The reason to skip if ``exc`` says an engine is not installed, else None."""
    if isinstance(exc, BackendNotInstalled):
        return str(exc).split(". ")[0]
    if isinstance(exc, ModuleNotFoundError):
        root = (exc.name or "").split(".")[0]
        engine = ENGINE_MODULES.get(root)
        if engine and engine not in HAVE:
            return f"needs {engine} installed"
        if root in OPTIONAL_MODULES and not _importable(root):
            return f"needs {root} installed ({OPTIONAL_MODULES[root]})"
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if call.excinfo is None or not rep.failed or call.when not in ("setup", "call"):
        return
    reason = missing_engine(call.excinfo.value)
    if reason:
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), (item.location[1] or 0) + 1, f"Skipped: {reason}")
