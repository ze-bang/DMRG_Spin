"""The vendored packages (vendor/<name>/<name>, e.g. spin_model) are importable wherever the tests run.

Regression: tests/test_sg.py imported spin_model at module level while CI installed only the pip extras, so every CI
run stopped at collection ("No module named 'spin_model'"). test_sg.py now skips without spin_model, so this test is
what keeps a missing vendored package from silently skipping its tests: CI installs every vendored package
(.github/workflows/ci.yml), and job environments put each one on the path. A tree without vendor/ passes trivially.
A run that goes without them on purpose (to check that their tests skip) sets DMRG_SUITE_WITHOUT_VENDORED=1."""
import importlib.util
import os
from pathlib import Path

import pytest

VENDOR = Path(__file__).resolve().parent.parent / "vendor"


def vendored_packages():
    """Names of the vendored packages: vendor/<name>/ holding a pyproject.toml and a package folder <name>/."""
    if not VENDOR.is_dir():
        return []
    return sorted(d.name for d in VENDOR.iterdir()
                  if (d / "pyproject.toml").is_file() and (d / d.name / "__init__.py").is_file())


@pytest.mark.tier0
@pytest.mark.skipif(os.environ.get("DMRG_SUITE_WITHOUT_VENDORED") == "1",
                    reason="DMRG_SUITE_WITHOUT_VENDORED=1: this run goes without the vendored packages on purpose")
def test_vendored_packages_are_importable():
    missing = [name for name in vendored_packages() if importlib.util.find_spec(name) is None]
    assert not missing, (f"vendored packages not importable: {missing}; install them "
                         f"(pip install --no-deps -e vendor/<name>) or put vendor/<name> on PYTHONPATH; "
                         f"a run without them on purpose sets DMRG_SUITE_WITHOUT_VENDORED=1")
