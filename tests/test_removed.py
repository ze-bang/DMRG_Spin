"""What a release removed is refused by name with what to use instead (dmrg_suite/_removed.py). Every table of the
package is found from its source and every entry checked: the name, attribute, keyword or command is gone, and using
it raises with the replacement in the message, also through ``from module import name``."""
import importlib
import inspect
import re
from pathlib import Path

import pytest

import dmrg_suite
from dmrg_suite import cli

PKG = Path(dmrg_suite.__file__).resolve().parent


def modules_with_refusals():
    """Every module of the package whose source calls one of _removed's refusals."""
    out = []
    for path in sorted(PKG.rglob("*.py")):
        calls = re.search(r"\b_removed\.refuse_(name|attribute|keywords)\b", path.read_text())
        if calls and path.name != "_removed.py":
            parts = path.relative_to(PKG.parent).with_suffix("").parts
            out.append(".".join(p for p in parts if p != "__init__"))
    return out


@pytest.mark.tier0
@pytest.mark.parametrize("module", modules_with_refusals())
def test_removed_names_are_refused_with_their_replacement(module):
    m = importlib.import_module(module)
    for name, instead in getattr(m, "_REMOVED", {}).items():
        assert name not in vars(m), f"{module}.{name} is defined again: take it out of {module}._REMOVED"
        with pytest.raises(ImportError, match=re.escape(instead)):
            getattr(m, name)
        with pytest.raises(ImportError, match=re.escape(instead)):
            exec(f"from {module} import {name}", {})
    assert not hasattr(m, "no_such_name"), "a name that never existed must stay a plain AttributeError"
    for cls in [v for v in vars(m).values() if isinstance(v, type) and "_REMOVED" in vars(v)]:
        obj = object.__new__(cls)
        for name, instead in cls._REMOVED.items():
            assert name not in dir(cls), f"{cls.__qualname__}.{name} is defined again"
            with pytest.raises(AttributeError, match=re.escape(instead)):
                getattr(obj, name)
        assert not hasattr(obj, "no_such_attribute")
    for fn in [v for v in vars(m).values() if inspect.isfunction(v) and hasattr(v, "removed_keywords")]:
        params = inspect.signature(fn).parameters
        for kw, instead in fn.removed_keywords.items():
            assert kw not in params, f"{fn.__qualname__} takes {kw}= again"
            with pytest.raises(TypeError, match=re.escape(instead)):
                fn(**{kw: None})


@pytest.mark.tier0
def test_removed_commands_are_refused_with_their_replacement(capsys):
    for cmd, instead in getattr(cli, "_REMOVED", {}).items():
        with pytest.raises(SystemExit) as e:
            cli.main([cmd])
        assert e.value.code == 2
        err = capsys.readouterr().err
        assert f"dmrg {cmd} was removed" in err and instead in err


@pytest.mark.tier0
def test_release_notes_name_every_removal():
    """CHANGELOG.md names every removed name (`name`), keyword (`name=)`) and command (`dmrg name`), so that nothing
    is removed without a release note."""
    notes = PKG.parent / "CHANGELOG.md"
    if not notes.is_file():
        pytest.skip("CHANGELOG.md is not installed with the package")
    text = notes.read_text()
    wanted = [f"dmrg {cmd}" for cmd in getattr(cli, "_REMOVED", {})]
    for module in modules_with_refusals():
        m = importlib.import_module(module)
        wanted += [f"{n}`" for n in getattr(m, "_REMOVED", {})]
        for v in vars(m).values():
            if isinstance(v, type) and "_REMOVED" in vars(v):
                wanted += [f"{n}`" for n in v._REMOVED]
            if inspect.isfunction(v):
                wanted += [f"{k}=)" for k in getattr(v, "removed_keywords", {})]
    missing = [w for w in wanted if w not in text]
    assert not missing, f"CHANGELOG.md does not name {missing}"
