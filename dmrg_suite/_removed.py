"""Refusing what a release removed. A script written for an earlier version that uses a removed name, attribute,
keyword or command stops with what to use instead (CHANGELOG.md), not with Python's bare "has no attribute" or
"unexpected keyword argument".

Each module keeps its own table ``_REMOVED = {name: what to use instead}`` beside the code that replaced the name:
- a module's removed names: ``def __getattr__(name): _removed.refuse_name(__name__, name, _REMOVED)`` (PEP 562);
- a class's removed attributes: a class attribute ``_REMOVED`` and
  ``def __getattr__(self, name): _removed.refuse_attribute(self, name, self._REMOVED)``;
- a function's removed keywords: the decorator ``@_removed.refuse_keywords(keyword="what instead", ...)``;
- the command line's removed subcommands: ``cli._REMOVED``.
``tests/test_removed.py`` finds every table and checks that each entry is gone and refused with its text.
"""
from __future__ import annotations

import functools

SINCE = "2.0.0"


class RemovedName(ImportError):
    """A removed module-level name. An ImportError, so that ``from module import name`` shows the message too: Python
    drops the message of an AttributeError there."""


def refuse_name(module: str, name: str, removed: dict):
    """The body of a module's ``__getattr__``: a removed name raises RemovedName with its replacement, any other name
    the usual AttributeError."""
    if name in removed:
        raise RemovedName(f"{module}.{name} was removed in dmrg_suite {SINCE}; instead: {removed[name]}")
    raise AttributeError(f"module {module!r} has no attribute {name!r}")


def refuse_attribute(obj, name: str, removed: dict):
    """The body of a class's ``__getattr__``: a removed attribute raises AttributeError with its replacement."""
    cls = type(obj)
    if name in removed:
        raise AttributeError(f"{cls.__module__}.{cls.__qualname__}.{name} was removed in dmrg_suite {SINCE}; "
                             f"instead: {removed[name]}")
    raise AttributeError(f"{cls.__name__!r} object has no attribute {name!r}")


def refuse_keywords(**removed):
    """Decorator: a call with a removed keyword raises TypeError with its replacement; every other call goes through
    unchanged. The wrapped function keeps its signature (``inspect.signature``) and lists the keywords in
    ``removed_keywords``."""
    def wrap(fn):
        where = f"{fn.__module__}.{fn.__qualname__}"

        @functools.wraps(fn)
        def call(*args, **kwargs):
            for k in kwargs:
                if k in removed:
                    raise TypeError(f"{where}(): the keyword {k}= was removed in dmrg_suite {SINCE}; "
                                    f"instead: {removed[k]}")
            return fn(*args, **kwargs)
        call.removed_keywords = dict(removed)
        return call
    return wrap
