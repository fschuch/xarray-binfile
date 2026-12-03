"""
What the API reference and the test configuration promise.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/76:

- The API reference showed ``__post_init__``, whose docstring was the only
  place saying what a class refuses when built. The reference now hides it,
  so each class docstring says that instead.
- ``limit_memory`` comes from pytest-memray, which is not installed on
  Windows, so pytest warned about an unknown marker there.
"""

import inspect
import re
import sys
from pathlib import Path

import pytest

import xarray_binfile.conventions
import xarray_binfile.read
import xarray_binfile.tutorial
import xarray_binfile.write

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[import-not-found,unused-ignore]

PUBLIC_MODULES = [
    xarray_binfile.read,
    xarray_binfile.write,
    xarray_binfile.conventions,
    xarray_binfile.tutorial,
]


def _raised(docstring: str | None) -> set[str]:
    """The exception names in the ``Raises:`` section of a Google docstring."""
    section = re.search(r"^Raises:\n((?:[ \t]+.*\n?|\n)*)", docstring or "", re.M)
    if section is None:
        return set()
    return set(re.findall(r"^[ \t]{4}(\w+):", section.group(1), re.M))


def _raised_when_built(cls) -> set[str]:
    """What the ``__post_init__`` of ``cls`` and its bases say they raise."""
    return {
        name
        for base in cls.__mro__
        if "__post_init__" in vars(base)
        for name in _raised(inspect.getdoc(vars(base)["__post_init__"]))
    }


def _classes_checked_when_built():
    classes = {
        obj
        for module in PUBLIC_MODULES
        for name, obj in vars(module).items()
        if inspect.isclass(obj)
        and not name.startswith("_")
        and obj.__module__.startswith("xarray_binfile")
        and _raised_when_built(obj)
    }
    return sorted(classes, key=lambda cls: cls.__qualname__)


def test_some_classes_are_checked_when_built():
    assert len(_classes_checked_when_built()) >= 5


@pytest.mark.xfail(strict=True, reason="#76: only __post_init__ says what it raises")
@pytest.mark.parametrize(
    "cls", _classes_checked_when_built(), ids=lambda cls: cls.__qualname__
)
def test_the_class_docstring_says_what_building_it_raises(cls):
    assert _raised_when_built(cls) <= _raised(inspect.getdoc(cls))


@pytest.mark.xfail(strict=True, reason="#76: the marker is not registered")
def test_the_limit_memory_marker_is_registered():
    pyproject = Path(__file__).parents[2] / "pyproject.toml"
    options = tomllib.loads(pyproject.read_text())["tool"]["pytest"]["ini_options"]

    assert any(line.startswith("limit_memory") for line in options.get("markers", []))
