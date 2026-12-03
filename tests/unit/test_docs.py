"""
What the API reference and the test configuration promise.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/76:

- The API reference showed ``__post_init__``, whose docstring was the only
  place saying what a class refuses when built. The reference now hides it,
  so each class docstring says that instead.
- ``limit_memory`` comes from pytest-memray, which is not installed on
  Windows, so pytest warned about an unknown marker there.

From the review itself, https://github.com/pyOpenSci/software-submission/issues/373:

- ``Convention.reader`` and ``Convention.writer`` had no docstrings, so the
  API reference left them out.
- ``StaticFiles``, ``StepIndexedFiles`` and ``TimeStampedFiles`` showed no
  methods and none of the arguments they share, because both sit in a
  private base class that the reference does not render.
"""

import inspect
import re
import tomllib
from pathlib import Path

import pytest

import xarray_binfile.conventions
import xarray_binfile.read
import xarray_binfile.tutorial
import xarray_binfile.write
from xarray_binfile.conventions.getters import _ConventionBase

API_REFERENCE = Path(__file__).parents[2] / "docs" / "references" / "api-reference.rst"

PUBLIC_MODULES = [
    xarray_binfile.read,
    xarray_binfile.write,
    xarray_binfile.conventions,
    xarray_binfile.tutorial,
]


def _raised(docstring: str | None) -> set[str]:
    """The exception names in the ``Raises:`` section of a Google docstring."""
    section = re.search(
        r"^Raises:\n((?:[ \t]+.*\n?|\n)*)", docstring or "", re.MULTILINE
    )
    if section is None:
        return set()
    return set(re.findall(r"^[ \t]{4}(\w+):", section.group(1), re.MULTILINE))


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


@pytest.mark.parametrize(
    "cls", _classes_checked_when_built(), ids=lambda cls: cls.__qualname__
)
def test_the_class_docstring_says_what_building_it_raises(cls):
    assert _raised_when_built(cls) <= _raised(inspect.getdoc(cls))


def test_the_limit_memory_marker_is_registered():
    pyproject = Path(__file__).parents[2] / "pyproject.toml"
    options = tomllib.loads(pyproject.read_text())["tool"]["pytest"]["ini_options"]

    assert any(line.startswith("limit_memory") for line in options.get("markers", []))


def _public_classes():
    classes = {
        obj
        for module in PUBLIC_MODULES
        for name, obj in vars(module).items()
        if inspect.isclass(obj)
        and not name.startswith("_")
        and obj.__module__.startswith("xarray_binfile")
    }
    return sorted(classes, key=lambda cls: cls.__qualname__)


UNDOCUMENTED = {"Convention.reader", "Convention.writer"}


def _public_methods():
    return [
        pytest.param(
            cls,
            name,
            id=f"{cls.__qualname__}.{name}",
            marks=pytest.mark.xfail(strict=True, reason="no docstring")
            if f"{cls.__qualname__}.{name}" in UNDOCUMENTED
            else (),
        )
        for cls in _public_classes()
        for name, member in inspect.getmembers(cls, inspect.isfunction)
        if not name.startswith("_") and member.__module__.startswith("xarray_binfile")
    ]


def _automodule_options(module: str) -> list[str]:
    """The option lines of the ``automodule`` directive for ``module``."""
    block = re.search(
        rf"^\.\. automodule:: {re.escape(module)}\n((?:[ \t]+:.*\n)*)",
        API_REFERENCE.read_text(),
        re.MULTILINE,
    )
    assert block is not None, f"no automodule for {module}"
    return [line.strip() for line in block.group(1).splitlines()]


def _attributes(docstring: str | None) -> list[str]:
    """The names in the ``Attributes:`` section of a Google docstring."""
    section = re.search(
        r"^Attributes:\n((?:[ \t]+.*\n?|\n)*)", docstring or "", re.MULTILINE
    )
    assert section is not None
    return re.findall(r"^[ \t]{4}(\w+)\b", section.group(1), re.MULTILINE)


SHIPPED_CONVENTIONS = sorted(
    (
        cls
        for cls in _public_classes()
        if issubclass(cls, _ConventionBase)
    ),
    key=lambda cls: cls.__qualname__,
)


def test_some_public_methods_are_found():
    assert len(_public_methods()) >= 20


@pytest.mark.parametrize(("cls", "name"), _public_methods())
def test_every_public_method_has_a_docstring(cls, name):
    assert inspect.getdoc(getattr(cls, name))


@pytest.mark.xfail(strict=True, reason="inherited members are not rendered")
def test_the_conventions_reference_shows_inherited_members():
    options = _automodule_options("xarray_binfile.conventions")

    assert any(option.startswith(":inherited-members:") for option in options)


def test_the_shipped_conventions_are_found():
    assert {cls.__name__ for cls in SHIPPED_CONVENTIONS} == {
        "StaticFiles",
        "StepIndexedFiles",
        "TimeStampedFiles",
    }


@pytest.mark.xfail(strict=True, reason="the shared arguments are not rendered")
def test_the_reference_renders_the_shared_arguments():
    text = API_REFERENCE.read_text()

    assert ".. _shared-convention-arguments:" in text
    assert ".. autoclass:: xarray_binfile.conventions.getters._ConventionBase" in text


@pytest.mark.xfail(strict=True, reason="the classes do not point to them")
@pytest.mark.parametrize(
    "cls", SHIPPED_CONVENTIONS, ids=lambda cls: cls.__qualname__
)
def test_a_shipped_convention_points_to_the_shared_arguments(cls):
    docstring = inspect.getdoc(cls)

    assert ":ref:`shared-convention-arguments`" in docstring
    for name in _attributes(inspect.getdoc(_ConventionBase)):
        assert f"``{name}``" in docstring
