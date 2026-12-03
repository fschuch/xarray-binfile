"""
Runnable examples the pyOpenSci review asked for.

From https://github.com/pyOpenSci/software-submission/issues/373, both
reviewers: ``FolderConventions`` and ``PatternConventions`` had no docstring
examples, and no runnable example built ``ReadSpecs`` or ``WriteSpecs`` by
hand, or used ``order="F"``, ``name_of`` or ``drop_variables``.

The docstring examples run as doctests and the page's blocks through
pytest-markdown-docs, so these tests only check that they are there.
"""

import inspect
import re
from pathlib import Path

import pytest

from xarray_binfile.conventions import FolderConventions, PatternConventions

PROTOCOLS_PAGE = (
    Path(__file__).parents[2] / "docs" / "usage" / "spec-getter-protocols.md"
)


def _python_blocks(markdown: str) -> list[str]:
    """The ``python`` fenced blocks that pytest-markdown-docs runs."""
    blocks = re.findall(
        r"^```python\b([^\n]*)\n(.*?)^```", markdown, re.DOTALL | re.MULTILINE
    )
    return [code for options, code in blocks if "notest" not in options]


@pytest.mark.xfail(strict=True, reason="no docstring example yet")
@pytest.mark.parametrize(
    "cls", [FolderConventions, PatternConventions], ids=lambda cls: cls.__name__
)
def test_the_composite_conventions_have_docstring_examples(cls):
    assert ">>> " in inspect.getdoc(cls)


@pytest.mark.xfail(strict=True, reason="no runnable example on the page yet")
@pytest.mark.parametrize(
    "usage",
    ["ReadSpecs(", "WriteSpecs(", 'order="F"', "name_of=", "drop_variables="],
)
def test_the_protocols_page_runs_an_example_of(usage):
    blocks = _python_blocks(PROTOCOLS_PAGE.read_text())

    assert any(usage in block for block in blocks)
