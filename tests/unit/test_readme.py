"""
What the README and the About page promise.

From the pyOpenSci review, https://github.com/pyOpenSci/software-submission/issues/373:

- The README did not link the stacked variables tutorial, and had no
  citation section, although the repository has a ``CITATION.cff``.
- The About page said the Write tutorial shows the netCDF and Zarr
  conversions, but the tutorial only mentioned them.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
README = ROOT / "README.md"
TUTORIALS = sorted((ROOT / "docs" / "tutorials").glob("*.ipynb"))
DOCS_URL = "https://docs.fschuch.com/xarray-binfile/"


def _code(notebook: Path) -> str:
    cells = json.loads(notebook.read_text())["cells"]
    return "\n".join(
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
    )


@pytest.mark.parametrize(
    "tutorial",
    [
        pytest.param(
            path,
            id=path.stem,
            marks=pytest.mark.xfail(strict=True, reason="not linked yet")
            if path.stem == "stacked-variables"
            else (),
        )
        for path in TUTORIALS
    ],
)
def test_the_readme_links_every_tutorial(tutorial):
    assert f"{DOCS_URL}tutorials/{tutorial.stem}.html" in README.read_text()


@pytest.mark.xfail(strict=True, reason="no citation section yet")
def test_the_readme_says_how_to_cite():
    readme = README.read_text()

    assert re.search(r"^## Citation$", readme, re.MULTILINE)
    assert "CITATION.cff" in readme


@pytest.mark.xfail(strict=True, reason="the tutorial only mentions them")
@pytest.mark.parametrize("writer", [".to_netcdf(", ".to_zarr("])
def test_the_write_tutorial_shows_the_conversions(writer):
    assert writer in _code(ROOT / "docs" / "tutorials" / "write.ipynb")
