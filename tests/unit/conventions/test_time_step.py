"""
Which ``time_step`` and time values ``StepIndexedFiles`` takes.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/76:

- ``time_step`` was not checked. ``0.0`` read every file at time 0 and
  raised ``ZeroDivisionError`` on write; ``inf`` read every file at time
  ``inf`` and wrote time 1.0 as step 0; ``nan`` read every time as NaN.
  It must now be finite and positive, checked when the convention is built.
- A NaN or infinite time value reached ``round()`` and raised a raw
  ``ValueError`` or ``OverflowError``. It is now a ``LayoutMismatchError``,
  as other times off the step grid are.
"""

import pathlib

import numpy as np
import pytest
import xarray as xr

from xarray_binfile.conventions import Layout, LayoutMismatchError, StepIndexedFiles

LAYOUT = Layout({"x": np.arange(2)})


def _array(time):
    return xr.DataArray(
        np.zeros((2, len(time))),
        coords={"x": np.arange(2), "time": time},
        name="u",
    )


@pytest.mark.xfail(strict=True, reason="#76: time_step is not checked")
@pytest.mark.parametrize(
    "time_step",
    [
        pytest.param(0.0, id="zero"),
        pytest.param(-0.5, id="negative"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="inf"),
        pytest.param(-float("inf"), id="-inf"),
    ],
)
def test_time_step_must_be_finite_and_positive(time_step):
    with pytest.raises(ValueError, match="time_step must be a finite positive"):
        StepIndexedFiles(LAYOUT, time_step=time_step)


@pytest.mark.parametrize("time_step", [None, 0.25, 2, np.float32(0.5)])
def test_a_finite_positive_time_step_or_none_is_accepted(time_step):
    convention = StepIndexedFiles(LAYOUT, time_step=time_step)

    specs = convention.reader(pathlib.Path("u-0004.bin"))

    assert specs.coords["time"].tolist() == [4 * (time_step or 1)]


@pytest.mark.xfail(strict=True, reason="#76: round() raises ValueError/OverflowError")
@pytest.mark.parametrize("time_step", [None, 0.5], ids=["steps", "time_step"])
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="inf"),
        pytest.param(-float("inf"), id="-inf"),
    ],
)
def test_a_non_finite_time_is_a_layout_mismatch(time_step, value):
    specs = StepIndexedFiles(LAYOUT, time_step=time_step).writer(_array([value]))

    with pytest.raises(LayoutMismatchError, match="not a finite number"):
        next(specs)
