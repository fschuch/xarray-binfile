"""
What ``Layout`` and ``ReadSpecs`` check about coordinates and order.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/76:

- ``Layout.shape`` used ``np.size`` and ``ReadSpecs.shape`` used ``len``, so
  they disagreed on scalar and 2-D coordinates. Both now require 1-D
  coordinates when built.
- ``Layout.validate`` compared coordinates with NaN unequal to NaN, so an
  array failed against its own layout.
- ``order`` was not checked: ``"K"`` wrote a file that could not be read.
  Both now take exactly ``"C"`` or ``"F"``.
"""

import dask.array
import numpy as np
import pytest
import xarray as xr

from xarray_binfile.conventions import Layout
from xarray_binfile.read.file_metadata import ReadSpecs


def _layout(coords, **kwargs):
    return Layout(coords, **kwargs)


def _specs(coords, **kwargs):
    return ReadSpecs("u.bin", "<f8", coords, "u", **kwargs)


BUILDERS = [pytest.param(_layout, id="Layout"), pytest.param(_specs, id="ReadSpecs")]


# --- Coordinates --------------------------------------------------------------


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize(
    "coord",
    [
        pytest.param(5, id="scalar"),
        pytest.param(np.zeros((2, 3)), id="2-D"),
        pytest.param([[1, 2], [3, 4]], id="nested-list"),
    ],
)
def test_coordinates_must_be_one_dimensional(build, coord):
    with pytest.raises(ValueError, match="'y' must be one-dimensional"):
        build({"x": np.arange(3), "y": coord})


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize(
    "coord",
    [
        pytest.param([0, 1, 2], id="list"),
        pytest.param(range(3), id="range"),
        pytest.param(np.arange(3), id="ndarray"),
        pytest.param(xr.DataArray(np.arange(3)), id="DataArray"),
        pytest.param(dask.array.arange(3, chunks=1), id="dask"),
    ],
)
def test_one_dimensional_coordinates_give_the_same_shape(build, coord):
    assert build({"x": coord, "y": np.arange(2)}).shape == (3, 2)


def _never_computed():  # pragma: no cover - runs only if computed
    pytest.fail("the Dask coordinate was computed")


@pytest.mark.parametrize("build", BUILDERS)
def test_dask_coordinates_are_not_computed(build):
    coord = dask.array.from_delayed(
        dask.delayed(_never_computed)(), shape=(3,), dtype=float
    )

    assert build({"x": coord}).shape == (3,)


# --- NaN ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.array([0.0, np.nan, 2.0]), id="float"),
        pytest.param(np.array([0j, complex(np.nan, 0), 2j]), id="complex"),
        pytest.param(
            np.array(["2026-01-01", "NaT", "2026-01-03"], dtype="datetime64[ns]"),
            id="datetime",
        ),
    ],
)
def test_an_array_with_nan_coordinates_fits_its_own_layout(values):
    array = xr.DataArray(np.zeros(3), coords={"x": values}, name="u")

    Layout({"x": values}).validate(array)


def test_string_coordinates_are_still_compared():
    layout = Layout({"x": np.array(["a", "b", "c"])})

    layout.validate(xr.DataArray(np.zeros(3), coords={"x": ["a", "b", "c"]}))


# --- Order --------------------------------------------------------------------


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("order", ["K", "A", "c", "f", ""])
def test_order_must_be_c_or_f(build, order):
    with pytest.raises(ValueError, match="order must be 'C' or 'F'"):
        build({"x": np.arange(3)}, order=order)


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("order", ["C", "F"])
def test_c_and_f_orders_are_accepted(build, order):
    assert build({"x": np.arange(3)}, order=order).order == order
