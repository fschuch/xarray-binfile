"""
An empty selection must load as empty, not as the whole file.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/62:
a slice with a stop of 0 was taken for "up to the end", so the whole file was
read. Lazily, the shape said empty while the values were the full array. With
Dask, which asks for ``slice(0, 0)`` whenever an empty window starts on a chunk
boundary, reductions silently covered everything, or the chunks could not be
joined at all.
"""

import pathlib

import numpy as np
import pytest
import xarray as xr

from xarray_binfile import ReadSpecs
from xarray_binfile.conventions import Layout, StaticFiles

VALUES = np.arange(12.0).reshape(3, 4)


def _reader(path: pathlib.Path) -> ReadSpecs:
    return ReadSpecs(path, "f8", {"x": [0.0, 1.0, 2.0], "y": range(4)}, "u")


@pytest.fixture
def path(tmp_path) -> pathlib.Path:
    path = tmp_path / "u.bin"
    VALUES.tofile(path)
    return path


SELECTIONS = [
    pytest.param(lambda u: u.sel(x=slice(-2, -1)), id="below-grid"),
    pytest.param(lambda u: u.head(x=0), id="head-0"),
    pytest.param(lambda u: u[:0], id="getitem-0"),
    pytest.param(lambda u: u.sel(x=slice(5, 6)), id="above-grid"),
]


@pytest.mark.parametrize("select", SELECTIONS)
def test_empty_selection_loads_empty(path, select):
    ds = xr.open_dataset(path, engine="binfile", read_specs_getter=_reader)

    loaded = select(ds.u).load()

    assert loaded.shape == (0, 4)
    assert loaded.values.shape == (0, 4)


# With Dask chunks the window above the grid also reaches the backend as
# ``slice(0, 0)``, because the end of the array is a chunk boundary.
@pytest.mark.parametrize("select", SELECTIONS)
def test_empty_selection_loads_empty_with_dask_chunks(path, select):
    ds = xr.open_dataset(
        path, engine="binfile", read_specs_getter=_reader, chunks={"x": 1}
    )

    loaded = select(ds.u).load()

    assert loaded.shape == (0, 4)
    assert loaded.values.shape == (0, 4)


@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_mean_of_an_empty_window_from_a_convention_is_nan(tmp_path):
    convention = StaticFiles(Layout({"x": np.arange(3.0), "y": np.arange(4.0)}))
    xr.Dataset({"u": (("x", "y"), VALUES)}).binary_engine.to_file(
        convention.writer, tmp_path
    )
    ds = convention.open(tmp_path)

    mean = ds.u.sel(x=slice(5, 6)).mean().values

    assert np.isnan(mean)


# Found by the selection property test: xarray's indexing adapter, which the
# backend calls, raises IndexError for an empty slice with a negative step,
# because it takes the last element of an empty range. NumPy, and the Dask
# path, which normalizes slices itself, give an empty array.
NEGATIVE_STEPS = [
    pytest.param(slice(1, 1, -1), id="start-is-stop"),
    pytest.param(slice(0, 3, -1), id="start-before-stop"),
    pytest.param(slice(None, -1, -1), id="stop-at-the-end"),
    pytest.param(slice(1, 2, -2), id="larger-step"),
]


@pytest.mark.xfail(strict=True, raises=IndexError, reason="empty range in xarray")
@pytest.mark.parametrize("key", NEGATIVE_STEPS)
def test_an_empty_slice_with_a_negative_step_loads_empty(path, key):
    ds = xr.open_dataset(path, engine="binfile", read_specs_getter=_reader)

    loaded = ds.u.isel(x=key).load()

    assert loaded.shape == VALUES[key].shape == (0, 4)


@pytest.mark.parametrize("key", NEGATIVE_STEPS)
def test_an_empty_slice_with_a_negative_step_loads_empty_with_dask_chunks(path, key):
    ds = xr.open_dataset(
        path, engine="binfile", read_specs_getter=_reader, chunks={"x": 1}
    )

    loaded = ds.u.isel(x=key).load()

    assert loaded.shape == VALUES[key].shape == (0, 4)


# Also found by the property test, and not the backend's to fix: with a
# negative step and a start before the axis, xarray's lazy wrapper combines
# the slice into one of the full length before the backend is called, then
# raises on the mismatch with the empty coordinate. It fails loudly, never
# with wrong values, and stays pinned here until xarray fixes it.
@pytest.mark.xfail(
    strict=True, raises=ValueError, reason="xarray's lazy slice composition"
)
@pytest.mark.parametrize("chunks", [None, {"x": 1}], ids=["lazy", "chunked"])
def test_a_negative_step_from_before_the_axis_selects_nothing(path, chunks):
    ds = xr.open_dataset(
        path, engine="binfile", read_specs_getter=_reader, chunks=chunks
    )
    key = slice(-4, None, -1)

    loaded = ds.u.isel(x=key).load()

    assert loaded.shape == VALUES[key].shape == (0, 4)
