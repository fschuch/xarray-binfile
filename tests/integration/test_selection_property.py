"""
Any outer selection reads the same values as NumPy on the array in memory.

From the pyOpenSci review, https://github.com/pyOpenSci/software-submission/issues/373:
the empty-selection bug (#62) sat just outside the fixed cases in the tests,
and a property test over random selections, empty ones included, would have
caught it. Each example writes a small file, in either byte order and memory
order, and draws one indexer per dimension: an integer, a slice with any
start, stop and step (out of range or empty included), or a sorted list of
positions (empty included). The selection is compared with NumPy along three
read paths:

- whole: the file is loaded, then selected in memory;
- lazy: the selection reaches the backend, which reads only that part;
- chunked: Dask splits the file into random chunks and asks the backend for
  the part of each chunk the selection touches.
"""

import pathlib
import tempfile

import numpy as np
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as npst

from xarray_binfile import ReadSpecs

from .test_empty_selection import EMPTY_LIST_RAISES

DTYPES = st.sampled_from(["<f4", ">f4", "<f8", ">f8", "<i4", ">i8"])
SHAPES = npst.array_shapes(min_dims=1, max_dims=3, min_side=1, max_side=6)


def _indexer(size: int) -> st.SearchStrategy:
    bound = st.none() | st.integers(-2 * size, 2 * size)
    step = st.none() | st.integers(-size - 1, size + 1).filter(bool)
    return st.one_of(
        st.integers(-size, size - 1),
        # Until the backend works around xarray's IndexError, see
        # test_an_empty_slice_with_a_negative_step_loads_empty.
        st.builds(slice, bound, bound, step).filter(
            lambda key: len(range(size)[key]) or (key.step or 1) > 0
        ),
        # Until the backend works around old xarray's ValueError, see
        # test_an_empty_list_of_positions_loads_empty.
        st.lists(st.integers(0, size - 1), unique=True, min_size=EMPTY_LIST_RAISES).map(
            sorted
        ),
    )


def _outer(values: np.ndarray, indexers: list) -> np.ndarray:
    """Select each axis on its own, as ``isel`` does with lists."""
    for axis in reversed(range(values.ndim)):
        values = values[(slice(None),) * axis + (indexers[axis],)]
    return values


@settings(max_examples=150, deadline=None)
@given(
    data=st.data(),
    dtype=DTYPES,
    shape=SHAPES,
    order=st.sampled_from(["C", "F"]),
)
def test_a_selection_reads_what_numpy_selects(data, dtype, shape, order):
    values = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    dims = [f"d{axis}" for axis in range(len(shape))]
    coords = {dim: np.arange(size) for dim, size in zip(dims, shape, strict=True)}
    indexers = [
        data.draw(_indexer(size), label=dim)
        for dim, size in zip(dims, shape, strict=True)
    ]
    chunks = {
        dim: data.draw(st.integers(1, size))
        for dim, size in zip(dims, shape, strict=True)
    }
    selection = dict(zip(dims, indexers, strict=True))
    expected = _outer(values, indexers)

    def reader(path: pathlib.Path, /) -> ReadSpecs:
        return ReadSpecs(path, dtype, coords, "v", order=order)

    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "v.bin"
        values.ravel(order=order).tofile(path)

        def open_v(**kwargs) -> xr.Dataset:
            return xr.open_dataset(
                path, engine="binfile", read_specs_getter=reader, **kwargs
            )

        with open_v() as whole:
            loaded = whole["v"].load().isel(selection).values
        with open_v() as lazy:
            read = lazy["v"].isel(selection).load().values
        with open_v(chunks=chunks) as chunked:
            computed = chunked["v"].isel(selection).compute().values

    for path_name, result in {
        "whole": loaded,
        "lazy": read,
        "chunked": computed,
    }.items():
        assert result.shape == expected.shape, path_name
        np.testing.assert_array_equal(result, expected, err_msg=path_name)
