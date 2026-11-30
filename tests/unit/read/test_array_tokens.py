"""
What the backend array carries into Dask graphs and tokens.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/75:

- The array kept the whole ``ReadSpecs``, coordinates included, so every
  pickled task carried them (800 KB for a 400 KB file). It now keeps only
  what a read needs: the path, the dtype on disk, the shape and the order.
- It had no ``__dask_tokenize__``, so tokenizing it pickled all of that,
  and a rewritten file gave the same token. The token now covers those
  fields plus the file's ``st_mtime_ns`` and ``st_size``, taken when the
  array is built.
"""

import os
import pickle

import dask.base
import numpy as np
import pytest
import xarray as xr

from xarray_binfile.read.array import BinaryEngineBackendArray
from xarray_binfile.read.file_metadata import ReadSpecs

xfail_75 = pytest.mark.xfail(
    strict=True, reason="https://github.com/fschuch/xarray-binfile/issues/75"
)

SIZE = 100_000
COORDS = {"x": np.linspace(0, 1, SIZE)}


@pytest.fixture
def path(tmp_path):
    file = tmp_path / "u.bin"
    np.arange(SIZE, dtype="<f4").tofile(file)
    return file


def _specs(path, coords=COORDS, **kwargs):
    return ReadSpecs(path, "<f4", coords, "u", **kwargs)


def _array(path, **kwargs):
    return BinaryEngineBackendArray(_specs(path, **kwargs))


# --- Size ---------------------------------------------------------------------


@xfail_75
def test_a_pickled_array_leaves_the_coordinates_out(path):
    assert len(pickle.dumps(_array(path))) < 1_000


@xfail_75
def test_a_dask_graph_leaves_the_coordinates_out(path):
    dataset = xr.open_dataset(
        path, engine="binfile", read_specs_getter=_specs, chunks={}
    )

    graph = dict(dataset["u"].data.__dask_graph__())

    assert len(pickle.dumps(graph)) < 10_000


def test_an_unpickled_array_still_reads(path):
    array = pickle.loads(pickle.dumps(_array(path)))

    values = np.asarray(array[xr.core.indexing.BasicIndexer((slice(0, 3),))])

    assert values.tolist() == [0, 1, 2]


# --- Token --------------------------------------------------------------------


def test_the_same_file_gives_the_same_token(path):
    assert dask.base.tokenize(_array(path)) == dask.base.tokenize(_array(path))


@xfail_75
def test_a_rewritten_file_gives_another_token(path):
    before = dask.base.tokenize(_array(path))
    np.zeros(SIZE, dtype="<f4").tofile(path)
    os.utime(path, ns=(2_000_000_000_000_000_000, 2_000_000_000_000_000_000))

    assert dask.base.tokenize(_array(path)) != before


def test_the_token_is_taken_when_the_array_is_built(path):
    # One array object keeps one token, as xarray keeps the mtime it opened.
    array = _array(path)
    before = dask.base.tokenize(array)
    os.utime(path, ns=(2_000_000_000_000_000_000, 2_000_000_000_000_000_000))

    assert dask.base.tokenize(array) == before


@xfail_75
def test_the_token_does_not_depend_on_the_coordinates(path):
    # The coordinates label the data; they do not change what is read.
    other = {"x": np.arange(SIZE)}

    assert dask.base.tokenize(_array(path)) == dask.base.tokenize(
        _array(path, coords=other)
    )


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"order": "F"}, id="order"),
        pytest.param({"dtype": ">f4"}, id="byte-order"),
    ],
)
def test_the_token_depends_on_how_the_file_is_read(path, change):
    dtype = change.pop("dtype", "<f4")
    changed = BinaryEngineBackendArray(ReadSpecs(path, dtype, COORDS, "u", **change))

    assert dask.base.tokenize(changed) != dask.base.tokenize(_array(path))
