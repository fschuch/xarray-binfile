"""
The tutorial's ``DatasetGenerator``.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/72:

- The random generator was a class attribute shared by every instance, so two
  fresh generators gave different data, and it could not be passed in.
- ``Generator.random`` only takes native float32/float64, so other dtypes
  (big-endian, integers, float16, complex, bool) failed.
- ``coord_attrs`` were dropped, and ``attrs`` went on the variable while the
  backend puts them on the Dataset.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from xarray_binfile.conventions import Layout, StepIndexedFiles
from xarray_binfile.tutorial import DatasetGenerator

PATHS = [Path("ux-0000.bin"), Path("ux-0001.bin")]

xfail_72 = pytest.mark.xfail(
    strict=True, reason="https://github.com/fschuch/xarray-binfile/issues/72"
)


def _convention(dtype="<f4", **kwargs):
    return StepIndexedFiles(Layout({"x": np.arange(4)}, dtype=dtype, **kwargs))


@xfail_72
def test_fresh_generators_give_the_same_data():
    reader = _convention().reader

    first = DatasetGenerator(reader)(iter(PATHS))
    second = DatasetGenerator(reader)(iter(PATHS))

    xr.testing.assert_identical(first, second)


@xfail_72
def test_each_call_gives_the_same_data():
    generator = DatasetGenerator(_convention().reader)

    xr.testing.assert_identical(generator(iter(PATHS)), generator(iter(PATHS)))


@xfail_72
def test_the_seed_changes_the_data():
    reader = _convention().reader

    first = DatasetGenerator(reader, seed=1)(iter(PATHS))
    second = DatasetGenerator(reader, seed=2)(iter(PATHS))

    assert not first.equals(second)


@xfail_72
def test_a_generator_can_be_given_as_seed():
    reader = _convention().reader

    given = DatasetGenerator(reader, seed=np.random.default_rng(5))(iter(PATHS))
    seeded = DatasetGenerator(reader, seed=5)(iter(PATHS))

    xr.testing.assert_identical(given, seeded)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("<f4", id="f4"),
        pytest.param("<f8", id="f8"),
        pytest.param(">f4", id="big-f4", marks=xfail_72),
        pytest.param(">f8", id="big-f8", marks=xfail_72),
        pytest.param("<f2", id="f2", marks=xfail_72),
        pytest.param("<c8", id="c8", marks=xfail_72),
        pytest.param("<i4", id="i4", marks=xfail_72),
        pytest.param(">i8", id="big-i8", marks=xfail_72),
        pytest.param("i1", id="i1", marks=xfail_72),
        pytest.param("u1", id="u1", marks=xfail_72),
        pytest.param("?", id="bool", marks=xfail_72),
    ],
)
def test_any_dtype_is_generated(dtype):
    dataset = DatasetGenerator(_convention(dtype).reader)(iter(PATHS))

    values = dataset["ux"].values
    assert values.dtype == np.dtype(dtype)
    # Not a constant array, so integers are not all zeros.
    assert len(np.unique(values)) > 1


@pytest.mark.parametrize(
    "dtype", ["<f4", "<f8", pytest.param("<c16", marks=xfail_72)]
)
def test_floats_are_in_the_unit_interval(dtype):
    dataset = DatasetGenerator(_convention(dtype).reader)(iter(PATHS))

    values = dataset["ux"].values
    # Both parts for complex; for real floats the imaginary part is zero.
    for part in (values.real, values.imag):
        assert ((part >= 0) & (part < 1)).all()


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("<i4", marks=xfail_72),
        pytest.param("i1", marks=xfail_72),
        pytest.param("u1", marks=xfail_72),
    ],
)
def test_integers_are_small_and_not_negative(dtype):
    dataset = DatasetGenerator(_convention(dtype).reader)(iter(PATHS))

    values = dataset["ux"].values
    assert ((values >= 0) & (values < 100)).all()


@xfail_72
def test_attrs_match_the_backend(tmp_path):
    convention = _convention(coord_attrs={"x": {"units": "m"}})

    def reader(path):
        return replace(convention.reader(path), attrs={"case": "demo"})

    generated = DatasetGenerator(reader)(iter(PATHS))
    generated.binary_engine.to_file(convention.writer, tmp_path)

    read = xr.open_mfdataset(
        sorted(tmp_path.glob("*.bin")), engine="binfile", read_specs_getter=reader
    ).load()

    assert generated.attrs == {"case": "demo"}
    assert generated["ux"].attrs == {}
    assert generated["x"].attrs == {"units": "m"}
    xr.testing.assert_identical(generated, read)
