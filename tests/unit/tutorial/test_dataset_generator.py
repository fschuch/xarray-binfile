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
from xarray_binfile.tutorial.dataset_generator import _random_values

PATHS = [Path("ux-0000.bin"), Path("ux-0001.bin")]


def _convention(dtype="<f4", **kwargs):
    return StepIndexedFiles(Layout({"x": np.arange(4)}, dtype=dtype, **kwargs))


def test_fresh_generators_give_the_same_data():
    reader = _convention().reader

    first = DatasetGenerator(reader)(iter(PATHS))
    second = DatasetGenerator(reader)(iter(PATHS))

    xr.testing.assert_identical(first, second)


def test_each_call_gives_the_same_data():
    generator = DatasetGenerator(_convention().reader)

    xr.testing.assert_identical(generator(iter(PATHS)), generator(iter(PATHS)))


def test_the_seed_changes_the_data():
    reader = _convention().reader

    first = DatasetGenerator(reader, seed=1)(iter(PATHS))
    second = DatasetGenerator(reader, seed=2)(iter(PATHS))

    assert not first.equals(second)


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
        pytest.param(">f4", id="big-f4"),
        pytest.param(">f8", id="big-f8"),
        pytest.param("<f2", id="f2"),
        pytest.param("<c8", id="c8"),
        pytest.param("<i4", id="i4"),
        pytest.param(">i8", id="big-i8"),
        pytest.param("i1", id="i1"),
        pytest.param("u1", id="u1"),
        pytest.param("?", id="bool"),
    ],
)
def test_any_dtype_is_generated(dtype):
    dataset = DatasetGenerator(_convention(dtype).reader)(iter(PATHS))

    values = dataset["ux"].values
    # In native byte order, as the backend reads files.
    assert values.dtype == np.dtype(dtype).newbyteorder("=")
    # Not a constant array, so integers are not all zeros.
    assert len(np.unique(values)) > 1


@pytest.mark.parametrize("dtype", ["<f4", "<f8", "<c16"])
def test_floats_are_in_the_unit_interval(dtype):
    dataset = DatasetGenerator(_convention(dtype).reader)(iter(PATHS))

    values = dataset["ux"].values
    # Both parts for complex; for real floats the imaginary part is zero.
    for part in (values.real, values.imag):
        assert ((part >= 0) & (part < 1)).all()


@pytest.mark.parametrize(
    "dtype",
    [
        "<i4",
        "i1",
        "u1",
    ],
)
def test_integers_are_small_and_not_negative(dtype):
    dataset = DatasetGenerator(_convention(dtype).reader)(iter(PATHS))

    values = dataset["ux"].values
    assert ((values >= 0) & (values < 100)).all()


@pytest.mark.parametrize("dtype", ["<f4", ">i4", "?"])
def test_generated_data_matches_what_the_backend_reads(tmp_path, dtype):
    # Integers and booleans keep their dtype across time steps, as they do
    # when open_mfdataset reads the files back.
    convention = _convention(dtype, coord_attrs={"x": {"units": "m"}})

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


@pytest.mark.parametrize("dtype", ["U4", "M8[s]"])
def test_other_dtypes_are_refused_by_name(dtype):
    generator = DatasetGenerator(_convention(dtype).reader)
    paths = iter(PATHS)

    with pytest.raises(TypeError, match="Cannot generate random values of dtype"):
        generator(paths)


class _AlmostOne:
    """A generator whose every draw is the largest float64 below 1."""

    def random(self, shape):
        return np.full(shape, np.nextafter(1.0, 0.0))


@pytest.mark.xfail(
    strict=True, reason="https://github.com/fschuch/xarray-binfile/pull/96"
)
@pytest.mark.parametrize("dtype", ["<f2", "<f4", ">f4", "<c8"])
def test_floats_rounded_to_a_smaller_dtype_stay_below_one(dtype):
    # Cast to float16 or float32, a float64 draw near 1 rounds up to 1.0.
    values = _random_values(_AlmostOne(), (3,), np.dtype(dtype))

    for part in (values.real, values.imag):
        assert (part < 1).all()
