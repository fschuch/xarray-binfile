"""
Provides a utility for generating xarray Datasets with random data.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import xarray as xr

from xarray_binfile.read.array import coordinates_dataset
from xarray_binfile.read.file_metadata import ReadSpecs, ReadSpecsGetterProtocol

# Integers are drawn from [0, _INTEGER_STOP), small enough for any dtype.
_INTEGER_STOP = 100


def _unit_interval(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype
) -> np.ndarray:
    """
    Draw floats uniform in ``[0, 1)`` with the precision of ``dtype``.

    Args:
        rng: The random number generator to draw from.
        shape: Shape of the array.
        dtype: A float or complex dtype; a complex one gives its parts' type.

    Returns:
        A random array of the native float type of ``dtype``.
    """
    real = np.finfo(dtype).dtype
    # A float64 draw just below 1 rounds up to 1.0 in float16 or float32,
    # so cap it at the largest value below 1 in the narrower type.
    below_one = np.nextafter(real.type(1), real.type(0))
    return np.minimum(rng.random(shape).astype(real), below_one)


def _random_values(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype
) -> np.ndarray:
    """
    Draw random values of any NumPy dtype.

    Floats are uniform in ``[0, 1)``, and so are both parts of a complex
    number. Integers are uniform in ``[0, 100)``, booleans are fair coin
    flips. The values are drawn and then cast to ``dtype`` in native byte
    order, as the backend reads files.

    Args:
        rng: The random number generator to draw from.
        shape: Shape of the array.
        dtype: Data type of the array.

    Returns:
        A random array of ``shape`` and ``dtype``.

    Raises:
        TypeError: If ``dtype`` is not a boolean, integer, float or complex type.
    """
    values: np.ndarray
    if dtype.kind == "f":
        values = _unit_interval(rng, shape, dtype)
    elif dtype.kind == "c":
        values = _unit_interval(rng, shape, dtype) + 1j * _unit_interval(
            rng, shape, dtype
        )
    elif dtype.kind in "iu":
        values = rng.integers(0, _INTEGER_STOP, shape)
    elif dtype.kind == "b":
        values = rng.random(shape) < 0.5
    else:
        error_message = (
            f"Cannot generate random values of dtype {dtype}; use a boolean, "
            "integer, float or complex type."
        )
        raise TypeError(error_message)
    return values.astype(dtype.newbyteorder("="))


@dataclass(frozen=True)
class DatasetGenerator:
    """
    Utility that generates synthetic datasets from read specs metadata.

    This helper is intended for tutorials and tests where you want deterministic
    mock data that follows the same metadata conventions expected by the backend:
    the generated Dataset has the coordinates, coordinate attributes and Dataset
    attributes the backend would read from files described by the same specs.

    Values follow the file's dtype: floats are uniform in ``[0, 1)``, and so
    are both parts of a complex number; integers are uniform in ``[0, 100)``;
    booleans are fair coin flips.

    Attributes:
        read_specs_getter: A callable that generates read specifications for binary files.
        seed: Seed of the random numbers. Every call starts from it, so the same
            paths always give the same data. Pass a ``numpy.random.Generator``
            to draw from it instead, or ``None`` for fresh entropy each call.
            Defaults to 1234.
    """

    read_specs_getter: ReadSpecsGetterProtocol
    seed: int | np.random.Generator | None = 1234

    def _get_dataset(self, metadata: ReadSpecs, rng: np.random.Generator) -> xr.Dataset:
        """
        Generate a single-variable Dataset matching ``metadata``.

        Args:
            metadata: Metadata describing the dataset.
            rng: The random number generator to draw from.

        Returns:
            A random xarray Dataset.
        """
        dataset = coordinates_dataset(metadata)
        values = _random_values(rng, metadata.shape, np.dtype(metadata.dtype))
        dataset[metadata.name] = (metadata.dims, values)
        return dataset

    def __call__(self, iter_filepath: Iterator[Path]) -> xr.Dataset:
        """
        Generate and combine datasets for the provided file paths.

        Each path is converted to ``ReadSpecs`` using ``read_specs_getter``.
        A synthetic variable is generated for each metadata object, and all
        of them are combined by their coordinates, as ``open_mfdataset`` does
        with the files, so integer and boolean variables keep their dtype.

        Args:
            iter_filepath: An iterator over file paths.

        Returns:
            The combined xarray Dataset.
        """
        rng = np.random.default_rng(self.seed)
        datasets = [
            self._get_dataset(metadata, rng)
            for metadata in map(self.read_specs_getter, iter_filepath)
        ]
        # Like open_mfdataset: concatenating along shared dims, instead of
        # merging with an outer join, leaves no NaN gaps to turn ints into floats.
        # Given Datasets, it returns a Dataset.
        return cast(
            "xr.Dataset",
            xr.combine_by_coords(
                datasets, join="outer", compat="no_conflicts", combine_attrs="override"
            ),
        )
