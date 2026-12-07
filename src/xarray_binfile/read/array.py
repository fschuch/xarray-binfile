"""
Defines a backend array for reading binary files in Xarray.
"""

from typing import Any

import numpy as np
import xarray as xr
from xarray.backends import BackendArray
from xarray.core import indexing

from xarray_binfile.read.file_metadata import ReadSpecs


def _empty_as_slice(key: Any, size: int, *, arrays: bool) -> Any:
    """
    Spell an empty selection along one axis as ``slice(0, 0)``.

    xarray's indexing adapter fails on two spellings of nothing:

    - a slice with a negative step, which it splits into a forward read and a
      reversal using the last element of its range, raising ``IndexError``
      when that range is empty;
    - before xarray 2026.9, an empty array of positions, whose minimum it
      takes, raising ``ValueError``.

    ``slice(0, 0)`` selects the same nothing and takes the forward path.

    On an xarray that handles both, this is a no-op, so it stays until the
    xarray floor in ``pyproject.toml`` catches up:

    - drop the array case once the floor is 2026.9 or later;
    - drop the slice case once the floor includes the fix for
      https://github.com/pydata/xarray/issues/11981
      (https://github.com/pydata/xarray/pull/11983).

    Args:
        key: One entry of an indexer: an integer, a slice or an array.
        size: Length of the axis it indexes.
        arrays: Whether an empty array may be replaced too. Only along one
            axis on its own, as in an outer indexer: in a vectorized indexer
            the arrays broadcast together, so their shape matters.

    Returns:
        ``slice(0, 0)`` for an empty selection, else ``key``.
    """
    if isinstance(key, slice):
        if (key.step or 1) < 0 and not len(range(size)[key]):
            return slice(0, 0)
    elif arrays and isinstance(key, np.ndarray) and not key.size:
        return slice(0, 0)
    return key


def _is_coord_sliced(size: int, slice_spec: slice | int) -> bool:
    """
    Check if a coordinate is sliced.

    A slice counts as not sliced only when it selects every element of the
    axis, in order, however it is spelled: ``slice(None)``, ``slice(0, 1000)``
    and ``slice(-size, None)`` all do, while an empty ``slice(0, 0)`` does not
    (https://github.com/fschuch/xarray-binfile/issues/62). Two ``range``
    objects compare equal when they hold the same elements, so the check
    needs no special cases and builds no list.

    Args:
        size: Size of the coordinate.
        slice_spec: Slice specification or integer index.

    Returns:
        True if the coordinate is sliced, False otherwise.
    """
    if not isinstance(slice_spec, slice):
        return True
    return range(size)[slice_spec] != range(size)


class BinaryEngineBackendArray(BackendArray):
    """
    Backend array for reading binary files in Xarray.

    It keeps only what a read needs, not the whole ``ReadSpecs``: Dask
    pickles the array into every task that reads the file, and the
    coordinates, which can be larger than the data, belong to the Dataset
    built by :func:`backend_dataset`.

    Attributes:
        filepath: Path to the binary file.
        file_dtype: Data type of the file, in its byte order on disk.
        order: Memory layout of the file, ``"C"`` or ``"F"``.
        dtype: Data type of the array in memory, in native byte order.
        shape: Shape of the array.
    """

    def __init__(self, metadata: ReadSpecs):
        """
        Initializes the backend array.

        Args:
            metadata: Metadata describing the binary file.

        Raises:
            ValueError: If the file size does not match the size expected
                from the metadata shape and dtype.
            FileNotFoundError: If the binary file does not exist.
        """
        self.filepath = metadata.filepath
        self.file_dtype = np.dtype(metadata.dtype)
        self.order = metadata.order

        # Attributes required by BackendArray. Values are returned in the
        # machine's byte order, as xarray's netCDF and zarr backends do;
        # ``file_dtype`` keeps the byte order on disk for the reads.
        self.dtype = self.file_dtype.newbyteorder("=")
        self.shape = metadata.shape

        stat = self.filepath.stat()
        self._validate_file_size(stat.st_size)
        # The file as it was when the array was built, for the token.
        self._file_state = (stat.st_mtime_ns, stat.st_size)

    def __dask_tokenize__(self) -> tuple[Any, ...]:
        """
        Identify the data for Dask by the file and how it is read.

        The token covers the path, the dtype on disk, the shape and the
        order, plus the file's modification time (in nanoseconds) and size
        when the array was built, so an array built after the file is
        rewritten gets another token. Coordinates are left out: they label
        the data, they do not change what is read.

        Returns:
            The values Dask hashes into the token.
        """
        return (
            type(self).__name__,
            str(self.filepath),
            self.file_dtype.str,
            self.shape,
            self.order,
            *self._file_state,
        )

    def _validate_file_size(self, actual_bytes: int) -> None:
        """
        Ensure the file size matches the metadata shape and dtype.

        Raw binary files carry no metadata, so a size mismatch is the earliest
        possible signal that the declared shape or dtype is wrong. Failing fast
        here avoids confusing downstream errors. It cannot catch a wrong byte
        order, or a shape with the same number of elements (two dimensions
        swapped, for example), which still read as garbage.

        Args:
            actual_bytes: The size of the file.

        Raises:
            ValueError: If the file size does not match the expected size.
        """
        expected_bytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        if actual_bytes != expected_bytes:
            error_message = (
                f"Size mismatch for {self.filepath}: file has "
                f"{actual_bytes} bytes, but the read specs expect "
                f"{expected_bytes} bytes (shape {self.shape}, dtype {self.dtype}). "
                "Check the shape and dtype declared by the read specs getter."
            )
            raise ValueError(error_message)

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.typing.ArrayLike:
        """
        Retrieves data from the array using explicit indexing.

        Args:
            key: Indexing key specifying the data to retrieve.

        Returns:
            The retrieved data.
        """
        arrays = not isinstance(key, indexing.VectorizedIndexer)
        key = type(key)(
            tuple(
                _empty_as_slice(k, size, arrays=arrays)
                for k, size in zip(key.tuple, self.shape, strict=True)
            )
        )
        return indexing.explicit_indexing_adapter(
            key=key,
            shape=self.shape,
            indexing_support=indexing.IndexingSupport.BASIC,
            raw_indexing_method=self._raw_indexing_method,
        )

    def _raw_indexing_method(self, key: tuple[slice | int, ...]) -> np.typing.ArrayLike:
        """
        Performs raw indexing on the binary file.

        Args:
            key: Tuple of slices or integers specifying the indices to read.

        Returns:
            The data read from the binary file.
        """
        with open(self.filepath, "rb") as file:
            return self._read_binary_at_slices(file, key)

    def _is_sliced(self, key: tuple[slice | int, ...]) -> bool:
        """
        Checks if the key is a slice of the original array.

        Args:
            key: Tuple of slices or integers specifying the indices to check.

        Returns:
            True if the key is a slice, False otherwise.
        """

        return any(_is_coord_sliced(s, k) for k, s in zip(key, self.shape, strict=True))

    def _wrap_numpy_fromfile(self, file) -> np.typing.NDArray:
        """
        Reads the entire binary file into a NumPy array.

        Args:
            file: The binary file to read.

        Returns:
            The data read from the file.
        """
        # ``astype`` copies only when the file is not in native byte order.
        return (
            np.fromfile(file, dtype=self.file_dtype, count=np.prod(self.shape))
            .astype(self.dtype, copy=False)
            .reshape(self.shape, order=self.order)
        )

    def _wrap_numpy_memmap(
        self, file, key: tuple[slice | int, ...]
    ) -> np.typing.NDArray:
        """
        Reads the region selected by ``key`` using memory mapping.

        The region is the key this method receives. Since Dask 2024.12.0,
        that key is a whole chunk, whatever smaller selection the user made,
        so the whole chunk is read
        (https://github.com/fschuch/xarray-binfile/issues/63).
        The region is copied out of the mapping, so the returned array owns
        its memory: it does not change if the file is rewritten, and it keeps
        neither the mapping nor a file descriptor alive
        (https://github.com/fschuch/xarray-binfile/issues/61).

        Args:
            file: The binary file to read.
            key: Tuple of slices or integers specifying the indices to read.

        Returns:
            The data read from the file, as a new array.
        """
        memory_map = np.memmap(
            file,
            dtype=self.file_dtype,
            mode="r",
            shape=self.shape,
            order=self.order,
        )
        # np.array copies (np.asarray would return a view of the mapped file),
        # converting to native byte order in that same copy.
        return np.array(memory_map[key], dtype=self.dtype)

    def _read_binary_at_slices(
        self, file, key: tuple[slice | int, ...]
    ) -> np.typing.NDArray:
        """
        Reads a binary file at specific locations based on the key tuple of slices.

        Args:
            file: The binary file to read.
            key: Tuple of slices or integers specifying the indices to read.

        Returns:
            The array data read from the file at the specified slices.
        """
        # A file with a zero-length axis holds no bytes, and numpy.memmap
        # cannot map an empty file, so it always takes the whole read.
        if self._is_sliced(key) and all(self.shape):
            return self._wrap_numpy_memmap(file, key)
        # Applying the key is free when it selects everything (a view of the
        # array just read). It also makes a key wrongly taken as whole give a
        # slower read instead of the wrong data.
        return self._wrap_numpy_fromfile(file)[key]


def backend_dataset(metadata: ReadSpecs) -> xr.Dataset:
    """
    The Dataset a file describes, with its variable read lazily.

    Args:
        metadata: The read specs of the file.

    Returns:
        A Dataset with the coordinates and attributes from the read specs and
        one variable backed by a :class:`BinaryEngineBackendArray`.

    Raises:
        ValueError: If the file size does not match the size expected from
            the read specs.
        FileNotFoundError: If the binary file does not exist.
    """
    array = indexing.LazilyIndexedArray(BinaryEngineBackendArray(metadata))
    return coordinates_dataset(metadata).assign({metadata.name: (metadata.dims, array)})


def coordinates_dataset(metadata: ReadSpecs) -> xr.Dataset:
    """
    The Dataset a file describes, without its variable.

    It carries the coordinates, their attributes and the Dataset attributes,
    all taken from the read specs, so the file itself is not read.

    Args:
        metadata: The read specs of the file.

    Returns:
        A Dataset with coordinates and no data variables.
    """
    dataset = xr.Dataset(coords=metadata.coords, attrs=metadata.attrs)
    for coord, attrs in (metadata.coord_attrs or {}).items():
        if coord in dataset.coords:
            dataset[coord].attrs.update(attrs)
    return dataset
