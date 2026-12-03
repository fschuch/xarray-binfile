"""
Defines metadata structures and protocols for writing binary files.
"""

from collections.abc import Iterator
from typing import NamedTuple, Protocol

import xarray as xr

from xarray_binfile.typing import DTypeLike, MemoryOrder


class WriteSpecs(NamedTuple):
    """
    Immutable write instruction for one output binary file.

    Each item defines both the output filename and the exact DataArray slice to
    serialize into that file.

    Attributes:
        filename: Path of the binary file. A relative path is resolved
            against the (existing) output directory passed to ``to_file`` and
            may include sub-folders, which are created on demand (for example
            ``"3d/ux-0001.bin"``); it must name a file inside that
            directory, not escape it or name the directory itself. An
            absolute path is written as is.
        sub_array: The portion of the DataArray to be written.
        dtype: Optional on-disk data type. When set, the sub-array is cast to
            this dtype (including byte order, for example ``"<f4"``) right
            before serialization. A cast that changes the kind of the data
            (float to integer, complex to float) is refused; cast the array
            first if that is intended. When ``None``, the in-memory dtype is
            written as is, byte order included (a ``">f4"`` array is written
            big-endian), so make sure it matches what your read specs getter
            declares. Reading returns native arrays, so a file in the other
            byte order keeps it on write only when ``dtype`` says so, as the
            conventions do with their layout's.
        order: Memory layout of the file: ``"C"`` (default, last axis of
            ``sub_array`` varies fastest) or ``"F"`` (first axis varies
            fastest, as Fortran programs expect). Must match the ``order``
            declared by the paired read specs.
    """

    filename: str
    sub_array: xr.DataArray
    dtype: DTypeLike | None = None
    order: MemoryOrder = "C"


class WriteSpecsGetterProtocol(Protocol):
    """
    Structural protocol for write spec getter implementations.

    Any callable matching
    ``(data_array: xr.DataArray) -> Iterator[WriteSpecs]`` can be used as a
    write specs getter. No inheritance is required.

    Typical responsibilities:
        - Define filename conventions.
        - Split a DataArray into one or more per-file slices.
        - Ensure each slice is transposed to the expected on-disk dimension order.
        - Keep each per-file slice small enough to fit in memory, since every
          ``sub_array`` is fully materialized (Dask compute) before its file
          is written in a single pass.
    """

    def __call__(self, data_array: xr.DataArray, /) -> Iterator[WriteSpecs]:
        """
        Generate write instructions for a DataArray.

        Args:
            data_array: The data array for which to generate write specifications.
                Positional-only, so implementations may name the parameter anything.

        Returns:
            An iterator over per-file write instructions.
        """
        ...
