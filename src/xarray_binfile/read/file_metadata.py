"""
Defines metadata structures and protocols for reading binary files.
"""

from collections.abc import Mapping, Sized
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Protocol

import numpy as np

from xarray_binfile.typing import AttributesLike, CoordsLike, DTypeLike, MemoryOrder


@dataclass(frozen=True)
class ReadSpecs:
    """
    Immutable metadata contract for interpreting one binary file.

    A raw binary file does not carry enough semantic information to be decoded
    safely by itself. This object provides that missing context so the backend
    can expose the data as a labeled xarray variable.

    Notes:
        - Dimension order is inferred from ``coords`` key order.
        - ``shape`` is inferred from coordinate lengths.
        - ``dtype`` should be explicit about byte order when portability matters
          (for example ``"<f4"`` for little-endian float32).
        - ``order`` tells which axis varies fastest on disk. NumPy's
          ``tofile`` and C programs write ``"C"`` order (last axis fastest);
          Fortran programs, including 2DECOMP&FFT and Xcompact3d, write
          ``"F"`` order (first axis fastest). Both describe the same bytes,
          so a file written in ``"F"`` order with dims ``(x, y, z)`` can also
          be read in ``"C"`` order with dims ``(z, y, x)``; ``order`` just
          lets you keep the dimension names in their natural order.

    Attributes:
        filepath: Path to the binary file. A relative path is made absolute
            against the working directory when the specs are created, so a
            lazy read still finds the file after ``os.chdir``. Symbolic links
            are kept, not resolved.
        dtype: Data type of the binary file.
        coords: Coordinates of the data in the binary file.
        name: Name of the variable the file holds.
        attrs: Attributes of the Dataset, not of the variable. Across
            files xarray keeps one file's, chosen by how it orders and
            combines them (not necessarily the first path), so give every
            file the same ones. Set variable attributes after loading.
        order: Memory layout of the file, ``"C"`` (default) or ``"F"``.
        coord_attrs: Optional attributes attached to each coordinate, keyed
            by coordinate name (for example ``{"x": {"units": "m"}}``).
    """

    filepath: Path
    dtype: DTypeLike
    coords: CoordsLike
    name: str
    attrs: AttributesLike | None = None
    order: MemoryOrder = "C"
    coord_attrs: Mapping[str, AttributesLike] | None = None

    def __post_init__(self) -> None:
        """Store ``filepath`` as an absolute path, whatever the working directory later."""
        object.__setattr__(self, "filepath", Path(self.filepath).absolute())

    @cached_property
    def shape(self) -> tuple[int, ...]:
        """
        Gets the shape of the data based on the coordinates.

        Returns:
            Shape of the data.
        """
        # len() on sized inputs avoids computing lazy (e.g. Dask) coordinates;
        # np.asarray only for the rest, which keeps scalars an error as before.
        return tuple(
            len(i) if isinstance(i, Sized) else len(np.asarray(i))
            for i in self.coords.values()
        )

    @cached_property
    def dims(self) -> tuple[str, ...]:
        """
        Gets the dimension names of the data.

        Returns:
            Dimension names.
        """
        return tuple(self.coords.keys())


class ReadSpecsGetterProtocol(Protocol):
    """
    Structural protocol for read spec getter implementations.

    Any callable matching ``(path: Path) -> ReadSpecs`` can be used as a read
    specs getter. No inheritance is required.

    Typical responsibilities:
        - Parse filename conventions.
        - Resolve variable identity (for example variable name, step index).
        - Provide explicit dtype, coordinates, and optional attrs.
    """

    def __call__(self, path: Path, /) -> ReadSpecs:
        """
        Generate read specifications for a binary file.

        Args:
            path: Path to the binary file. Positional-only, so implementations
                may name the parameter anything.

        Returns:
            The metadata required by the binary backend to decode ``path``.
        """
        ...
