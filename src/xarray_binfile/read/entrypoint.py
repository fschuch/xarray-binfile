"""
Backend for reading binary files in Xarray.

References:
    * https://docs.xarray.dev/en/latest/internals/how-to-add-new-backend.html
    * https://github.com/pydata/xarray/discussions/6406
"""

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from xarray import Dataset
from xarray.backends import BackendEntrypoint

from xarray_binfile.read.array import BinaryEngineBackendArray, coordinates_dataset
from xarray_binfile.read.file_metadata import ReadSpecsGetterProtocol


class RawBinaryEntrypoint(BackendEntrypoint):
    """
    Backend entry point for reading binary files in Xarray.

    Attributes:
        open_dataset_parameters: Parameters accepted by the `open_dataset` method.
        description: Description of the backend.
        url: URL to the backend documentation.
    """

    open_dataset_parameters = ("filename_or_obj", "read_specs_getter", "drop_variables")
    description = "Read and write raw binary files using the familiar interface from the Xarray library."
    url = "https://docs.fschuch.com/xarray-binfile/"

    def open_dataset(  # type: ignore[override]
        self,
        filename_or_obj: str | os.PathLike[Any],
        *,
        read_specs_getter: ReadSpecsGetterProtocol,
        drop_variables: str | Iterable[str] | None = None,
    ) -> Dataset:
        """
        Open a dataset from a binary file.

        Args:
            filename_or_obj: Path to the binary file. Open file objects are
                not supported, since reads reopen the file by path.
            read_specs_getter: A callable that generates read specifications
                for the binary file. Any error it raises goes through
                unchanged, with a note naming the file on Python 3.11+.
            drop_variables: A name or names of variables to drop. A dropped
                file is not read and keeps only its coordinates, so that
                ``open_mfdataset`` can still combine it with the others;
                coordinate values only the dropped variable has (extra time
                steps) then reach the dataset, as with netCDF. ``open()`` on a
                convention skips dropped files instead. Defaults to None.

        Returns:
            The opened Xarray dataset.

        Raises:
            ValueError: If `filename_or_obj` is not a path, for example an
                open file object.
        """
        try:
            file_path = Path(filename_or_obj)
        except TypeError as err:
            error_message = (
                "Expected a path to a binary file, got "
                f"{type(filename_or_obj).__name__}: {filename_or_obj!r}. Lazy and "
                "memory-mapped reads reopen the file by path, so open file "
                "objects are not supported."
            )
            raise ValueError(error_message) from err
        try:
            file_metadata = read_specs_getter(file_path)
        except Exception as err:
            # The getter's own error goes through unchanged, so a bug in it
            # keeps its type; the note says which file it was reading.
            if hasattr(err, "add_note"):  # pragma: no branch (False on 3.10)
                err.add_note(f"While reading the specs of {file_path}.")
            raise
        if isinstance(drop_variables, str):
            drop_variables = (drop_variables,)
        if file_metadata.name in (drop_variables or ()):
            # Keeping the coordinates lets xarray combine dropped files with
            # the others, as a netCDF file keeps its dimensions.
            dataset = coordinates_dataset(file_metadata)
        else:
            dataset = BinaryEngineBackendArray(
                metadata=file_metadata
            ).get_xarray_dataset()
        # Each read opens and closes its own file handle, so there is nothing
        # to release; xarray still calls the closer of every Dataset it combines.
        dataset.set_close(lambda: None)
        return dataset
