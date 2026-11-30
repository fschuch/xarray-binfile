"""
The backend's contract with paths and read specs getters.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/73:

- A getter returning ``ReadSpecs(filepath=Path("u.bin"))`` kept the relative
  path, so a lazy read after ``os.chdir`` failed. ``ReadSpecs`` now stores an
  absolute path.
- The docstring said ``open_dataset`` takes a file-like object, which it
  never did: lazy and memory-mapped reads reopen the file by path.
- Every exception from a getter became a ``ValueError``, so a bug inside a
  user's getter (``KeyError``, ``PermissionError``) changed type. It now goes
  through unchanged.
"""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from xarray_binfile.read.file_metadata import ReadSpecs

COORDS = {"x": range(4)}


def _reader(path):
    return ReadSpecs(path, np.float32, COORDS, "u")


@pytest.mark.xfail(strict=True, reason="#73: ReadSpecs keeps a relative path")
@pytest.mark.parametrize("given", ["u.bin", Path("u.bin")], ids=["str", "Path"])
def test_read_specs_store_an_absolute_path(tmp_path, monkeypatch, given):
    monkeypatch.chdir(tmp_path)

    specs = ReadSpecs(given, np.float32, COORDS, "u")

    assert specs.filepath == tmp_path / "u.bin"
    assert isinstance(specs.filepath, Path)


@pytest.mark.xfail(strict=True, reason="#73: ReadSpecs keeps a relative path")
def test_a_lazy_read_survives_a_change_of_directory(tmp_path, monkeypatch):
    np.arange(4, dtype=np.float32).tofile(tmp_path / "u.bin")
    monkeypatch.chdir(tmp_path)
    dataset = xr.open_dataset("u.bin", engine="binfile", read_specs_getter=_reader)

    monkeypatch.chdir(tmp_path.parent)

    assert dataset["u"].values.tolist() == [0, 1, 2, 3]


@pytest.mark.xfail(strict=True, reason="#73: the message claims file objects work")
def test_a_file_object_is_refused_by_type():
    with pytest.raises(ValueError, match=r"path to a binary file, got BytesIO"):
        xr.open_dataset(
            io.BytesIO(b"\0" * 16), engine="binfile", read_specs_getter=_reader
        )


@pytest.mark.xfail(strict=True, reason="#73: getter errors become ValueError")
@pytest.mark.parametrize("error", [KeyError, PermissionError, TypeError])
def test_a_getter_error_keeps_its_type(tmp_path, error):
    def failing(path):
        raise error("inside the getter")

    with pytest.raises(error, match="inside the getter") as info:
        xr.open_dataset(tmp_path / "u.bin", engine="binfile", read_specs_getter=failing)

    if sys.version_info >= (3, 11):
        assert any("u.bin" in note for note in info.value.__notes__)


def test_a_getter_value_error_stays_a_value_error(tmp_path):
    def failing(path):
        error_message = "not my file"
        raise ValueError(error_message)

    with pytest.raises(ValueError, match="not my file"):
        xr.open_dataset(tmp_path / "u.bin", engine="binfile", read_specs_getter=failing)
