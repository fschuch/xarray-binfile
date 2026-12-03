"""
Which ``WriteSpecs.filename`` values ``to_file`` refuses, and the byte order
it writes.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/76:

- ``""``, ``"."`` or ``"sub/.."`` name the output directory itself, and the
  write failed at the end with ``IsADirectoryError`` about a temporary file.
- On Windows, ``"C:ux.bin"`` (a drive, no root) and ``"\\ux.bin"`` (a root,
  no drive) are not absolute, yet joined to the output directory they leave
  it, for the current folder of that drive or the root of the drive.

Both are now refused before any file is written, as ``..`` escapes are.
With ``dtype=None`` the array's own byte order is written, not the native one.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from xarray_binfile.write import WriteSpecs


def _ux() -> xr.DataArray:
    return xr.DataArray(np.arange(3.0), dims=("x",), name="ux")


def _to(*filenames):
    def writer(array: xr.DataArray):
        for filename in filenames:
            yield WriteSpecs(filename=filename, sub_array=array)

    return writer


@pytest.mark.xfail(strict=True, reason="#76: fails late with IsADirectoryError")
@pytest.mark.parametrize("filename", ["", ".", "./", "sub/.."])
def test_a_filename_naming_the_directory_itself_is_refused(tmp_path, filename):
    with pytest.raises(ValueError, match="names the output directory itself"):
        _ux().binary_engine.to_file(_to("ok.bin", filename), tmp_path)

    assert list(tmp_path.iterdir()) == []


windows_only = pytest.mark.skipif(
    sys.platform != "win32", reason="drives and roots without the other"
)


@windows_only
@pytest.mark.xfail(strict=True, reason="#76: writes outside the output directory")
def test_a_drive_relative_filename_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # where "C:ux.bin" would land
    out = tmp_path / "out"
    out.mkdir()
    filename = f"{tmp_path.drive}ux.bin"

    with pytest.raises(ValueError, match="has a drive or a root"):
        _ux().binary_engine.to_file(_to(filename), out)

    assert list(tmp_path.iterdir()) == [out]
    assert list(out.iterdir()) == []


@windows_only
@pytest.mark.xfail(strict=True, reason="#76: writes to the root of the drive")
@pytest.mark.parametrize("separator", ["\\", "/"])
def test_a_rooted_filename_without_a_drive_is_refused(tmp_path, separator):
    name = f"xarray-binfile-{os.getpid()}-{tmp_path.name}.bin"
    at_root = Path(tmp_path.anchor) / name
    try:
        with pytest.raises(ValueError, match="has a drive or a root"):
            _ux().binary_engine.to_file(_to(separator + name), tmp_path)

        assert not at_root.exists()
        assert list(tmp_path.iterdir()) == []
    finally:
        at_root.unlink(missing_ok=True)


@pytest.mark.parametrize("filename", ["sub/ux.bin", "./ux.bin", "sub/../ux.bin"])
def test_relative_filenames_inside_the_directory_are_still_written(
    tmp_path, filename
):
    _ux().binary_engine.to_file(_to(filename), tmp_path)

    assert (tmp_path / os.path.normpath(filename)).stat().st_size == 3 * 8


@pytest.mark.parametrize("dtype", [">f4", "<f4"])
def test_without_a_dtype_the_array_byte_order_is_written(tmp_path, dtype):
    array = _ux().astype(dtype)

    array.binary_engine.to_file(_to("ux.bin"), tmp_path)

    assert (tmp_path / "ux.bin").read_bytes() == np.arange(3.0, dtype=dtype).tobytes()
