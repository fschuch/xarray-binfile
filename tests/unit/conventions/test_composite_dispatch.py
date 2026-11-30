"""
How the composite conventions route arrays on write and files on read.

From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/74:

- A member whose writer does not fit the array raised a plain ``ValueError``
  (a time off its step grid, a stack value it does not list), and the
  composites only skip ``LayoutMismatchError``, so dispatch stopped before the
  member that fits. Those rejections now raise ``LayoutMismatchError``.
- ``FolderConventions`` matched a file's folder by the last parts of its
  path, so in a dataset root named like a subfolder (``runs/3d`` holding
  ``3d/``) the root files went to the subfolder's member. ``open`` now routes
  files by their folder relative to the directory it opens.
"""

import numpy as np
import pytest
import xarray as xr

from xarray_binfile.conventions import (
    FolderConventions,
    Layout,
    LayoutMismatchError,
    PatternConventions,
    StaticFiles,
    StepIndexedFiles,
    TimeStampedFiles,
    VariableStack,
)

LAYOUT = Layout({"x": np.arange(4)}, dtype="<f4")


def _series(times, dtype="<f4"):
    return xr.DataArray(
        np.ones((4, len(times)), "<f4"),
        coords={"x": np.arange(4), "time": np.asarray(times, dtype=dtype)},
        name="ux",
    )


def _tensor():
    return xr.DataArray(
        np.ones((3, 4, 1), "<f4"),
        coords={"i": ["xx", "yy", "zz"], "x": np.arange(4), "time": [0]},
        name="tau",
    )


def _velocity_and_symmetric():
    return {
        "vel": StepIndexedFiles(
            LAYOUT, stacks=[VariableStack("i", "{name}{i}", ("x", "y", "z"))]
        ),
        "sym": StepIndexedFiles(
            LAYOUT, stacks=[VariableStack("i", "{name}_{i}", ("xx", "yy", "zz"))]
        ),
    }


# --- Writers reject arrays they do not fit with LayoutMismatchError ---------


def test_a_time_off_the_step_grid_is_a_layout_mismatch():
    convention = StepIndexedFiles(LAYOUT, time_step=0.5)

    specs = convention.writer(_series([0.125, 0.375]))

    with pytest.raises(LayoutMismatchError, match="does not correspond"):
        list(specs)


def test_a_time_too_coarse_for_its_step_is_a_layout_mismatch():
    convention = StepIndexedFiles(LAYOUT, time_step=1e-4)

    specs = convention.writer(_series([1e4], dtype=np.float32))

    with pytest.raises(LayoutMismatchError, match="too coarse"):
        list(specs)


def test_a_stack_value_not_listed_is_a_layout_mismatch():
    convention = _velocity_and_symmetric()["vel"]

    specs = convention.writer(_tensor())

    with pytest.raises(LayoutMismatchError, match="not listed"):
        list(specs)


def test_an_unnamed_array_is_still_a_plain_value_error():
    # A bug in the data, not a mismatch: it must stop the write, not let a
    # composite try the next member.
    convention = _velocity_and_symmetric()["sym"]

    specs = convention.writer(_tensor().rename(None))

    with pytest.raises(ValueError, match="has no name") as info:
        list(specs)

    assert not isinstance(info.value, LayoutMismatchError)


# --- Composites move on to the member that fits -----------------------------


def test_pattern_conventions_fall_through_to_time_stamped_files():
    convention = PatternConventions(
        [
            StepIndexedFiles(LAYOUT, pattern="{name}-{step:04d}.bin", time_step=0.5),
            TimeStampedFiles(LAYOUT, pattern="{name}-{time:.3f}.bin"),
        ]
    )

    names = [str(spec.filename) for spec in convention.writer(_series([0.125, 0.375]))]

    assert names == ["ux-0.125.bin", "ux-0.375.bin"]


def test_folder_conventions_dispatch_by_stack_values():
    convention = FolderConventions(_velocity_and_symmetric())

    names = [str(spec.filename) for spec in convention.writer(_tensor())]

    assert names == [
        "sym/tau_xx-0000.bin",
        "sym/tau_yy-0000.bin",
        "sym/tau_zz-0000.bin",
    ]


# --- open() routes files by their folder relative to the directory ----------


@pytest.fixture
def root_named_like_a_folder(tmp_path):
    root = tmp_path / "3d"
    (root / "3d").mkdir(parents=True)
    for name in ("epsi", "mx", "my"):
        np.zeros(4, "<f4").tofile(root / f"{name}.bin")
    np.zeros(4, "<f4").tofile(root / "3d" / "ux-0001.bin")
    convention = FolderConventions(
        {
            ".": StaticFiles(
                LAYOUT, stacks=[VariableStack("i", "{name}{i}", ("x", "y"))]
            ),
            "3d": StepIndexedFiles(LAYOUT),
        }
    )
    return root, convention


def test_root_files_go_to_the_root_member(root_named_like_a_folder):
    root, convention = root_named_like_a_folder

    dataset = convention.open(root)

    assert sorted(dataset.data_vars) == ["epsi", "m", "ux"]
    assert dataset["m"].dims == ("i", "x")


def test_root_files_are_selected_by_name(root_named_like_a_folder):
    root, convention = root_named_like_a_folder

    dataset = convention.open(root, variables="m")

    assert list(dataset.data_vars) == ["m"]


def test_a_relative_directory_routes_the_same(root_named_like_a_folder, monkeypatch):
    root, convention = root_named_like_a_folder
    monkeypatch.chdir(root.parent)

    dataset = convention.open("3d")

    assert sorted(dataset.data_vars) == ["epsi", "m", "ux"]


# --- PatternConventions refuses files another member would read -------------
# The cross-member form of the read-back check FilenamePattern.format makes
# (#85): reading keeps the first member that accepts a filename, so a file
# that an earlier member also accepts would come back as that member's.

xfail_shadow = pytest.mark.xfail(
    strict=True, reason="https://github.com/fschuch/xarray-binfile/pull/97"
)
STEPS = StepIndexedFiles(LAYOUT, pattern="{name}{step:03d}", time_step=0.75)
STAMPS = TimeStampedFiles(LAYOUT, pattern="{name}{time:g}")


@xfail_shadow
def test_a_time_stamp_read_as_a_step_is_refused():
    # ux1000 is time 1000.0 for STAMPS, but STEPS reads it first, as 750.0.
    specs = PatternConventions([STEPS, STAMPS]).writer(_series([1000.0]))

    with pytest.raises(LayoutMismatchError, match=r"'ux1000' would be read by 0:"):
        next(specs)


@xfail_shadow
def test_a_file_read_with_another_layout_is_refused():
    # Before #74 too: an x array falls through to STAMPS, and its file is
    # read by the first member, with y.
    other = StepIndexedFiles(
        Layout({"y": np.arange(4)}, dtype="<f4"), pattern="{name}{step:03d}"
    )
    specs = PatternConventions([other, STAMPS]).writer(_series([1000.0]))

    with pytest.raises(LayoutMismatchError, match="would be read by 0:"):
        next(specs)


@xfail_shadow
def test_a_member_whose_files_read_back_still_accepts(tmp_path):
    safe = TimeStampedFiles(LAYOUT, pattern="{name}_t{time:g}.dat")
    convention = PatternConventions([STEPS, STAMPS, safe])

    _series([1000.0]).to_dataset().binary_engine.to_file(convention.writer, tmp_path)

    assert [path.name for path in tmp_path.iterdir()] == ["ux_t1000.dat"]
    assert convention.open(tmp_path)["time"].values.tolist() == [1000.0]


@xfail_shadow
def test_a_shadowed_member_no_longer_makes_the_choice_ambiguous():
    # Both members accept 750.0, but STAMPS' ux750 would be read by STEPS
    # (as 562.5), so only STEPS' own ux1000 is left.
    convention = PatternConventions([STEPS, STAMPS])

    names = [str(spec.filename) for spec in convention.writer(_series([750.0]))]

    assert names == ["ux1000"]
