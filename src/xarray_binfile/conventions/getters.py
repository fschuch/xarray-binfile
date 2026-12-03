"""
Ready-to-use conventions for common raw-binary file layouts.

Each class pairs a :class:`FilenamePattern` with a :class:`Layout` and exposes
``reader`` and ``writer`` methods that implement the read and write spec getter
protocols. They are intentionally small: when a project follows a different
convention, copy the closest class and change only what differs.
"""

import math
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, overload

import numpy as np
import xarray as xr

from xarray_binfile.conventions.base import Convention
from xarray_binfile.conventions.filename_pattern import FilenamePattern
from xarray_binfile.conventions.layout import Layout, LayoutMismatchError
from xarray_binfile.conventions.stacking import (
    VariableStack,
    split_variables,
    stack_listed,
    stack_variables,
    stacked_names,
)
from xarray_binfile.conventions.stacking import (
    coordinate_or_index as _coordinate_or_index,
)
from xarray_binfile.read.file_metadata import ReadSpecs
from xarray_binfile.typing import DTypeLike
from xarray_binfile.write.file_metadata import WriteSpecs

_STEP_TOLERANCE = 1e-6
# How many units in the last place a time value may be off its step: the
# reader rounds once (0.5 ulp) and values built in single precision drift to
# about 1.3 ulp (https://github.com/fschuch/xarray-binfile/issues/65).
_STEP_TOLERANCE_ULPS = 4
# Past this the allowance could accept a value that rounds to another step.
_MAX_STEP_TOLERANCE = 0.5


def _step_tolerance(value: Any, time_step: float) -> float:
    """
    How far ``value / time_step`` may land from an integer step.

    ``1e-6`` of a step, or a few units in the last place of ``value`` in its
    own dtype when that is coarser, as it is for float32 times. Integer
    values are exact.

    Args:
        value: One coordinate value, keeping its dtype.
        time_step: The interval between steps.

    Returns:
        The tolerance, in steps.
    """
    value = np.asarray(value)
    if not np.issubdtype(value.dtype, np.floating):
        return _STEP_TOLERANCE
    ulp = float(np.spacing(np.abs(value)))
    return max(_STEP_TOLERANCE, _STEP_TOLERANCE_ULPS * ulp / abs(time_step))


def _require_name(data_array: xr.DataArray) -> str:
    """
    Return the array name or fail with a clear message.

    Args:
        data_array: The array about to be written.

    Returns:
        The array name.

    Raises:
        ValueError: If the array has no name.
    """
    if data_array.name is None:
        error_message = (
            "The DataArray has no name, but the filename pattern needs one. "
            "Set data_array.name or use data_array.rename(...) before writing."
        )
        raise ValueError(error_message)
    return str(data_array.name)


def _require_unique(filenames: list[str]) -> None:
    """
    Fail if two slices would be written to the same file.

    Args:
        filenames: The planned output filenames.

    Raises:
        ValueError: If any filename appears more than once.
    """
    duplicated = sorted(name for name, count in Counter(filenames).items() if count > 1)
    if duplicated:
        error_message = (
            f"Several slices map to the same file(s) {duplicated}; the later ones "
            "would silently overwrite the earlier ones. Check for duplicated "
            "coordinate values or increase the precision of the filename pattern."
        )
        raise ValueError(error_message)


def _as_pattern(value: FilenamePattern | str) -> FilenamePattern:
    """Return ``value`` as a :class:`FilenamePattern`, parsing a template string."""
    return value if isinstance(value, FilenamePattern) else FilenamePattern(value)


class _PatternField:
    """
    Descriptor-typed dataclass field for ``pattern``.

    Assigning accepts a template string or a :class:`FilenamePattern`; reading
    always returns a :class:`FilenamePattern`. Type checkers take the
    constructor argument type from :meth:`__set__` and the attribute type from
    :meth:`__get__`, so ``StepIndexedFiles(..., pattern="{name}-{step:04d}.bin")``
    type-checks and ``convention.pattern.parse(...)`` needs no narrowing. See
    "Descriptor-typed fields" in the :mod:`dataclasses` documentation.

    The value is stored in the instance ``__dict__`` under the field name, so
    pickling, ``repr`` and equality behave as for a plain field.
    """

    def __init__(self, default: FilenamePattern | str | None = None) -> None:
        self._default = None if default is None else _as_pattern(default)
        self._name = "pattern"

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    @overload
    def __get__(self, obj: None, objtype: type | None = None) -> FilenamePattern: ...

    @overload
    def __get__(self, obj: object, objtype: type | None = None) -> FilenamePattern: ...

    def __get__(
        self, obj: object | None, objtype: type | None = None
    ) -> FilenamePattern:
        if obj is None:
            # Class access is how dataclasses look up the field default; raising
            # AttributeError here means "no default", so the field is required.
            if self._default is None:
                raise AttributeError(self._name)
            return self._default
        pattern: FilenamePattern = obj.__dict__[self._name]
        return pattern

    def __set__(self, obj: object, value: FilenamePattern | str) -> None:
        obj.__dict__[self._name] = _as_pattern(value)


@dataclass(frozen=True)
class _ConventionBase(Convention):
    """
    Shared plumbing for the shipped conventions.

    Attributes:
        layout: Dimension order, coordinates and dtype of each file.
        pattern (FilenamePattern): Filename pattern, given as a :class:`FilenamePattern` or a
            template string; always read back as a :class:`FilenamePattern`.
        check_coords: Whether :meth:`writer` also requires coordinate values to
            match ``layout`` (dimensions and sizes are always checked).
        stacks: Dimensions that are not stored in the files but encoded in
            the variable names, as :class:`VariableStack` declarations. For
            example ``VariableStack("i", "{name}{i}", values=("x", "y", "z"))``
            writes a velocity array ``u`` as ``ux``, ``uy`` and ``uz``, and
            ``VariableStack("n", "{name}{n:d}", values=range(1, 10))`` writes
            ``phi`` as ``phi1``, ``phi2``, ... On write, arrays are split in
            the order given, before the file split; on read, :meth:`stack`
            (called by :meth:`open` by default) rebuilds the stacked arrays.
        name_of: Optional hook returning the name to write an array under,
            in place of ``data_array.name``; for example
            ``lambda da: da.attrs["file_name"]``.
        names: Optional variable names the convention accepts, as they are
            once stacked (``"u"`` for ``ux``, ``uy`` and ``uz``). When set,
            :meth:`reader` and :meth:`files` ignore files whose parsed name,
            or the name ``stacks`` turn it into, is not listed, and
            :meth:`writer` refuses other arrays. Names as found on disk
            (``"ux"``) are accepted when reading too. Use it
            when the pattern alone is too permissive, for example a bare
            ``"{name}"`` template (no extension) that would otherwise match
            ``README`` or ``Makefile`` in the same folder.
    """

    layout: Layout
    pattern: _PatternField = _PatternField()
    check_coords: bool = True
    stacks: Sequence[VariableStack] = ()
    name_of: Callable[[xr.DataArray], str] | None = None
    names: Collection[str] | None = None

    _required_fields: ClassVar[frozenset[str]] = frozenset({"name"})

    def __post_init__(self) -> None:
        """
        Normalize the collections and check that ``pattern`` declares the required fields.

        Raises:
            ValueError: If the pattern misses a required field.
            TypeError: If ``names`` is a bare string, not a collection of names.
        """
        object.__setattr__(self, "stacks", tuple(self.stacks))
        if isinstance(self.names, str):
            error_message = (
                f"names must be a collection of names, not the string {self.names!r}."
            )
            raise TypeError(error_message)
        if self.names is not None:
            object.__setattr__(self, "names", frozenset(self.names))
        missing = self._required_fields - set(self.pattern.fields)
        if missing:
            error_message = (
                f"Pattern {self.pattern.template!r} must declare the field(s) "
                f"{sorted(missing)} for {type(self).__name__}."
            )
            raise ValueError(error_message)

    def _parse(self, path: Path) -> dict[str, Any]:
        """
        Parse a filename and check the variable name against ``names``.

        Args:
            path: Path to the binary file.

        Returns:
            The parsed fields.

        Raises:
            ValueError: If the filename does not follow ``pattern`` or its
                name is not listed in ``names``.
        """
        fields = self.pattern.parse(path.name)
        self._check_name(fields["name"], ValueError, on_disk=True)
        return fields

    def _check_name(
        self, name: str, error: type[Exception], *, on_disk: bool = False
    ) -> None:
        """
        Raise ``error`` when ``name`` is not among the accepted ``names``.

        Args:
            name: A bare variable name (no folder prefix).
            error: The exception class to raise.
            on_disk: Whether ``name`` comes from a file, in which case the
                name it is stacked into may be the one listed (``ux`` for
                ``u``).
        """
        if self.names is None:
            return
        candidates = stacked_names(name, self.stacks) if on_disk else {name}
        if not any(candidate in self.names for candidate in candidates):
            error_message = (
                f"Variable {name!r} is not among the names accepted by this "
                f"convention: {sorted(self.names)}."
            )
            raise error(error_message)

    def name_of_file(self, path: Path) -> str:
        """
        The variable name encoded in the filename, from the pattern alone.

        Args:
            path: A binary file.

        Returns:
            The decoded name.

        Raises:
            ValueError: If the filename does not follow ``pattern`` or its
                name is not listed in ``names``.
        """
        return self._parse(path)["name"]

    def _names_of_file(self, path: Path) -> set[str]:
        """
        The name on disk and the names ``stacks`` turn it into.

        Args:
            path: An accepted file.

        Returns:
            The names ``path`` can be selected by.
        """
        return stacked_names(self.name_of_file(path), self.stacks)

    def _named(self, data_array: xr.DataArray) -> xr.DataArray:
        """
        Apply the ``name_of`` hook, returning an array that carries its output name.

        Args:
            data_array: The array about to be written.

        Returns:
            The same array, renamed when ``name_of`` is set.

        Raises:
            ValueError: If the array ends up without a name.
        """
        if self.name_of is not None:
            data_array = data_array.rename(self.name_of(data_array))
        name = _require_name(data_array)
        self._check_name(name.rpartition("/")[2], LayoutMismatchError)
        return data_array

    def split(self, data_array: xr.DataArray) -> Iterator[xr.DataArray]:
        """
        Split ``data_array`` along every declared stacked dimension it carries.

        Args:
            data_array: A named array.

        Yields:
            One named array per combination of stacked values, in the order
            of ``stacks`` and of their values.
        """
        yield from split_variables(data_array, self.stacks)

    def stack(self, dataset: xr.Dataset) -> xr.Dataset:
        """
        Rebuild the stacked arrays declared in ``stacks`` from their split variables.

        When ``names`` is set, a variable that reads more than one way takes
        the reading that leads to a listed name, so ``names=("phi1",)``
        reads ``phi11`` as ``phi1`` + ``1`` rather than ``phi`` + ``11``.

        Args:
            dataset: A dataset as returned by the ``binfile`` engine.

        Returns:
            The dataset with ``ux``, ``uy``, ``uz`` replaced by ``u`` and so on.
        """
        if self.names is None:
            return stack_variables(dataset, self.stacks)
        return stack_listed(dataset, self.stacks, self.names)

    def _extra_coords(self, fields: Mapping[str, Any]) -> dict[str, Any]:  # no cov
        """
        Coordinates decoded from the filename, added on top of the layout.

        Args:
            fields: The parsed filename fields.

        Returns:
            Extra single-value coordinates, keyed by dimension.
        """
        raise NotImplementedError

    def reader(self, path: Path) -> ReadSpecs:
        """
        Build read specs for one file: the layout plus whatever the filename encodes.

        Args:
            path: Path to the binary file.

        Returns:
            The metadata required to decode ``path``.

        Raises:
            ValueError: If the filename does not follow ``pattern`` or its
                name is not listed in ``names``.
        """
        fields = self._parse(path)
        return ReadSpecs(
            filepath=path.resolve(),
            dtype=self.layout.dtype,
            coords=dict(self.layout.coords) | self._extra_coords(fields),
            name=fields["name"],
            order=self.layout.order,
            coord_attrs=self.layout.coord_attrs,
        )

    def writer(self, data_array: xr.DataArray) -> Iterator[WriteSpecs]:
        """
        Yield the write specs for ``data_array``.

        The array is renamed through ``name_of``, split along every stacked
        dimension it carries, and each piece goes through :meth:`_write_one`.

        Args:
            data_array: The array to write, holding the layout dimensions plus
                any stacked dimension (and the split dimension for time series).

        Yields:
            One write spec per output file, in on-disk dimension order.

        Raises:
            LayoutMismatchError: If the array does not fit this convention:
                not the ``layout``, a stacked coordinate value not listed in
                its ``VariableStack``, or a time off the step grid. Composite
                conventions then offer the array to their other members.
            ValueError: If the array has no name, if a coordinate value or the
                name cannot be encoded in a filename the reader can parse, or
                if two values map to one file.
        """
        for piece in self.split(self._named(data_array)):
            yield from self._write_one(piece)

    def _write_one(self, data_array: xr.DataArray) -> Iterator[WriteSpecs]:  # no cov
        raise NotImplementedError


@dataclass(frozen=True)
class StaticFiles(_ConventionBase):
    """
    One file per variable, with no dimension split across files.

    Typical for fields that do not change in time, such as a mask or a
    geometry (``epsi.bin``). Reading attaches exactly the layout coordinates;
    writing produces a single file per DataArray.

    Like the other shipped conventions, it also takes ``layout``,
    ``pattern``, ``check_coords``, ``stacks``, ``name_of`` and ``names``;
    see :ref:`shared-convention-arguments`.

    Examples:
        >>> import numpy as np
        >>> convention = StaticFiles(
        ...     layout=Layout({"x": np.arange(4), "y": np.arange(3)}, dtype="<f4"),
        ...     pattern="{name}.bin",
        ... )
        >>> specs = convention.reader(Path("epsi.bin"))
        >>> specs.name, specs.dims
        ('epsi', ('x', 'y'))

    Attributes:
        pattern (FilenamePattern): Filename pattern declaring ``{name}``. Defaults to ``"{name}.bin"``.
            The other attributes are shared with every shipped convention: ``layout``,
            ``check_coords``, ``stacks``, ``name_of`` and ``names``.

    Raises:
        ValueError: If ``pattern`` does not declare ``{name}``.
        TypeError: If ``names`` is a bare string, not a collection of names.
    """

    pattern: _PatternField = _PatternField("{name}.bin")

    def _extra_coords(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        """Static files encode nothing beyond the name: no extra coordinate."""
        return {}

    def _write_one(self, data_array: xr.DataArray) -> Iterator[WriteSpecs]:
        self.layout.validate(data_array, check_coords=self.check_coords)
        yield WriteSpecs(
            filename=self.pattern.format(name=str(data_array.name)),
            sub_array=self.layout.transpose(data_array),
            dtype=self.layout.dtype,
            order=self.layout.order,
        )


@dataclass(frozen=True)
class _SplitAlongDimension(_ConventionBase):
    """
    Base for conventions writing one file per value of ``time_dim``.

    Attributes:
        time_dim: Name of the dimension split across files.
        time_dtype: Optional dtype for the ``time_dim`` coordinate on read,
            for example ``np.float32`` to match single-precision data. When
            ``None`` the natural type is kept (``int64`` steps, ``float64``
            times).
    """

    time_dim: str = "time"
    time_dtype: DTypeLike | None = None

    def _time_from_fields(self, fields: Mapping[str, Any]) -> Any:
        raise NotImplementedError  # no cov

    def _fields_from_time(self, value: Any) -> dict[str, Any]:
        raise NotImplementedError  # no cov

    def _extra_coords(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        """
        The single-value ``time_dim`` coordinate decoded from the filename.

        Args:
            fields: The parsed filename fields.

        Returns:
            ``{time_dim: array([time])}``.
        """
        time = np.asarray(self._time_from_fields(fields), dtype=self.time_dtype)
        return {self.time_dim: np.atleast_1d(time)}

    def _write_one(self, data_array: xr.DataArray) -> Iterator[WriteSpecs]:
        # All filenames of a slice are computed before its first spec is
        # yielded, so collisions are reported before any file is written.
        name = str(data_array.name)
        self.layout.validate(
            data_array, extra_dims=(self.time_dim,), check_coords=self.check_coords
        )
        values = _coordinate_or_index(data_array, self.time_dim)
        filenames = [
            self.pattern.format(name=name, **self._fields_from_time(value))
            for value in values
        ]
        _require_unique(filenames)
        for index, filename in enumerate(filenames):
            yield WriteSpecs(
                filename=filename,
                sub_array=self.layout.transpose(
                    data_array.isel({self.time_dim: index}, drop=True)
                ),
                dtype=self.layout.dtype,
                order=self.layout.order,
            )


@dataclass(frozen=True)
class StepIndexedFiles(_SplitAlongDimension):
    """
    One file per snapshot, numbered with an integer step counter.

    This is the most common solver convention, for example ``ux-0001.bin``,
    ``ux.0002`` or ``ux0003.dat``. The ``time`` coordinate is derived from the
    step: it is the step itself by default, or ``step * time_step`` when the
    interval between snapshots is known. Writing inverts that mapping and
    refuses coordinate values that do not land on an integer step: within
    ``1e-6`` of a step, or within a few units in the last place of the value
    in its own dtype when that is coarser, so float32 times read with
    ``time_dtype=np.float32`` write back to their steps. That allowance grows
    with the step number. Once it reaches half a step it could accept a value
    that rounds to a neighbouring step, so writing refuses the value and asks
    for a float64 time coordinate; the cutoff is conservative, and refuses
    some values that would still map to the right step. For float32 it
    starts between about one and two million steps, depending on
    ``time_step``.

    Like the other shipped conventions, it also takes ``layout``,
    ``pattern``, ``check_coords``, ``stacks``, ``name_of`` and ``names``;
    see :ref:`shared-convention-arguments`.

    Examples:
        >>> import numpy as np
        >>> convention = StepIndexedFiles(
        ...     layout=Layout({"x": np.arange(4), "y": np.arange(3)}),
        ...     pattern="{name}-{step:04d}.bin",
        ...     time_step=0.5,
        ... )
        >>> specs = convention.reader(Path("ux-0007.bin"))
        >>> specs.name, specs.coords["time"]
        ('ux', array([3.5]))
        >>> da = xr.DataArray(
        ...     np.zeros((4, 3, 2)),
        ...     coords={"x": np.arange(4), "y": np.arange(3), "time": [1.0, 1.5]},
        ...     name="ux",
        ... )
        >>> [spec.filename for spec in convention.writer(da)]
        ['ux-0002.bin', 'ux-0003.bin']

    Attributes:
        pattern (FilenamePattern): Filename pattern declaring ``{name}`` and ``{step}``.
            Defaults to ``"{name}-{step:04d}.bin"``.
        time_dim: Name of the dimension split across files. Defaults to ``"time"``.
        time_dtype: Optional dtype for the ``time`` coordinate on read, for
            example ``np.float32``, so that arithmetic using the time values
            (``integrate("time")``) keeps single-precision data in float32.
        time_step: Interval between consecutive steps, a finite positive
            number. When ``None`` the ``time`` coordinate is the integer step
            itself.

    Raises:
        ValueError: If ``pattern`` does not declare ``{name}`` and
            ``{step}``, or if ``time_step`` is zero, negative, NaN or
            infinite.
        TypeError: If ``names`` is a bare string, not a collection of names.
    """

    pattern: _PatternField = _PatternField("{name}-{step:04d}.bin")
    time_step: float | None = None

    _required_fields: ClassVar[frozenset[str]] = frozenset({"name", "step"})

    def __post_init__(self) -> None:
        """
        Check the pattern fields and that ``time_step`` can map steps to times.

        Raises:
            ValueError: If the pattern misses a required field, or if
                ``time_step`` is zero, negative, NaN or infinite.
        """
        super().__post_init__()
        if self.time_step is not None and not (
            math.isfinite(self.time_step) and self.time_step > 0
        ):
            # Zero or infinity maps every step to one time, NaN to none, and
            # a negative step numbers the files backwards.
            error_message = (
                "time_step must be a finite positive number, the interval "
                f"between snapshots, not {self.time_step!r}."
            )
            raise ValueError(error_message)

    def _time_from_fields(self, fields: Mapping[str, Any]) -> Any:
        step = np.int64(fields["step"])  # explicit width, stable across platforms
        if self.time_step is None:
            return step
        return step * self.time_step

    def _fields_from_time(self, value: Any) -> dict[str, Any]:
        time_step = 1.0 if self.time_step is None else self.time_step
        step = float(value) / time_step
        if not math.isfinite(step):
            error_message = (
                f"Coordinate value {value} on {self.time_dim!r} is not a finite "
                f"number of steps (time_step={time_step}), so it has no file."
            )
            raise LayoutMismatchError(error_message)
        rounded = round(step)
        tolerance = _step_tolerance(value, time_step)
        if tolerance >= _MAX_STEP_TOLERANCE:
            error_message = (
                f"Coordinate value {value} on {self.time_dim!r} is too coarse "
                f"in {np.asarray(value).dtype} to match its step safely (around "
                f"step {int(rounded)} with time_step={time_step}). Keep the "
                "time coordinate in float64: leave time_dtype unset on read."
            )
            raise LayoutMismatchError(error_message)
        if not math.isclose(step, rounded, rel_tol=0.0, abs_tol=tolerance):
            hint = (
                "Set time_step to the interval between snapshots"
                if self.time_step is None
                else f"Check that time_step={self.time_step} matches the data"
            )
            error_message = (
                f"Coordinate value {value} on {self.time_dim!r} does not "
                f"correspond to an integer step (got {step}). {hint}, or use "
                "TimeStampedFiles to encode the value itself in the filename."
            )
            raise LayoutMismatchError(error_message)
        return {"step": int(rounded)}


@dataclass(frozen=True)
class TimeStampedFiles(_SplitAlongDimension):
    """
    One file per snapshot, named with the physical time of the snapshot.

    Some solvers write ``ux-0.250.bin`` instead of a step counter. The ``time``
    coordinate is the float parsed from the filename, so what is on disk is
    the single source of truth. Writing formats each coordinate value with the
    pattern precision and refuses arrays whose values collide at that precision.

    Like the other shipped conventions, it also takes ``layout``,
    ``pattern``, ``check_coords``, ``stacks``, ``name_of`` and ``names``;
    see :ref:`shared-convention-arguments`.

    Examples:
        >>> import numpy as np
        >>> convention = TimeStampedFiles(
        ...     layout=Layout({"x": np.arange(4)}),
        ...     pattern="{name}-{time:.3f}.bin",
        ... )
        >>> convention.reader(Path("ux-0.250.bin")).coords["time"]
        array([0.25])

    Attributes:
        pattern (FilenamePattern): Filename pattern declaring ``{name}`` and ``{time}``.
            Defaults to ``"{name}-{time:.3f}.bin"``.
        time_dim: Name of the dimension split across files. Defaults to ``"time"``.
        time_dtype: Optional dtype for the ``time`` coordinate on read.

    Raises:
        ValueError: If ``pattern`` does not declare ``{name}`` and
            ``{time}``.
        TypeError: If ``names`` is a bare string, not a collection of names.
    """

    pattern: _PatternField = _PatternField("{name}-{time:.3f}.bin")

    _required_fields: ClassVar[frozenset[str]] = frozenset({"name", "time"})

    def _time_from_fields(self, fields: Mapping[str, Any]) -> Any:
        return float(fields["time"])

    def _fields_from_time(self, value: Any) -> dict[str, Any]:
        return {"time": float(value)}
