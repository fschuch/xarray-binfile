"""
Compose several conventions, by the folder their files live in or by filename.
"""

import copy
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from pathlib import Path, PurePosixPath

import xarray as xr

from xarray_binfile.conventions.base import Convention, scan_files
from xarray_binfile.conventions.layout import LayoutMismatchError
from xarray_binfile.conventions.protocol import ConventionProtocol
from xarray_binfile.read.file_metadata import ReadSpecs
from xarray_binfile.write.file_metadata import WriteSpecs


def _is_inside(parent_parts: tuple[str, ...], folder: Path) -> bool:
    """
    Check whether a parent path ends with ``folder``.

    The root folder (``"."`` or ``""``, no parts) matches every path.

    Args:
        parent_parts: Parts of the file's parent directory.
        folder: Registered folder, possibly nested.

    Returns:
        True if the last components of ``parent_parts`` equal ``folder``.
    """
    folder_parts = folder.parts
    if not folder_parts:
        return True
    return parent_parts[-len(folder_parts) :] == folder_parts


_Writer = Callable[[xr.DataArray], Iterable[WriteSpecs]]


def _single_acceptor(
    candidates: Mapping[str, _Writer], data_array: xr.DataArray
) -> tuple[str, Iterator[WriteSpecs]]:
    """
    Offer ``data_array`` to every convention and require exactly one to accept it.

    A convention that accepts the array but has nothing to write (an empty
    split dimension) does not make the choice ambiguous: it is used only when
    no other convention produces files.

    Args:
        candidates: Writers keyed by a label used in error messages.
        data_array: The array to write.

    Returns:
        The label of the accepting convention and its write specs.

    Raises:
        LayoutMismatchError: If no convention or more than one convention
            accepts the array.
    """
    producing: list[tuple[str, Iterator[WriteSpecs]]] = []
    empty: list[tuple[str, Iterator[WriteSpecs]]] = []
    rejections: list[str] = []
    for label, writer in candidates.items():
        specs = iter(writer(data_array))
        try:
            first = next(specs)
        except LayoutMismatchError as err:
            rejections.append(f"{label!r}: {err}")
        except StopIteration:
            empty.append((label, iter(())))
        else:
            producing.append((label, chain([first], specs)))
    if len(producing) == 1:
        return producing[0]
    if not producing and empty:
        return empty[0]
    status = "No convention accepts" if not producing else "Several conventions accept"
    error_message = (
        f"{status} the array {data_array.name!r} with dims "
        f"{tuple(data_array.dims)}. Accepted by: "
        f"{[label for label, _ in producing]}. Rejected by: {rejections}."
    )
    raise LayoutMismatchError(error_message)


def _stack_by_member(
    dataset: xr.Dataset, claims: Iterable[tuple[Convention, list[Path]]]
) -> xr.Dataset:
    """
    Let each member stack only the variables of the files it claimed.

    Members that read a common variable (one run split in time across
    folders) are stacked together, by the first of them, so components
    spread over their folders end up in one array.

    Args:
        dataset: The dataset read from every claimed file.
        claims: Each member with the files it read.

    Returns:
        The stacked dataset.

    Raises:
        ValueError: If a member stacks variables into a name that another
            member's variable already has.
    """
    for group in _sharing_groups(dataset, claims):
        own = sorted(set().union(*(names for _, _, names in group)))
        member, paths, _ = group[0]
        if len(group) == 1:
            stacked = member._stack_files(dataset[own], paths)
        else:
            stacked = member.stack(dataset[own])
        rest = dataset.drop_vars(own)
        for name in map(str, stacked.data_vars):
            if name not in own and name in rest.variables:
                error_message = (
                    f"Cannot stack into {name!r}: a variable {name!r} already exists "
                    "in the dataset, read by another convention. Rename it, restrict "
                    "``names``, or open with stack=False."
                )
                raise ValueError(error_message)
        # An outer join keeps stacked values the other members did not have
        # (a z component), as stacking within one member does.
        dataset = xr.merge(
            [rest, stacked],
            join="outer",
            compat="no_conflicts",
            combine_attrs="override",
        )
    return dataset


def _sharing_groups(
    dataset: xr.Dataset, claims: Iterable[tuple[Convention, list[Path]]]
) -> list[list[tuple[Convention, list[Path], set[str]]]]:
    """
    Group the claims whose members read a common variable, in claim order.

    Args:
        dataset: The dataset read from every claimed file.
        claims: Each member with the files it read.

    Returns:
        Groups of ``(member, paths, variable names)``; members that share no
        variable are alone in their group.
    """
    present = set(map(str, dataset.data_vars))
    groups: list[list[tuple[Convention, list[Path], set[str]]]] = []
    for member, paths in claims:
        names = {member.name_of_file(path) for path in paths} & present
        sharing = [any(names & n for _, _, n in group) for group in groups]
        merged = [entry for group, s in zip(groups, sharing) if s for entry in group]
        merged.append((member, paths, names))
        groups = [group for group, s in zip(groups, sharing) if not s]
        groups.append(merged)
    return groups


def _longest(
    folders: Iterable[str], predicate: Callable[[tuple[str, ...]], bool]
) -> str | None:
    """
    The most specific registered folder whose parts satisfy ``predicate``.

    Args:
        folders: Registered folder keys.
        predicate: Test on the folder's path parts.

    Returns:
        The longest matching folder, or ``None``.
    """
    matches = [
        (len(parts), folder)
        for folder in folders
        if predicate(parts := Path(folder).parts)
    ]
    return max(matches)[1] if matches else None


@dataclass(frozen=True)
class FolderConventions(Convention):
    """
    Dispatch to one convention per sub-folder.

    Projects often keep arrays of different shapes in different folders, for
    example ``xy_planes/uxy-0001.bin`` next to ``3d/ux-0001.bin``.
    :meth:`open` picks each file's convention by its folder relative to the
    directory it opens. :meth:`reader` on its own, as given to
    ``open_mfdataset``, does not know that directory: it picks the folder that
    matches the end of the file's parent path, the most specific (longest)
    when several match, so in a dataset root named like a registered
    subfolder (``runs/3d`` holding ``3d/``) it takes root files for that
    subfolder's; use :meth:`open` there.
    The variable name does not keep the folder, so :meth:`open` refuses one
    name whose files have different dimensions in different folders, or two
    files at the same position (the first value of every coordinate).
    The root of the dataset is registered as ``"."``; it matches any file not
    claimed by a more specific folder. Writing offers the array to every
    convention and requires exactly one of them to accept it, then prefixes
    the resulting filenames with that folder; a mismatch raises instead of
    guessing. An array whose name starts with a registered folder
    (``"geometry/epsi"``) is sent to that folder's convention directly, under
    the remaining name (``"epsi"``), which resolves the ambiguity between
    folders sharing one layout.

    Examples:
        Planes in one folder, volumes in another:

        >>> import tempfile
        >>> import numpy as np
        >>> from xarray_binfile.conventions import Layout, StepIndexedFiles
        >>> x, y = np.arange(4), np.arange(3)
        >>> conventions = FolderConventions(
        ...     {
        ...         "planes": StepIndexedFiles(Layout({"x": x})),
        ...         "volume": StepIndexedFiles(Layout({"x": x, "y": y})),
        ...     }
        ... )
        >>> dataset = xr.Dataset(
        ...     {
        ...         "ux": (("x", "y", "time"), np.ones((4, 3, 2))),
        ...         "uplane": (("x", "time"), np.zeros((4, 2))),
        ...     },
        ...     coords={"x": x, "y": y, "time": [0, 1]},
        ... )
        >>> with tempfile.TemporaryDirectory() as case:
        ...     dataset.binary_engine.to_file(conventions.writer, case)
        ...     files = [p.relative_to(case).as_posix() for p in conventions.files(case)]
        ...     with conventions.open(case) as opened:
        ...         xr.testing.assert_identical(opened.load(), dataset)
        >>> for file in sorted(files):
        ...     print(file)
        planes/uplane-0000.bin
        planes/uplane-0001.bin
        volume/ux-0000.bin
        volume/ux-0001.bin

    Attributes:
        conventions: Mapping of folder (relative to the dataset root, possibly
            nested such as ``"snapshots/3d"``, or ``"."`` for the root) to
            the convention used inside it.
    """

    conventions: Mapping[str, ConventionProtocol]
    # The directory open() reads, set only on the copy it binds (see _within).
    _root: Path | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Give every member the :class:`Convention` defaults."""
        adapted = {
            folder: Convention.adapt(c) for folder, c in self.conventions.items()
        }
        object.__setattr__(self, "conventions", adapted)

    def _member(self, folder: str) -> Convention:
        return Convention.adapt(self.conventions[folder])

    def _within(self, directory: str | os.PathLike[str], /) -> "FolderConventions":
        """
        A copy that routes each file by its folder relative to ``directory``.

        Matching the end of a file's path cannot tell the dataset root from a
        subfolder of the same name (``runs/3d`` holding ``3d/``); relative to
        the root, the folder is known exactly.

        Args:
            directory: The dataset root being opened.

        Returns:
            The bound copy.
        """
        bound = copy.copy(self)
        object.__setattr__(bound, "_root", Path(directory).absolute())
        return bound

    def _folder_of(self, path: Path) -> str:
        if self._root is not None:
            # Inside open(): the folder relative to the root, exactly.
            parts = path.absolute().parent.relative_to(self._root).parts
            folder = _longest(
                self.conventions, lambda folder_parts: folder_parts == parts
            )
        else:
            # Most specific (longest) folder wins, so "snapshots/3d" is
            # preferred over "3d" whatever the registration order.
            parts = path.parent.parts
            folder = _longest(
                self.conventions,
                lambda folder_parts: _is_inside(parts, Path(*folder_parts)),
            )
        if folder is not None:
            return folder
        error_message = (
            f"No convention registered for the folder of {path}. Known folders: "
            f"{sorted(self.conventions)}."
        )
        raise ValueError(error_message)

    def _folder_for_name(self, name: PurePosixPath) -> str | None:
        """
        Find the registered folder a name is prefixed with.

        Args:
            name: The array name, with folder segments (``geometry/sub/epsi``).

        Returns:
            The longest registered folder the name starts with, or ``None``
            when there is none (the root does not count).
        """
        parts = name.parent.parts
        return _longest(
            self.conventions,
            lambda folder_parts: (
                bool(folder_parts) and parts[: len(folder_parts)] == folder_parts
            ),
        )

    def reader(self, path: Path) -> ReadSpecs:
        """
        Build read specs using the convention of the file's folder.

        Without the dataset root, the folder is the registered one that
        matches the end of the file's parent path (see the class notes).

        Args:
            path: Path to the binary file, inside one of the known folders.

        Returns:
            The metadata required to decode ``path``.

        Raises:
            ValueError: If no convention is registered for the file's folder.
        """
        return self._member(self._folder_of(path)).reader(path)

    def name_of_file(self, path: Path) -> str:
        """
        The variable name of ``path``, decoded by the convention of its folder.

        Args:
            path: Path to the binary file.

        Returns:
            The decoded name.

        Raises:
            ValueError: If no convention is registered for the file's folder,
                or if that convention rejects the file.
        """
        return self._member(self._folder_of(path)).name_of_file(path)

    def _names_of_file(self, path: Path) -> set[str]:
        """
        The names ``path`` can be selected by, from the convention of its folder.

        Args:
            path: An accepted file.

        Returns:
            The names.
        """
        return self._member(self._folder_of(path))._names_of_file(path)

    def writer(self, data_array: xr.DataArray) -> Iterator[WriteSpecs]:
        """
        Yield write specs from the single convention that accepts the array.

        Args:
            data_array: The array to write.

        Yields:
            The accepting convention's write specs, with filenames prefixed by
            its folder (always using ``/`` as separator).

        Raises:
            LayoutMismatchError: If no convention or more than one convention
                accepts the array.
        """
        name = PurePosixPath("" if data_array.name is None else str(data_array.name))
        if folder := self._folder_for_name(name):
            relative = name.relative_to(PurePosixPath(folder)).as_posix()
            folder, specs = _single_acceptor(
                {folder: self.conventions[folder].writer}, data_array.rename(relative)
            )
        else:
            writers = {folder: c.writer for folder, c in self.conventions.items()}
            folder, specs = _single_acceptor(writers, data_array)
        yield from self._prefixed(folder, specs)

    @staticmethod
    def _prefixed(folder: str, specs: Iterator[WriteSpecs]) -> Iterator[WriteSpecs]:
        for spec in specs:
            # POSIX separators on every platform keep filenames deterministic;
            # Windows accepts them when the accessor turns them into paths.
            yield spec._replace(
                filename=PurePosixPath(
                    *Path(folder).parts, *Path(spec.filename).parts
                ).as_posix()
            )

    def files(self, directory: str | os.PathLike[str]) -> list[Path]:
        """
        List the files of every registered folder inside ``directory``.

        Args:
            directory: The dataset root.

        Returns:
            The matching paths, sorted. Folders that do not exist are skipped.
        """
        root = Path(directory)
        found: set[Path] = set()
        for folder in self.conventions:
            target = root / folder
            if target.is_dir():
                found.update(scan_files(target, self._member(folder).accepts))
        return sorted(found)

    def stack(self, dataset: xr.Dataset) -> xr.Dataset:
        """
        Rebuild the stacked arrays declared by the member conventions.

        A dataset does not record the folder each variable came from, so
        every member's stacks apply to all of it. :meth:`open` knows the
        files, and stacks each folder's variables with its own member only.

        Args:
            dataset: A dataset as returned by the ``binfile`` engine.

        Returns:
            The stacked dataset.
        """
        for folder in self.conventions:
            dataset = self._member(folder).stack(dataset)
        return dataset

    def _stack_files(self, dataset: xr.Dataset, paths: Sequence[Path], /) -> xr.Dataset:
        """
        Stack each folder's variables with the convention of that folder.

        Args:
            dataset: The dataset read from ``paths``.
            paths: The files the dataset was read from.

        Returns:
            The stacked dataset.
        """
        claimed: dict[str, list[Path]] = {}
        for path in paths:
            claimed.setdefault(self._folder_of(path), []).append(path)
        return _stack_by_member(
            dataset,
            [(self._member(folder), files) for folder, files in claimed.items()],
        )


@dataclass(frozen=True)
class PatternConventions(Convention):
    """
    Dispatch to the first convention whose filename pattern matches.

    Use it when files following different conventions share one folder, for
    example ``ux-0001.bin`` (a :class:`StepIndexedFiles`) next to
    ``epsi.bin`` (a :class:`StaticFiles`). Reading tries the conventions in
    order and keeps the first whose ``reader`` accepts the filename, so list
    the most specific pattern first. Writing offers the array to every
    convention and requires exactly one of them to accept it.

    Examples:
        A time series next to a static field, in one folder:

        >>> import tempfile
        >>> import numpy as np
        >>> from xarray_binfile.conventions import Layout, StaticFiles, StepIndexedFiles
        >>> layout = Layout({"x": np.arange(4)})
        >>> conventions = PatternConventions(
        ...     [StepIndexedFiles(layout), StaticFiles(layout, pattern="{name}.bin")]
        ... )
        >>> dataset = xr.Dataset(
        ...     {"ux": (("x", "time"), np.ones((4, 2))), "epsi": ("x", np.ones(4))},
        ...     coords={"x": np.arange(4), "time": [0, 1]},
        ... )
        >>> with tempfile.TemporaryDirectory() as case:
        ...     dataset.binary_engine.to_file(conventions.writer, case)
        ...     files = sorted(p.name for p in conventions.files(case))
        ...     with conventions.open(case) as opened:
        ...         dims = {name: opened[name].dims for name in sorted(opened.data_vars)}
        >>> files
        ['epsi.bin', 'ux-0000.bin', 'ux-0001.bin']
        >>> dims
        {'epsi': ('x',), 'ux': ('x', 'time')}

    Attributes:
        conventions: The conventions to try, most specific first.
    """

    conventions: Sequence[ConventionProtocol]

    def __post_init__(self) -> None:
        """Give every member the :class:`Convention` defaults."""
        members = tuple(Convention.adapt(c) for c in self.conventions)
        object.__setattr__(self, "conventions", members)

    @property
    def _members(self) -> tuple[Convention, ...]:
        return tuple(Convention.adapt(c) for c in self.conventions)

    def name_of_file(self, path: Path) -> str:
        """
        The variable name of ``path``, from the first member accepting it.

        Args:
            path: Path to the binary file.

        Returns:
            The decoded name.

        Raises:
            ValueError: If no member accepts the file.
        """
        errors: list[str] = []
        for member in self._members:
            try:
                return member.name_of_file(path)
            except ValueError as err:
                errors.append(str(err))
        error_message = f"No convention accepts the file {path}: {errors}"
        raise ValueError(error_message)

    def _names_of_file(self, path: Path) -> set[str]:
        """
        The names ``path`` can be selected by, from the first member accepting it.

        Args:
            path: An accepted file.

        Returns:
            The names.
        """
        member = next(member for member in self._members if member.accepts(path))
        return member._names_of_file(path)

    def reader(self, path: Path) -> ReadSpecs:
        """
        Build read specs with the first convention that accepts the filename.

        Args:
            path: Path to the binary file.

        Returns:
            The metadata required to decode ``path``.

        Raises:
            ValueError: If no convention accepts the filename.
        """
        errors: list[str] = []
        for convention in self.conventions:
            try:
                return convention.reader(path)
            except ValueError as err:
                errors.append(str(err))
        error_message = f"No convention accepts the file {path}: {errors}"
        raise ValueError(error_message)

    def writer(self, data_array: xr.DataArray) -> Iterator[WriteSpecs]:
        """
        Yield write specs from the single convention that accepts the array.

        Reading keeps the first member that accepts a filename, so a member
        whose filename an earlier member also accepts would have the file
        read back as that member's, with other coordinates or dimensions.
        Such a member is refused for the array, as :meth:`FilenamePattern.format`
        refuses a filename its own pattern would read as other values.

        Args:
            data_array: The array to write.

        Yields:
            The accepting convention's write specs.

        Raises:
            LayoutMismatchError: If no convention or more than one convention
                accepts the array.
        """
        members = self._members
        candidates = {
            f"{index}:{type(member).__name__}": partial(
                self._read_back_by_writer, index, member
            )
            for index, member in enumerate(members)
        }
        _, specs = _single_acceptor(candidates, data_array)
        yield from specs

    def _read_back_by_writer(
        self, index: int, member: Convention, data_array: xr.DataArray
    ) -> Iterator[WriteSpecs]:
        """
        The member's write specs, if no earlier member would read their files.

        Every spec is built before the first is yielded, so the refusal comes
        before any file is written, when the composite still tries the others.

        Args:
            index: The member's position in reading order.
            member: The member writing ``data_array``.
            data_array: The array to write.

        Yields:
            The member's write specs.

        Raises:
            LayoutMismatchError: If an earlier member accepts one of the
                filenames, besides the member's own rejections.
        """
        specs = list(member.writer(data_array))
        earlier = list(enumerate(self._members[:index]))
        for spec in specs:
            path = Path(spec.filename)
            for position, other in earlier:
                if other.accepts(path):
                    error_message = (
                        f"The file {path.name!r} would be read by "
                        f"{position}:{type(other).__name__}, listed before, "
                        "so it would not read back as written. Separate the "
                        "fields of the patterns with a character the values "
                        "cannot contain, such as '-' or '.'."
                    )
                    raise LayoutMismatchError(error_message)
        yield from specs

    def files(self, directory: str | os.PathLike[str]) -> list[Path]:
        """
        List the files in ``directory`` accepted by any of the conventions.

        Args:
            directory: The folder to scan (not recursively).

        Returns:
            The matching paths, sorted.
        """
        members = self._members
        return scan_files(directory, lambda path: any(m.accepts(path) for m in members))

    def stack(self, dataset: xr.Dataset) -> xr.Dataset:
        """
        Rebuild the stacked arrays declared by the member conventions.

        A dataset does not record which member read each variable, so every
        member's stacks apply to all of it. :meth:`open` knows the files, and
        stacks each member's variables with that member only.

        Args:
            dataset: A dataset as returned by the ``binfile`` engine.

        Returns:
            The stacked dataset.
        """
        for member in self._members:
            dataset = member.stack(dataset)
        return dataset

    def _stack_files(self, dataset: xr.Dataset, paths: Sequence[Path], /) -> xr.Dataset:
        """
        Stack each member's variables with that member, as :meth:`reader` picks it.

        Args:
            dataset: The dataset read from ``paths``.
            paths: The files the dataset was read from.

        Returns:
            The stacked dataset.
        """
        members = self._members
        claimed: dict[int, list[Path]] = {}
        for path in paths:
            index = next(i for i, member in enumerate(members) if member.accepts(path))
            claimed.setdefault(index, []).append(path)
        return _stack_by_member(
            dataset, [(members[index], files) for index, files in claimed.items()]
        )
