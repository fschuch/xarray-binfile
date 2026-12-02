import numpy as np
import pytest
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st

from xarray_binfile.conventions import FilenamePattern, Layout, StepIndexedFiles

NAMES = st.from_regex(r"\A[A-Za-z_][A-Za-z0-9_]{0,7}\Z")
STEPS = st.integers(min_value=-(10**9), max_value=10**9)
TIMES = st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False)


@pytest.mark.parametrize(
    ("template", "filename", "expected"),
    [
        ("{name}-{step:04d}.bin", "ux-0007.bin", {"name": "ux", "step": 7}),
        ("{name}-{step:04d}.bin", "ux-12345.bin", {"name": "ux", "step": 12345}),
        ("{name}{step:03d}", "ux001", {"name": "ux", "step": 1}),
        ("{name}.{step:d}", "phi1.42", {"name": "phi1", "step": 42}),
        ("{name}-{time:.3f}.bin", "ux-0.250.bin", {"name": "ux", "time": 0.25}),
        ("{name}-{time:e}.bin", "ux-2.500000e-01.bin", {"name": "ux", "time": 0.25}),
        ("{name}-{time:g}.bin", "ux-1e+06.bin", {"name": "ux", "time": 1e6}),
        ("{name}-{time:.0f}.bin", "ux-1.bin", {"name": "ux", "time": 1.0}),
        ("{name}-{step:04d}.bin", "ux--005.bin", {"name": "ux", "step": -5}),
        ("{name}-{step:04d}.bin", "ux--12345.bin", {"name": "ux", "step": -12345}),
        ("{name}.bin", "epsi.bin", {"name": "epsi"}),
    ],
)
def test_parse(template, filename, expected):
    assert FilenamePattern(template).parse(filename) == expected


@pytest.mark.parametrize(
    "filename",
    [
        "ux-0001.bin.bak",
        "ux-001.bin",
        "ux--01.bin",
        "ux_0001.bin",
        "ux-0001.dat",
        "prefix/ux-0001.bin",
    ],
)
def test_parse_rejects_non_matching(filename):
    pattern = FilenamePattern("{name}-{step:04d}.bin")

    assert not pattern.matches(filename)
    with pytest.raises(ValueError, match="does not match the pattern"):
        pattern.parse(filename)


@pytest.mark.parametrize(
    "template",
    [
        "no-fields.bin",
        "{}-{step:04d}.bin",
        "{name!r}.bin",
        "{name}-{name}.bin",
        "{step:x}",
    ],
)
def test_invalid_templates_are_rejected(template):
    with pytest.raises(ValueError):
        FilenamePattern(template)


# Field names become regex group names, so they must be identifiers
# (https://github.com/fschuch/xarray-binfile/issues/76).


@pytest.mark.parametrize(
    "template",
    [
        pytest.param("{0}-{step:04d}.bin", id="positional"),
        pytest.param("{a.b}.bin", id="attribute"),
        pytest.param("{a[0]}.bin", id="index"),
        pytest.param("{a b}.bin", id="space"),
        pytest.param("{1x}.bin", id="leading-digit"),
    ],
)
def test_field_names_must_be_identifiers(template):
    with pytest.raises(ValueError, match="must be identifiers"):
        FilenamePattern(template)


@pytest.mark.parametrize("name", ["é", "class", "_x1"])
def test_any_identifier_is_a_field_name(name):
    pattern = FilenamePattern(f"{{{name}}}.bin")

    assert pattern.parse(pattern.format(**{name: "u"})) == {name: "u"}


# A width pads with zeros only after ``0``; otherwise it pads with spaces
# (https://github.com/fschuch/xarray-binfile/issues/76).


@pytest.mark.parametrize("spec", ["012.3e", "012.3E", "016e"])
@pytest.mark.parametrize("time", [1.5, -1.5, 12345.678])
def test_zero_filled_scientific_notation_reads_back(spec, time):
    pattern = FilenamePattern(f"u-{{time:{spec}}}.bin")

    filename = pattern.format(time=time)

    assert pattern.parse(filename) == {"time": float(f"{time:{spec}}")}


@pytest.mark.parametrize("spec", ["01.3e", "012.3e"])
def test_zero_filled_scientific_notation_keeps_a_name_ending_in_a_digit(spec):
    # The mantissa has one significant digit; only zeros may come before it.
    pattern = FilenamePattern(f"{{name}}{{time:{spec}}}")

    filename = pattern.format(name="phi1", time=1.5)

    assert pattern.parse(filename) == {"name": "phi1", "time": 1.5}


@pytest.mark.parametrize("spec", ["01.3e", "09.3e", "012e"])
def test_a_width_that_never_pads_keeps_a_name_ending_in_zero(spec):
    # ``e`` writes at least 9 characters with 3 decimals, 12 with 6, so these
    # widths add no zeros and the name keeps its own.
    pattern = FilenamePattern(f"{{name}}{{time:{spec}}}")

    filename = pattern.format(name="phi0", time=1.5)

    assert pattern.parse(filename) == {"name": "phi0", "time": 1.5}


def test_a_width_that_pads_refuses_a_name_ending_in_zero():
    # As with zero-filled integers, the zeros of the name and of the fill
    # cannot be told apart without a separator.
    pattern = FilenamePattern("{name}{time:012.3e}")

    with pytest.raises(ValueError, match="read back as"):
        pattern.format(name="phi0", time=1.5)


@pytest.mark.parametrize("spec", ["08.3f", "08g", "04d"])
@pytest.mark.parametrize("value", [1, -1, 12345])
def test_other_zero_filled_widths_read_back(spec, value):
    pattern = FilenamePattern(f"u-{{value:{spec}}}.bin")

    filename = pattern.format(value=value)

    assert pattern.parse(filename) == {"value": type(value)(float(f"{value:{spec}}"))}


@pytest.mark.parametrize("spec", ["12.3e", "8.3f", "8g", "4d"])
def test_space_padded_widths_are_rejected(spec):
    with pytest.raises(ValueError, match="zero-fill"):
        FilenamePattern(f"u-{{value:{spec}}}.bin")


@given(name=NAMES, step=STEPS)
def test_step_roundtrip(name, step):
    pattern = FilenamePattern("{name}-{step:04d}.bin")

    assert pattern.parse(pattern.format(name=name, step=step)) == {
        "name": name,
        "step": step,
    }


@given(name=st.from_regex(r"\A[A-Za-z_][A-Za-z0-9_]{0,6}[A-Za-z_]\Z"), step=STEPS)
def test_step_roundtrip_without_separator(name, step):
    # Without a separator the name must not end with a digit, or the split
    # between name and step is ambiguous.
    pattern = FilenamePattern("{name}{step:03d}.bin")

    assert pattern.parse(pattern.format(name=name, step=step)) == {
        "name": name,
        "step": step,
    }


@pytest.mark.parametrize(
    ("template", "fields"),
    [
        ("{name}-{step:04d}.bin", {"name": "u.x", "step": 1}),
        ("{name}-{step:04d}.bin", {"name": "u-x", "step": 1}),
        ("{name}-{step:04d}.bin", {"name": "", "step": 1}),
        ("{name}-{time:.3f}.bin", {"name": "ux", "time": float("nan")}),
    ],
)
def test_format_rejects_values_that_do_not_parse_back(template, fields):
    pattern = FilenamePattern(template)

    with pytest.raises(ValueError, match="cannot be parsed back"):
        pattern.format(**fields)


@pytest.mark.parametrize("precision", [0, 1, 3])
@given(name=NAMES, time=TIMES)
def test_fixed_precision_roundtrip(precision, name, time):
    pattern = FilenamePattern(f"{{name}}-{{time:.{precision}f}}.bin")

    parsed = pattern.parse(pattern.format(name=name, time=time))

    assert parsed["name"] == name
    assert parsed["time"] == pytest.approx(time, abs=0.5 * 10**-precision)


@given(name=NAMES, time=TIMES)
def test_time_roundtrip_within_precision(name, time):
    pattern = FilenamePattern("{name}-{time:.3f}.bin")

    parsed = pattern.parse(pattern.format(name=name, time=time))

    assert parsed["name"] == name
    assert parsed["time"] == pytest.approx(time, abs=0.5e-3)


@given(name=NAMES, time=TIMES)
def test_time_roundtrip_is_exact_with_repr_precision(name, time):
    pattern = FilenamePattern("{name}-{time:.17g}.bin")

    assert pattern.parse(pattern.format(name=name, time=time)) == {
        "name": name,
        "time": time,
    }


class TestExactWidth:
    def test_parse_keeps_digits_in_the_name(self):
        pattern = FilenamePattern("{name}{step:03d}", exact_width=True)

        assert pattern.parse("phi1000") == {"name": "phi1", "step": 0}
        assert pattern.parse("ux001") == {"name": "ux", "step": 1}

    def test_default_is_minimum_width(self):
        assert FilenamePattern("{name}{step:03d}").parse("phi1000") == {
            "name": "phi",
            "step": 1000,
        }

    def test_rejects_wider_steps_at_format_time(self):
        pattern = FilenamePattern("{name}-{step:03d}.bin", exact_width=True)

        with pytest.raises(ValueError, match="cannot be parsed back"):
            pattern.format(name="ux", step=1000)

    def test_signed_values_count_the_sign(self):
        pattern = FilenamePattern("{name}-{step:03d}.bin", exact_width=True)

        assert pattern.parse("ux--05.bin") == {"name": "ux", "step": -5}
        assert not pattern.matches("ux--005.bin")

    @given(name=NAMES, step=st.integers(min_value=0, max_value=999))
    def test_roundtrip(self, name, step):
        pattern = FilenamePattern("{name}{step:03d}", exact_width=True)

        assert pattern.parse(pattern.format(name=name, step=step)) == {
            "name": name,
            "step": step,
        }


class TestGlob:
    @pytest.mark.parametrize(
        ("template", "fixed", "expected"),
        [
            ("{name}-{step:04d}.bin", {}, "*-*.bin"),
            ("{name}-{step:04d}.bin", {"name": "ux"}, "ux-*.bin"),
            ("{name}-{step:04d}.bin", {"step": 7}, "*-0007.bin"),
            ("{name}{step:03d}", {}, "**"),
            ("{name}.bin", {"name": "epsi"}, "epsi.bin"),
        ],
    )
    def test_glob(self, template, fixed, expected):
        assert FilenamePattern(template).glob(**fixed) == expected

    def test_glob_rejects_unknown_field(self):
        pattern = FilenamePattern("{name}.bin")

        with pytest.raises(ValueError, match="Unknown field"):
            pattern.glob(step=1)

    def test_glob_matches_formatted_names(self, tmp_path):
        pattern = FilenamePattern("{name}-{step:04d}.bin")
        for name, step in (("ux", 1), ("uy", 2)):
            (tmp_path / pattern.format(name=name, step=step)).touch()
        (tmp_path / "epsi.bin").touch()

        assert sorted(p.name for p in tmp_path.glob(pattern.glob())) == [
            "ux-0001.bin",
            "uy-0002.bin",
        ]
        assert [p.name for p in tmp_path.glob(pattern.glob(name="ux"))] == [
            "ux-0001.bin"
        ]

    # Only the fields are wildcards; the rest is matched literally, as
    # ``parse`` does (https://github.com/fschuch/xarray-binfile/issues/76).

    @pytest.mark.parametrize(
        ("template", "fixed", "expected"),
        [
            pytest.param("u[0]-{step:04d}.bin", {}, "u[[]0]-*.bin", id="brackets"),
            pytest.param("u*-{step:04d}.bin", {}, "u[*]-*.bin", id="star"),
            pytest.param("u?-{step:04d}.bin", {}, "u[?]-*.bin", id="question"),
            pytest.param(
                "{name}-{step:04d}.bin", {"name": "u[0]"}, "u[[]0]-*.bin", id="fixed"
            ),
        ],
    )
    def test_glob_escapes_everything_but_the_fields(self, template, fixed, expected):
        assert FilenamePattern(template).glob(**fixed) == expected

    def test_glob_keeps_folder_segments_of_a_fixed_name(self):
        pattern = FilenamePattern("{name}-{step:04d}.bin")

        assert pattern.glob(name="geometry/epsi") == "geometry/epsi-*.bin"

    @pytest.mark.xfail(strict=True, reason="#102 review: folder kept inside the template")
    def test_glob_puts_a_fixed_name_folder_in_front_as_format_does(self, tmp_path):
        pattern = FilenamePattern("prefix-{name}-{step:04d}.bin")
        written = pattern.format(name="geometry/epsi", step=1)
        (tmp_path / written).parent.mkdir()
        (tmp_path / written).touch()

        assert pattern.glob(name="geometry/epsi") == "geometry/prefix-epsi-*.bin"
        assert [
            p.relative_to(tmp_path).as_posix()
            for p in tmp_path.glob(pattern.glob(name="geometry/epsi"))
        ] == [written]

    @pytest.mark.xfail(strict=True, reason="#102 review: the folder is not checked")
    def test_glob_rejects_a_malformed_folder_as_format_does(self):
        pattern = FilenamePattern("{name}-{step:04d}.bin")

        with pytest.raises(ValueError, match="Invalid folder prefix"):
            pattern.glob(name="../epsi")

    def test_glob_finds_a_file_with_brackets_in_its_name(self, tmp_path):
        pattern = FilenamePattern("u[0]-{step:04d}.bin")
        for name in ("u[0]-0001.bin", "u0-0001.bin"):
            (tmp_path / name).touch()

        assert [p.name for p in tmp_path.glob(pattern.glob())] == ["u[0]-0001.bin"]


class TestFolderPrefix:
    def test_format_keeps_folder_segments(self):
        pattern = FilenamePattern("{name}-{step:04d}.bin")

        assert pattern.format(name="geometry/epsi", step=0) == "geometry/epsi-0000.bin"
        assert pattern.format(name="a/b/c", step=0) == "a/b/c-0000.bin"

    @pytest.mark.parametrize("name", ["../epsi", "./epsi", "/epsi", "a//epsi"])
    def test_format_rejects_malformed_prefix(self, name):
        pattern = FilenamePattern("{name}.bin")

        with pytest.raises(ValueError, match="Invalid folder prefix"):
            pattern.format(name=name)

    def test_parse_still_works_on_bare_filenames_only(self):
        pattern = FilenamePattern("{name}.bin")

        assert not pattern.matches("geometry/epsi.bin")
        assert pattern.parse("epsi.bin") == {"name": "epsi"}


class TestFormatParsesBackToTheSameFields:
    """
    A formatted filename must read back as the fields it was built from.

    From the pyOpenSci review, https://github.com/fschuch/xarray-binfile/issues/66:
    ``format`` only checked that the filename matched the pattern. Without a
    separator after ``{name}``, ``ux`` at step 1000 was written as ``ux1000``
    and read back as a new variable ``ux1`` at step 0.
    """

    def test_the_reviewers_step_is_refused_before_any_file_is_written(self):
        convention = StepIndexedFiles(
            Layout({"x": [0, 1]}),
            pattern=FilenamePattern("{name}{step:03d}", exact_width=True),
        )
        ux = xr.DataArray(
            np.ones((2, 2)), coords={"x": [0, 1], "time": [999, 1000]}, name="ux"
        )
        specs = convention.writer(ux)  # a generator: nothing is formatted yet

        with pytest.raises(ValueError, match="read back as"):
            next(specs)

    @pytest.mark.parametrize(
        ("pattern", "fields"),
        [
            pytest.param(
                FilenamePattern("{name}{step:03d}", exact_width=True),
                {"name": "ux", "step": 1000},
                id="wider-step-exact-width",
            ),
            pytest.param(
                FilenamePattern("{name}{step:03d}"),
                {"name": "phi1", "step": 5},
                id="name-ending-in-a-digit",
            ),
            pytest.param(
                FilenamePattern("{name}{time:.3f}"),
                {"name": "phi1", "time": 0.25},
                id="fixed-point-time",
            ),
            pytest.param(
                FilenamePattern("{name}{time:g}"),
                {"name": "u1", "time": 0.5},
                id="general-time",
            ),
            pytest.param(
                FilenamePattern("{name}_{step}"),
                {"name": "a_b", "step": 3},
                id="string-field",
            ),
        ],
    )
    def test_filenames_that_read_back_differently_are_refused(self, pattern, fields):
        with pytest.raises(ValueError, match="read back as"):
            pattern.format(**fields)

    @pytest.mark.parametrize(
        ("pattern", "fields", "expected"),
        [
            pytest.param(
                FilenamePattern("{name}{step:03d}", exact_width=True),
                {"name": "phi1", "step": 999},
                "phi1999",
                id="exact-width-name-ending-in-a-digit",
            ),
            pytest.param(
                FilenamePattern("{name}-{time:.3f}.bin"),
                {"name": "ux", "time": 0.12345},
                "ux-0.123.bin",
                id="rounded-by-the-format",
            ),
            pytest.param(
                FilenamePattern("{name}{time:.3f}"),
                {"name": "phi", "time": np.float32(0.12345)},
                "phi0.123",
                id="float32",
            ),
            pytest.param(
                FilenamePattern("{name}{step:03d}"),
                {"name": "ux", "step": np.int64(5)},
                "ux005",
                id="int64",
            ),
            pytest.param(
                FilenamePattern("{name}-{time:e}.bin"),
                {"name": "ux", "time": 1 / 3},
                "ux-3.333333e-01.bin",
                id="exponent",
            ),
            pytest.param(
                FilenamePattern("{name}-{step:04d}.bin"),
                {"name": "geometry/epsi", "step": 0},
                "geometry/epsi-0000.bin",
                id="folder-prefix",
            ),
        ],
    )
    def test_filenames_that_read_back_the_same_are_accepted(
        self, pattern, fields, expected
    ):
        assert pattern.format(**fields) == expected

    @given(name=NAMES, step=st.integers(min_value=0, max_value=10**5))
    def test_without_a_separator_a_filename_is_refused_or_reads_back(self, name, step):
        pattern = FilenamePattern("{name}{step:03d}")

        try:
            filename = pattern.format(name=name, step=step)
        except ValueError:
            return
        assert pattern.parse(filename) == {"name": name, "step": step}
