"""Smoke tests: parse, value access, exact round-trip."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from textwrap import dedent

import pytest

import tomlrt
from _helpers import reparses, td

# ---------------------------------------------------------------------------
# Round-trip corpus: dumps(parse(s)) == s, byte-for-byte.
# ---------------------------------------------------------------------------

ROUND_TRIP_CORPUS: list[str] = [
    "",
    "\n",
    "# just a comment\n",
    "key = 1\n",
    "key = 1",  # no trailing newline
    "key = 1  ",  # no trailing newline, trailing whitespace runs to EOF
    'name = "Tom"\n',
    "title = 'literal'\n",
    "pi = 3.14\n",
    "neg = -7\n",
    "hex = 0xCAFE_BABE\n",
    "oct = 0o755\n",
    "bin = 0b1010\n",
    "huge = 1_000_000\n",
    "flag = true\nother = false\n",
    "arr = [1, 2, 3]\n",
    'mixed = [1, "two", 3.0]\n',
    "nested = [[1, 2], [3, 4]]\n",
    "point = { x = 1, y = 2 }\n",
    dedent(
        """\
        # leading file comment
        title = "TOML Example"

        [owner]
        name = "Tom Preston-Werner"
        dob = 1979-05-27T07:32:00-08:00 # First class dates

        [database]
        enabled = true
        ports = [ 8000, 8001, 8002 ]
        data = [ ["delta", "phi"], [3.14] ]
        temp_targets = { cpu = 79.5, case = 72.0 }

        [servers]

          [servers.alpha]
          ip = "10.0.0.1"
          role = "frontend"

          [servers.beta]
          ip = "10.0.0.2"
          role = "backend"
        """,
    ),
    dedent(
        """\
        [[products]]
        name = "Hammer"
        sku = 738594937

        [[products]]  # empty table within the array

        [[products]]
        name = "Nail"
        sku = 284758393

        color = "gray"
        """,
    ),
    dedent(
        """\
        # dotted keys
        physical.color = "orange"
        physical.shape = "round"
        site."google.com" = true
        """,
    ),
    dedent(
        '''\
        str1 = """
        Roses are red
        Violets are blue"""
        str2 = """\\
            The quick brown \\
            fox jumps over \\
            the lazy dog.\\
            """
        path = 'C:\\Users\\nodejs\\templates'
        regex2 = \'\'\'I [dw]on\'t need \\d{2} apples\'\'\'
        '''
    ),
    dedent(
        """\
        odt1 = 1979-05-27T07:32:00Z
        odt2 = 1979-05-27T00:32:00-07:00
        ldt1 = 1979-05-27T07:32:00
        ldt2 = 1979-05-27T00:32:00.999999
        ld1 = 1979-05-27
        lt1 = 07:32:00
        lt2 = 00:32:00.999999
        """,
    ),
    # CRLF immediately after a multi-line string opening triple is
    # trimmed by the parser, so it must be re-emitted verbatim too.
    # CRLF inside the body must also pass through unchanged.
    'a = """\r\nfirst\r\nsecond\r\n"""\n',
    "b = '''\r\nfirst\r\nsecond\r\n'''\n",
    # CRLF inside an array body — exercises the scanner's CRLF
    # newline-detection path.
    "arr = [\r\n  1,\r\n  2,\r\n]\r\n",
]


@pytest.mark.parametrize("src", ROUND_TRIP_CORPUS)
def test_round_trip(src: str) -> None:
    doc = tomlrt.loads(src)
    assert tomlrt.dumps(doc) == src


@pytest.mark.parametrize(
    ("kind", "newline"),
    [("dotted", "\n"), ("inline", "\r\n"), ("section", "\n"), ("aot", "\r\n")],
    ids=["dotted", "inline-crlf", "section", "aot-crlf"],
)
def test_deep_mixed_key_preserves_spelling(kind: str, newline: str) -> None:
    spellings = ("bare{}", '"quoted.{}"', "'literal {}'")
    parts = [spellings[i % len(spellings)].format(i) for i in range(128)]
    separators = (" . ", ".\t", "\t. ")
    key = parts[0] + "".join(
        separators[i % len(separators)] + part for i, part in enumerate(parts[1:])
    )
    if kind == "dotted":
        src = f"{key}\t= 0x2a # value\n"
    elif kind == "inline":
        src = f"root = {{ {key}\t= 0x2a }} # value\n"
    elif kind == "section":
        src = td(f"""
            [ {key}\t]
            value = 0x2a # value
            """)
    else:
        src = td(f"""
            [[ {key}\t]]
            value = 0x2a # value
            """)
    src = src.replace("\n", newline)
    doc = tomlrt.loads(src)
    assert tomlrt.dumps(doc) == src
    assert doc.to_dict() == reparses(src)


# ---------------------------------------------------------------------------
# Value access
# ---------------------------------------------------------------------------


def test_basic_value_access() -> None:
    doc = tomlrt.loads(
        dedent(
            """\
            title = "Example"
            count = 42
            ratio = 0.75
            on = true

            [owner]
            name = "Tom"
            """,
        ),
    )
    assert doc["title"] == "Example"
    assert doc["count"] == 42
    assert doc["ratio"] == 0.75
    assert doc["on"] is True
    owner = doc["owner"]
    assert isinstance(owner, tomlrt.Table)
    assert owner["name"] == "Tom"


def test_arrays_are_real_lists() -> None:
    doc = tomlrt.loads("xs = [1, 2, 3]\n")
    xs = doc["xs"]
    assert isinstance(xs, list)
    assert xs == [1, 2, 3]


def test_inline_table_access() -> None:
    doc = tomlrt.loads("p = { x = 1, y = 2 }\n")
    p = doc["p"]
    assert isinstance(p, tomlrt.Table)
    assert dict(p) == {"x": 1, "y": 2}


def test_table_is_inline_distinguishes_section_from_inline() -> None:
    doc = tomlrt.loads(
        td(
            """
            inline = { y = 2 }

            [section]
            x = 1
            """,
        ),
    )
    section = doc["section"]
    inline = doc["inline"]
    assert isinstance(section, tomlrt.Table)
    assert isinstance(inline, tomlrt.Table)
    assert section.is_inline is False
    assert inline.is_inline is True


def test_table_is_inline_for_factory_constructors() -> None:
    assert tomlrt.Table.section().is_inline is False
    assert tomlrt.Table.inline().is_inline is True


def test_nested_tables_and_dotted_keys() -> None:
    src = dedent(
        """\
        [a.b.c]
        v = 1

        [a]
        x = 2
        """,
    )
    doc = tomlrt.loads(src)
    a = doc["a"]
    assert isinstance(a, tomlrt.Table)
    assert a["x"] == 2
    b = a["b"]
    assert isinstance(b, tomlrt.Table)
    c = b["c"]
    assert isinstance(c, tomlrt.Table)
    assert c["v"] == 1


def test_array_of_tables() -> None:
    src = dedent(
        """\
        [[products]]
        name = "Hammer"

        [[products]]
        name = "Nail"
        """,
    )
    doc = tomlrt.loads(src)
    products = doc["products"]
    assert isinstance(products, list)
    assert len(products) == 2
    p0 = products[0]
    p1 = products[1]
    assert isinstance(p0, tomlrt.Table)
    assert isinstance(p1, tomlrt.Table)
    assert p0["name"] == "Hammer"
    assert p1["name"] == "Nail"


def test_datetime_values() -> None:
    doc = tomlrt.loads(
        dedent(
            """\
            odt = 1979-05-27T07:32:00Z
            ldt = 1979-05-27T07:32:00
            ld = 1979-05-27
            lt = 07:32:00
            """,
        ),
    )
    assert doc["odt"] == datetime(1979, 5, 27, 7, 32, 0, tzinfo=UTC)
    assert doc["ldt"] == datetime(1979, 5, 27, 7, 32, 0)  # noqa: DTZ001 - local datetime is naive by spec
    assert doc["ld"] == date(1979, 5, 27)
    assert doc["lt"] == time(7, 32, 0)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src",
    [
        "key =\n",
        "= 1\n",
        '"unterminated\n',
        "x = 01\n",
        "x = 1__0\n",
        "x = 1.\n",
        "x = .1\n",
        # Inline table missing '=' between key and value.
        "t = { a 1 }\n",
        # Hex/oct/bin integers with consecutive underscores.
        "x = 0xff__ff\n",
        "x = 0o7__7\n",
        "x = 0b1__1\n",
        # Signed integer with no body.
        "x = +\n",
        "x = -\n",
        # Float with no mantissa, and float with leading-zero mantissa.
        "x = +e5\n",
        "x = 01e1\n",
        # Misplaced underscore between exponent sign and digits.
        "x = 1e+_1\n",
        "x = 1e-_1\n",
        "x = 1E+_1\n",
        "x = 1E-_1\n",
        "x = 1.2e+_3\n",
        # Unterminated multi-line strings after a non-empty body.
        'x = """abc',
        "x = '''abc",
        # Stray CR (no following LF) inside multi-line strings.
        'x = """ab\rcd"""\n',
        "x = '''ab\rcd'''\n",
        # Malformed time literals.
        "t = 12:30:\n",
        "t = 12:30T05\n",
        "t = 12:30:00.\n",
        # Control character U+007F is not allowed in basic strings.
        's = "ab\x7fcd"\n',
        # TOML grammar restricts every digit position in date/time
        # literals to ASCII 0-9. ``str.isdigit`` and bare ``int``
        # accept other Unicode decimal digits (Arabic-Indic,
        # Devanagari, ...) — they must be rejected.
        "a = \u0662\u0660\u0662\u0664-01-01\n",  # Arabic-Indic year
        "a = 2024-\u0660\u0661-01\n",  # Arabic-Indic month
        "a = 2024-01-\u0660\u0661\n",  # Arabic-Indic day
        "a = \u0660\u0660:00:00\n",  # Arabic-Indic hour
        "a = 00:\u0660\u0660:00\n",  # Arabic-Indic minute
        "a = 00:00:\u0660\u0660\n",  # Arabic-Indic second
        "a = 00:00:00.\u0660\u0660\u0660\n",  # Arabic-Indic fraction
        "a = 2024-01-01T00:00:00+\u0660\u0661:00\n",  # offset hour
        "a = 2024-01-01T00:00:00+01:\u0660\u0660\n",  # offset minute
        "a = 2024-01-01 \u0660\u0660:00:00\n",  # space-separator look-ahead
        # Truncated input: whitespace scans run all the way to EOF
        # with no token following, rather than stopping on a
        # non-whitespace character.
        "a =   ",  # post-'=' whitespace, then EOF instead of a value
        "a = [1,   ",  # in-array whitespace, then EOF instead of ']'
        "a  ",  # key trailing whitespace, then EOF instead of '='
        "a.  ",  # dotted-key separator whitespace, then EOF instead of a key
    ],
)
def test_parse_errors(src: str) -> None:
    with pytest.raises(tomlrt.TOMLParseError):
        tomlrt.loads(src)


def test_deep_array_nesting_raises_parse_error_not_recursionerror() -> None:
    payload = "x = " + "[" * 500 + "1" + "]" * 500 + "\n"
    with pytest.raises(tomlrt.TOMLParseError, match="nesting exceeds"):
        tomlrt.loads(payload)


def test_deep_inline_table_nesting_raises_parse_error() -> None:
    payload = "x = " + "{a=" * 500 + "1" + "}" * 500 + "\n"
    with pytest.raises(tomlrt.TOMLParseError, match="nesting exceeds"):
        tomlrt.loads(payload)


def test_overlong_integer_raises_parse_error_not_valueerror() -> None:
    # CPython caps int<->str conversion at 4300 digits by default; a
    # longer decimal literal must surface as a TOMLParseError, not the
    # bare ValueError that ``int()`` raises. The message forwards the
    # underlying cause rather than presuming it.
    payload = "x = " + "1" * 4301 + "\n"
    with pytest.raises(tomlrt.TOMLParseError, match="invalid integer") as exc_info:
        tomlrt.loads(payload)
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_datetime_conversion_preserves_lexemes_and_truncates_fractions() -> None:
    src = td("""
        lower = 2024-02-29t07:32:00.123456789z
        negative_zero = 2024-02-29 07:32-00:00
        maximum_offset = 2024-02-29T07:32+23:59
        date_only = 2024-02-29 # not followed by a time
        """)
    doc = tomlrt.loads(src)
    assert tomlrt.dumps(doc) == src
    expected = reparses(src)
    assert doc.to_dict() == expected
    assert doc["lower"] == datetime(2024, 2, 29, 7, 32, 0, 123456, tzinfo=UTC)
    assert doc["negative_zero"] == datetime(2024, 2, 29, 7, 32, tzinfo=UTC)


@pytest.mark.parametrize(
    "token",
    [
        "2024-02-29T07:32+00:60",
        "2024-02-29 07:32-23:60",
        "2024-02-29T07:32+24:00",
        "07:32+00:00",
        "07:32.123",
    ],
)
def test_datetime_rejects_non_toml_iso_forms_at_token_start(token: str) -> None:
    with pytest.raises(tomlrt.TOMLParseError) as exc_info:
        tomlrt.loads(f"x = {token}\n")
    assert exc_info.value.offset == 4


def test_invalid_space_separated_datetime_reports_entire_token() -> None:
    with pytest.raises(
        tomlrt.TOMLParseError, match=r"invalid date/datetime '2024-02-29 12:99'"
    ) as exc_info:
        tomlrt.loads("x = 2024-02-29 12:99 # keep the error at the date\n")
    assert exc_info.value.offset == 4


def test_inline_table_dotted_key_conflict_reports_inline_position() -> None:
    # The conflict between `x = 1` and `x.y = 2` lives on line 1 inside
    # the inline table; the error must point there, not at the start of
    # the next line.
    src = "a = { x = 1, x.y = 2 }\n"
    with pytest.raises(tomlrt.TOMLParseError) as exc_info:
        tomlrt.loads(src)
    assert exc_info.value.line == 1
    # The conflicting "x.y" key starts at column 14 (1-based).
    assert exc_info.value.col == 14


def test_parse_error_position_counts_crlf_as_one_line() -> None:
    # Both halves of a CRLF belong to the line they terminate, so the
    # error on the second physical line must report line 2, not line 3.
    with pytest.raises(tomlrt.TOMLParseError) as exc_info:
        tomlrt.loads("a = 1\r\nb = @\r\n")
    err = exc_info.value
    assert (err.line, err.col, err.offset) == (2, 5, 11)


def test_invalid_escape_reports_following_char_by_repr() -> None:
    # A raw carriage return in the message would mangle terminal output.
    with pytest.raises(tomlrt.TOMLParseError) as exc_info:
        tomlrt.loads('a = """foo\\\r\r\nbar"""\n')
    assert str(exc_info.value) == (
        r"invalid escape sequence: backslash followed by '\r' (line 1, column 11)"
    )


@pytest.mark.parametrize(
    ("src", "position"),
    [
        # Error on the very first character: no preceding newline.
        ("@\n", (1, 1, 0)),
        # Error past the last character of a source with no trailing newline.
        ("a =", (1, 4, 3)),
        # Error on a newline character itself: it belongs to the line it ends.
        ('a = "abc\n', (1, 9, 8)),
        # Error at the very end of the source, just after a final newline.
        ("a = 1\n[", (2, 2, 7)),
        # Reported by the validator: the duplicate key, not the cursor.
        ("a = 1\na = 2\n", (2, 1, 6)),
        # An indented offender points at the key, not at the indent.
        ("[t]\nb.c = 1\n  b = 2\n", (3, 3, 14)),
        # A duplicate header points to its start even without a trailing newline.
        ("[a]\n[a]", (2, 1, 4)),
        # Leading blank lines still count.
        ("\n\n@\n", (3, 1, 2)),
        # Columns and offsets count code points, not UTF-8 bytes: each emoji
        # is one column, and offset 9 indexes the source string (bytes: 15).
        ('a = "\U0001f600\U0001f600" @\n', (1, 10, 9)),
        # A lone CR inside a basic string is not a line break.
        ('a=1\r\nb="x\ry"\r\n', (2, 5, 9)),
    ],
)
def test_parse_error_positions(src: str, position: tuple[int, int, int]) -> None:
    with pytest.raises(tomlrt.TOMLParseError) as exc_info:
        tomlrt.loads(src)
    err = exc_info.value
    assert (err.line, err.col, err.offset) == position
    assert str(err).endswith(f"(line {position[0]}, column {position[1]})")


def test_parse_error_is_value_error() -> None:
    # `tomllib.TOMLDecodeError` extends `ValueError`; tomlrt should be
    # catchable the same way for drop-in compatibility.
    with pytest.raises(ValueError, match="expected"):
        tomlrt.loads("a =")


# ---------------------------------------------------------------------------
# Validator rules — pin the user-facing error message text for each rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src", "message"),
    [
        # Header redefinition rules.
        ("[a]\n[a]\n", r"redefinition of table 'a'"),
        ("[a]\n[[a]]\n", r"cannot redefine table 'a' as an array-of-tables"),
        ("[[a]]\n[a]\n", r"cannot redefine array-of-tables 'a' as a normal table"),
        ("[a.b]\n[[a]]\n", r"already used as an implicit table"),
        (
            "[x]\na.b = 1\n[x.a.e]\n[x.a]\n",
            r"cannot define 'x\.a' as a table: already created via dotted keys",
        ),
        (
            "[x.a.e]\n[x]\na.b = 1\n[x.a]\n",
            r"cannot define 'x\.a' as a table: already created via dotted keys",
        ),
        # Header / value-path conflicts.
        ("a = 1\n[a]\n", r"cannot define 'a' as a table: already defined as a value"),
        ("a = 1\n[a.b]\n", r"cannot use 'a' as a table: already defined as a value"),
        # Key/value rules.
        ("x = 1\nx = 2\n", r"duplicate key 'x'"),
        ("[a.b]\n[a]\nb = 1\n", r"key 'a\.b' already defined as a table"),
        (
            "[a.b]\n[a]\nb.c = 1\n",
            r"cannot extend explicitly-defined table 'a\.b' via dotted keys",
        ),
        (
            "[[a.b]]\n[a]\nb.c = 1\n",
            r"cannot extend array-of-tables 'a\.b' via dotted keys",
        ),
        (
            td("""
                [a.b]
                x = 1
                [a]
                b.x = 2
                """),
            r"duplicate key 'a\.b\.x'",
        ),
        (
            td("""
                [[a.b]]
                x = 1
                [a]
                b.x = 2
                """),
            r"duplicate key 'a\.b\.x'",
        ),
        (
            td("""
                [a.b]
                [a.b.x]
                [a]
                b.x = 2
                """),
            r"key 'a\.b\.x' already defined as a table",
        ),
        (
            td("""
                [a.b]
                c = 1
                [a]
                b.c.d = 2
                """),
            r"cannot extend explicitly-defined table 'a\.b' via dotted keys",
        ),
        (
            td("""
                [[a.b]]
                c = 1
                [a]
                b.c.d = 2
                """),
            r"cannot extend array-of-tables 'a\.b' via dotted keys",
        ),
        (
            td("""
                [a.b]
                [a.b.c]
                x = 1
                [a]
                b.c.x = 2
                """),
            r"duplicate key 'a\.b\.c\.x'",
        ),
        (
            td("""
                [a.b]
                [[a.b.c]]
                x = 1
                [a]
                b.c.x = 2
                """),
            r"duplicate key 'a\.b\.c\.x'",
        ),
        (
            td("""
                    [[a.b]]
                    x = 1
                    [[a.b]]
                    y = 2
                    [a]
                    b.x = 3
                    """),
            r"cannot extend array-of-tables 'a\.b' via dotted keys",
        ),
        (
            td("""
                [a.b.c]
                [a]
                b.c.missing.x = 2
                """),
            r"cannot extend explicitly-defined table 'a\.b\.c' via dotted keys",
        ),
        (
            td("""
                [[a.b]]
                [a.b.x]
                [a]
                b.x = 2
                """),
            r"key 'a\.b\.x' already defined as a table",
        ),
        # Datetime / time value errors.
        ("t = 07:32:00x\n", r"invalid time"),
        # Inline-table key conflicts.
        ("t = { x = 1, x = 2 }\n", r"duplicate key 'x' in inline table"),
        ("t = { x = 1, x }\n", r"expected '=' after key, got '}'"),
        (
            "t = { a.b = 1, a = 2 }\n",
            r"key 'a' in inline table conflicts with an existing dotted-key prefix",
        ),
        (
            "t = { a = true }\n[t.a]\n",
            r"cannot use 't' as a table: already defined as a value",
        ),
    ],
)
def test_parse_error_messages(src: str, message: str) -> None:
    with pytest.raises(tomlrt.TOMLParseError, match=message):
        tomlrt.loads(src)


@pytest.mark.parametrize(
    ("value", "key", "scope", "parent"),
    [
        ("{ b = 1 }", "a.b", "", "a"),
        ("{ b.c = 1 }", "a.b.c", "[section]\n", "section.a"),
        ("{ b = { c = 1 } }", "a.b.c", "[[items]]\n", "items.a"),
        ("{ b = {} }", "a.new", "", "a"),
    ],
    ids=["existing-key", "dotted-in-section", "nested-in-aot", "new-key"],
)
def test_inline_table_descendants_are_sealed(
    value: str, key: str, scope: str, parent: str
) -> None:
    first = f"{scope}a = {value}\n"
    with pytest.raises(tomlrt.TOMLParseError) as exc_info:
        tomlrt.loads(f"{first}{key} = 2\n")
    err = exc_info.value
    line = first.count("\n") + 1
    assert (
        str(err) == f"key {parent!r} already defined as a value (line {line}, column 1)"
    )
    assert (err.line, err.col, err.offset) == (line, 1, len(first))


@pytest.mark.parametrize(
    "src",
    [
        td("""
            [[items]]
            a = { b = 1 }
            [[items]]
            a.b = 2
            """),
        td("""
            [[items]]
            [items.settings]
            a = { b.c = 1 }
            [[items]]
            [items.settings]
            a.b = 2
            """),
        td("""
            [[items]]
            a.b = 1
            [[items]]
            a = { b = 2 }
            """),
    ],
)
def test_inline_table_seals_reset_between_aot_entries(src: str) -> None:
    doc = tomlrt.loads(src)
    assert tomlrt.dumps(doc) == src
    assert doc.to_dict() == reparses(src)


@pytest.mark.parametrize(
    "src",
    [
        # An AoT entry's bound keys / sub-headers must not collide with
        # those of a sibling entry: the validator resets per entry.
        "[[h]]\nx = 1\n[[h]]\nx = 2\n",
        "[[h]]\n[h.sub]\n[[h]]\n[h.sub]\n",
        # Nested AoTs reset their sub-tables along with the outer entry.
        ("[[h]]\n[[h.inner]]\n[h.inner.leaf]\n[[h]]\n[[h.inner]]\n[h.inner.leaf]\n"),
    ],
)
def test_aot_scope_resets_between_entries(src: str) -> None:
    tomlrt.loads(src)


def test_moderate_array_nesting_still_parses() -> None:
    payload = "x = " + "[" * 50 + "1" + "]" * 50 + "\n"
    doc = tomlrt.loads(payload)
    assert tomlrt.dumps(doc) == payload


# ---------------------------------------------------------------------------
# Out-of-order tables — iteration order should match tomllib (first-appearance)
# ---------------------------------------------------------------------------


def test_iteration_order_child_section_before_parent() -> None:
    src = td("""
        [a.b]
        x = 1
        [a]
        y = 2
        """)
    doc = tomlrt.loads(src)
    a = doc.table("a")
    assert list(a) == ["b", "y"]


def test_iteration_order_parent_then_child_then_more_direct_keys() -> None:
    # With a single [a] block plus a sub-section after it, direct keys
    # come first because they appear first physically.
    src = td("""
        [a]
        x = 1
        [a.b]
        y = 2
        """)
    doc = tomlrt.loads(src)
    assert list(doc.table("a")) == ["x", "b"]


def test_iteration_order_sibling_interleaved_between_parent_and_child() -> None:
    src = td("""
        [a]
        x = 1
        [b]
        y = 2
        [a.sub]
        z = 3
        """)
    doc = tomlrt.loads(src)
    assert list(doc) == ["a", "b"]
    assert list(doc.table("a")) == ["x", "sub"]


def test_iteration_order_aot_then_sibling_then_more_aot() -> None:
    src = td("""
        [[fruits]]
        name = "apple"
        [[other]]
        n = 1
        [[fruits]]
        name = "banana"
        """)
    doc = tomlrt.loads(src)
    assert list(doc) == ["fruits", "other"]
    fruits = doc.aot("fruits")
    assert [t["name"] for t in fruits] == ["apple", "banana"]
