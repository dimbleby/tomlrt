"""Canonicalise Container / Array layout without losing comments.

Pure and idempotent. Shape-preserving: single-line inline values stay
single-line, multi-line stay multi-line.

Canonical layout:

KV slot
    ``pre_eq=" "``, ``post_eq=" "``, ``key_seps="."``, no column-indent
    whitespace, configurable EOL spacing before comments.

Section / AoT-entry header
    ``inner_pre=""``, ``inner_post=""``, otherwise as for KV.

Sibling spacing (within the subtree being formatted)
    0 blank lines between body KVs of the same container; 1 blank line
    between sibling sections / AoT entries, or between body and the
    next section.

Inline arrays / inline tables
    Single-line: ``[a, b, c]`` / ``{ a = 1, b = 2 }``. Multi-line: one
    item per line, with configurable indentation and a configurable
    final comma.

Orphan comment blocks and EOL / leading-attached comments are preserved
in place. Blank-line runs collapse to one; comment text is rewritten to
``# body`` form when ``normalize_comments`` is enabled.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import TYPE_CHECKING

from tomlrt._comma_ops import Gap
from tomlrt._errors import TOMLError
from tomlrt._scalar import _STRING_ESCAPES
from tomlrt._slots import KVSlot, StructuralHeaderSlot, ensure_terminator
from tomlrt._trivia import (
    leading_ws,
    retarget_newlines,
    separator_end,
    split_line,
    split_lines,
    strip_trailing_ws,
)
from tomlrt._values import (
    InlineTableEntry,
    ScalarValue,
    value_has_any_comment,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from tomlrt._slots import Slot
    from tomlrt._values import (
        ArrayValue,
        InlineTableValue,
        Value,
    )


class QuoteStyle(Enum):
    """Preferred string and quoted-key spelling for ``format()``."""

    PRESERVE = "preserve"
    DOUBLE = "double"
    SINGLE = "single"


_PHYSICAL_NEWLINES = re.compile(r"\r\n|\n")
_LINE_CONTINUATION = re.compile(
    r"""
    (?<!\\)      # start of a backslash run
    (?:\\\\)*    # any number of escaped pairs
    \\           # one unescaped backslash
    [ \t]*       # optional trailing whitespace
    (?:\r\n|\n)  # physical newline
    """,
    re.VERBOSE,
)
_BASIC_ESCAPES = re.compile(r'["\\\x00-\x08\x0a-\x1f\x7f]')
_ML_BASIC_ESCAPES = re.compile(
    r"""
    "{3,}                              # three quotes would close the string
    | \\                               # backslash
    | [\x00-\x08\x0b\x0c\x0e-\x1f\x7f] # controls except tab and newlines
    | \r(?!\n)                         # CR outside a CRLF newline
    """,
    re.VERBOSE,
)
_LITERAL_DISALLOWED = re.compile(r"['\x00-\x08\x0a-\x1f\x7f]")
_ML_LITERAL_DISALLOWED = re.compile(
    r"""
    '{3}                               # three quotes would close the string
    | [\x00-\x08\x0b\x0c\x0e-\x1f\x7f] # controls except tab and newlines
    | \r(?!\n)                         # CR outside a CRLF newline
    """,
    re.VERBOSE,
)


def _validate_non_negative(value: int, name: str) -> None:
    if value < 0:
        msg = f"{name} must be non-negative"
        raise ValueError(msg)


def _prepare_indent(indent: int) -> str:
    """Validate and prepare indentation before a multiline edit starts."""
    _validate_non_negative(indent, "indent")
    return " " * indent


class FormatOptions:
    """Canonical formatting options shared by all ``format()`` methods.

    ``normalize_comments`` rewrites comment text to canonical ``# body`` form
    and strips trailing whitespace. Layout around comments is canonicalised
    regardless.

    ``indent`` is the number of spaces added at each nested multiline array
    or inline-table level.

    ``eol_comment_spaces`` is the number of spaces inserted before supported
    end-of-line comments.

    ``multiline_trailing_comma`` controls whether the final item in a multiline
    array or inline table has a comma.

    ``quote_style`` prefers single or double quotes for strings and quoted
    keys when neither form requires more escapes. `QuoteStyle.PRESERVE`
    leaves the original spelling unchanged.
    """

    __slots__ = (
        "eol_comment_spaces",
        "indent",
        "multiline_trailing_comma",
        "normalize_comments",
        "quote_style",
    )

    def __init__(
        self,
        *,
        normalize_comments: bool = True,
        indent: int = 2,
        eol_comment_spaces: int = 1,
        multiline_trailing_comma: bool = True,
        quote_style: QuoteStyle = QuoteStyle.PRESERVE,
    ) -> None:
        _validate_non_negative(indent, "indent")
        _validate_non_negative(eol_comment_spaces, "eol_comment_spaces")
        self.normalize_comments = normalize_comments
        self.indent = indent
        self.eol_comment_spaces = eol_comment_spaces
        self.multiline_trailing_comma = multiline_trailing_comma
        self.quote_style = quote_style


_DEFAULT_FORMAT_OPTIONS = FormatOptions()

#: Options for a pure shape change (`set_comma_value_multiline`), which
#: re-lays a value's own rows but is not a request to reformat its text,
#: so comment lexemes are left as the author wrote them.
_SHAPE_ONLY_OPTIONS = FormatOptions(normalize_comments=False)


def _resolve_format_options(
    *,
    options: FormatOptions | None,
) -> FormatOptions:
    """Use the default formatting options when none are supplied."""
    if options is None:
        return _DEFAULT_FORMAT_OPTIONS
    return options


# ---------------------------------------------------------------------------
# Comment text + line cleanup
# ---------------------------------------------------------------------------


def _canon_comment_text(text: str) -> str:
    """Rewrite a comment lexeme to canonical ``# body`` / ``#`` form."""
    assert text.startswith("#"), text
    body = text[1:].rstrip().lstrip(" \t")
    return "# " + body if body else "#"


def _canon_trivia_text(t: str, *, comments: bool, comment_indent: str = "") -> str:
    """Return ``t`` with its lines normalised.

    Strips trailing whitespace, collapses runs of blank lines, and restamps
    comments with ``comment_indent``. Comment text is rewritten via
    :func:`_canon_comment_text` when ``comments`` is true; newline
    retargeting is left to the caller.
    """
    out: list[str] = []
    previous_line_blank = False
    for line in split_lines(t):
        pre, comment, term = split_line(line)
        if comment:
            out.append(comment_indent)
            out.append(_canon_comment_text(comment) if comments else comment)
            out.append(term)
        elif not previous_line_blank:
            out.append(pre.strip(" \t") + term)
        previous_line_blank = not comment
    return "".join(out)


# ---------------------------------------------------------------------------
# Leading trivia of slots
# ---------------------------------------------------------------------------


def _canon_leading(
    slot: Slot,
    *,
    nl: str,
    target_blanks: int | None,
    options: FormatOptions,
    max_preserved_blanks: int | None = None,
) -> None:
    """Rewrite ``slot.leading`` to canonical form.

    Splits into head blanks, middle comment/orphan block, and trailing
    column indent; keeps the middle (with newline/comment cleanup),
    drops the indent, and applies ``target_blanks`` to the head.

    ``target_blanks=None`` preserves preamble/subtree-boundary blanks,
    capped by ``max_preserved_blanks``. When ``middle`` is non-empty,
    clamp the authored head gap to 0/1 but never below the canonical
    target, so comment-block separation intent survives without
    suppressing structural-header spacing.
    """
    leading = slot.leading
    cut = separator_end(leading)
    head_count = leading.count("\n", 0, cut)
    middle = strip_trailing_ws(leading[cut:])

    if middle:
        middle = _canon_trivia_text(
            retarget_newlines(middle, nl), comments=options.normalize_comments
        )

    if target_blanks is None:
        n_blanks = head_count
        if max_preserved_blanks is not None:
            n_blanks = min(n_blanks, max_preserved_blanks)
    elif middle:
        n_blanks = max(target_blanks, min(head_count, 1))
    else:
        n_blanks = target_blanks
    slot.leading = nl * n_blanks + middle


# ---------------------------------------------------------------------------
# EOL
# ---------------------------------------------------------------------------


def _canon_eol(eol: str, *, nl: str, options: FormatOptions) -> str:
    """Normalise an EOL run: retarget, canonicalise, respace."""
    eol = retarget_newlines(eol, nl)
    if "#" not in eol:
        return eol.lstrip(" \t")
    _pre, comment, term = split_line(eol)
    if options.normalize_comments:
        comment = _canon_comment_text(comment)
    return f"{' ' * options.eol_comment_spaces}{comment}{term}"


# ---------------------------------------------------------------------------
# Key parts
# ---------------------------------------------------------------------------


def _literal_eligible(value: str, *, multiline: bool) -> bool:
    pattern = _ML_LITERAL_DISALLOWED if multiline else _LITERAL_DISALLOWED
    return pattern.search(value) is None


def _escape_basic_match(match: re.Match[str]) -> str:
    text = match.group()
    if text.startswith('"""'):
        # Break runs of three before they can close the multiline string.
        return '""\\"' * (len(text) // 3) + '"' * (len(text) % 3)
    return text.translate(_STRING_ESCAPES)


def _basic_body(value: str, *, multiline: bool) -> str:
    pattern = _ML_BASIC_ESCAPES if multiline else _BASIC_ESCAPES
    return pattern.sub(_escape_basic_match, value)


def _quote_lexeme(lexeme: str, value: str, *, style: QuoteStyle) -> str:
    """Change quote style without changing the value or physical newlines."""
    multiline = lexeme.startswith(lexeme[0] * 3)
    if multiline and lexeme[0] == '"' and _LINE_CONTINUATION.search(lexeme):
        return lexeme
    can_be_literal = _literal_eligible(value, multiline=multiline)
    basic_body = _basic_body(value, multiline=multiline)
    # Use the preferred style only when neither form requires escapes.
    use_literal = can_be_literal and (basic_body != value or style is QuoteStyle.SINGLE)
    quote = "'" if use_literal else '"'
    if lexeme[0] == quote:
        return lexeme
    delim = quote * (3 if multiline else 1)
    opening_newline = ""
    if multiline:
        if lexeme.startswith("\r\n", 3):
            opening_newline = "\r\n"
        elif lexeme.startswith("\n", 3):
            opening_newline = "\n"
    candidate = delim + opening_newline + (value if use_literal else basic_body) + delim
    # An escaped newline or a line continuation must not change physical rows.
    if multiline and (
        _PHYSICAL_NEWLINES.findall(candidate) != _PHYSICAL_NEWLINES.findall(lexeme)
    ):
        return lexeme
    return candidate


def _canon_key_parts(
    node: KVSlot | InlineTableEntry | StructuralHeaderSlot, *, options: FormatOptions
) -> None:
    if options.quote_style is QuoteStyle.PRESERVE:
        return
    node.key_parts = tuple(
        _quote_lexeme(part, name, style=options.quote_style)
        if part.startswith(("'", '"'))
        else part
        for part, name in zip(node.key_parts, node.key_path, strict=True)
    )


def _canon_key_equals(
    node: KVSlot | InlineTableEntry, *, options: FormatOptions
) -> None:
    """Canonicalise the key / ``=`` body of a KV slot or inline-table entry."""
    _canon_key_parts(node, options=options)
    node.pre_eq = " "
    node.post_eq = " "
    node.key_seps = (".",) * (len(node.key_parts) - 1)


# ---------------------------------------------------------------------------
# Slots — KV / Header
# ---------------------------------------------------------------------------


def _canon_slot(
    slot: Slot,
    *,
    nl: str,
    target_blanks: int | None,
    options: FormatOptions,
    max_preserved_blanks: int | None = None,
) -> None:
    """Canonicalise one slot: its body, then its leading trivia.

    Leading comes last so the caller's blank-line policy
    (``target_blanks`` / ``max_preserved_blanks``) has the final say.
    """
    if isinstance(slot, KVSlot):
        _canon_key_equals(slot, options=options)
        slot.value = _canon_value(slot.value, nl=nl, options=options)
    else:
        assert isinstance(slot, StructuralHeaderSlot), "unknown slot type"
        _canon_key_parts(slot, options=options)
        slot.inner_pre = ""
        slot.inner_post = ""
        slot.key_seps = (".",) * (len(slot.key_parts) - 1)
    slot.eol = _canon_eol(slot.eol, nl=nl, options=options)
    _canon_leading(
        slot,
        nl=nl,
        target_blanks=target_blanks,
        options=options,
        max_preserved_blanks=max_preserved_blanks,
    )


# ---------------------------------------------------------------------------
# Inline values
# ---------------------------------------------------------------------------


def _canon_value(
    v: Value,
    *,
    nl: str,
    options: FormatOptions,
    indent: str | Callable[[], str] = "",
) -> Value:
    """Canonicalise a value, resolving the enclosing row only for multiline layout."""
    if isinstance(v, ScalarValue):
        if options.quote_style is not QuoteStyle.PRESERVE and isinstance(v.value, str):
            lexeme = _quote_lexeme(v.lexeme, v.value, style=options.quote_style)
            return v if lexeme == v.lexeme else ScalarValue(lexeme, v.value)
        return v

    if v.is_multiline():
        outer = indent if isinstance(indent, str) else indent()
        indent = outer + (" " * options.indent)
        _canon_multiline_shape(
            v,
            nl=nl,
            options=options,
            item_indent=indent,
            outer_indent=outer,
        )
    else:
        _layout_without_comments(v)

    for it in v.items:
        if isinstance(it, InlineTableEntry):
            _canon_key_equals(it, options=options)
        it.value = _canon_value(it.value, nl=nl, options=options, indent=indent)
    return v


def _canon_multiline_shape(
    v: ArrayValue | InlineTableValue,
    *,
    nl: str,
    options: FormatOptions,
    item_indent: str,
    outer_indent: str,
) -> None:
    """Apply multi-line canonical shape to ``v``, leaving nested values alone."""
    items = v.items
    if not v.has_own_comment():
        _layout_without_comments(
            v,
            item_pad=nl + item_indent,
            closing_pad=nl + outer_indent,
            trailing_comma=options.multiline_trailing_comma,
        )
        return
    count = len(items)
    opening = Gap(v.opening)
    pre, comment, _term = split_line(opening.head)
    v.opening = _canon_gap(
        opening,
        pre + _canon_comment(comment, options) if comment else "",
        nl=nl,
        options=options,
        comment_indent=item_indent,
        indent=item_indent if items else outer_indent,
    )
    for k, item in enumerate(items, 1):
        gap = Gap(item.gap)
        row = "," if k < count or options.multiline_trailing_comma else ""
        if comment := gap.take_comment(nl).lstrip():
            row += " " * options.eol_comment_spaces + _canon_comment(comment, options)
        item.gap = _canon_gap(
            gap,
            row,
            nl=nl,
            options=options,
            comment_indent=item_indent,
            indent=item_indent if k < count else outer_indent,
        )


def _canon_gap(
    gap: Gap,
    row: str,
    *,
    nl: str,
    options: FormatOptions,
    comment_indent: str,
    indent: str,
) -> str:
    """Follow ``row`` with the gap's comment lines, if any, and an indent."""
    above = ""
    if "#" in gap.above:
        above = _canon_trivia_text(
            retarget_newlines(gap.above, nl),
            comments=options.normalize_comments,
            comment_indent=comment_indent,
        )
    return row + nl + above + indent


def _canon_comment(comment: str, options: FormatOptions) -> str:
    return _canon_comment_text(comment) if options.normalize_comments else comment


def _layout_without_comments(
    v: ArrayValue | InlineTableValue,
    *,
    item_pad: str | None = None,
    closing_pad: str = "",
    trailing_comma: bool = False,
) -> None:
    """Lay out one item per row when given row pads, otherwise use one line."""
    n = len(v.items)
    if item_pad is None:
        v.opening = closing_pad = v._single_line_pad if n else ""  # noqa: SLF001
        item_pad = " "
    else:
        v.opening = item_pad if n else closing_pad
    for item in v.items:
        item.gap = "," + item_pad
    if n:
        v.items[-1].gap = ("," if trailing_comma else "") + closing_pad


def set_comma_value_multiline(
    value: ArrayValue | InlineTableValue,
    *,
    multiline: bool,
    nl: str,
    indent: str,
    host: KVSlot | None,
) -> None:
    """Switch a comma-value between flush single-line and multi-line form.

    Only ``value``'s own rows are re-laid: the items' text, nested values
    and comment lexemes are left verbatim, since this is a shape change
    and not a `format` request.

    Collapsing raises `TOMLError` when a comment would be orphaned. The
    single-line bracket pad is driven by ``value._single_line_pad``,
    so arrays collapse tight (``[1, 2]``)
    while inline tables keep their pad (``{ a = 1 }``).

    ``host`` places the closing bracket -- see `_value_row_in_slot`.
    """
    if multiline:
        _canon_multiline_shape(
            value,
            nl=nl,
            options=_SHAPE_ONLY_OPTIONS,
            item_indent=indent,
            outer_indent=_value_row_in_slot(host, value),
        )
    else:
        if value_has_any_comment(value):
            msg = (
                "cannot collapse to single line: EOL or leading comments would be lost"
            )
            raise TOMLError(msg)
        _layout_without_comments(value)
    # The explicit single<->multi toggle is the one operation that can flip
    # shape without removing an item; drop the memo so it recomputes.
    value.reset_multiline_cache()


def _scan_rows(
    v: Value, target: ArrayValue | InlineTableValue, row: str
) -> tuple[str, bool]:
    """Keep the last fragment containing a row break before ``target``.

    Openings, scalar lexemes and complete gaps are separated by nonblank
    characters, so a row's leading whitespace cannot span two fragments.
    """
    if v is target:
        return row, True
    if isinstance(v, ScalarValue):
        return (v.lexeme if "\n" in v.lexeme else row), False
    if "\n" in v.opening:
        row = v.opening
    for it in v.items:
        row, found = _scan_rows(it.value, target, row)
        if found:
            return row, True
        if "\n" in it.gap:
            row = it.gap
    return row, False


def _value_row_in_slot(
    slot: KVSlot | None, value: ArrayValue | InlineTableValue
) -> str:
    """Align the closing bracket with the opening row, or column zero if detached."""
    if slot is None:
        return ""
    row, found = _scan_rows(slot.value, value, slot.leading)
    assert found, "internal: value is not under its host slot"
    return leading_ws(row.rpartition("\n")[2])


def format_inline_root(
    value: ArrayValue | InlineTableValue,
    *,
    nl: str,
    options: FormatOptions,
    host: KVSlot | None,
) -> None:
    """Resolve the enclosing row at most once across multiline descendants."""
    indent: str | None = None

    def resolve() -> str:
        nonlocal indent
        if indent is None:
            indent = _value_row_in_slot(host, value)
        return indent

    _canon_value(value, nl=nl, options=options, indent=resolve)


# ---------------------------------------------------------------------------
# Slot-run canonicalisation
# ---------------------------------------------------------------------------


def format_slots(
    slots: Iterable[Slot],
    *,
    nl: str,
    options: FormatOptions,
    owns_adjacent_gaps: bool,
    head_blank_cap: int | None,
) -> None:
    """Canonicalise one run of physical slots and the values they hold.

    The caller selects the run and says whether it owns the gaps within
    it: a scope whose slots are spelled inside some other block only
    borrows the lines they sit on, so their separators stay as authored.
    Where the run does own them, a structural header takes one blank
    line and anything else none -- and only between slots that are
    physically adjacent, since a gap spanning a foreign slot belongs to
    whoever owns that.

    ``head_blank_cap`` bounds the blanks the first slot keeps; ``None``
    preserves them, as a nested run's opening boundary is its parent's.
    """
    prev: Slot | None = None
    for slot in slots:
        target: int | None = None
        if owns_adjacent_gaps and prev is not None and slot._prev is prev:  # noqa: SLF001
            target = 1 if isinstance(slot, StructuralHeaderSlot) else 0
        _canon_slot(
            slot,
            nl=nl,
            target_blanks=target,
            options=options,
            max_preserved_blanks=head_blank_cap if prev is None else None,
        )
        # Only the actual document tail may retain no final newline.
        if slot._next is not None:  # noqa: SLF001
            ensure_terminator(slot, nl)
        prev = slot


def format_document_trailing(
    trailing: str,
    *,
    nl: str,
    options: FormatOptions,
) -> str:
    """Canonicalise the trailing trivia of a :class:`Document`.

    Retargets newlines and applies the same blank-line / comment
    cleanup as :func:`_canon_trivia_text`. The preamble/epilogue split
    is unaffected.
    """
    return _canon_trivia_text(
        retarget_newlines(trailing, nl), comments=options.normalize_comments
    )


__all__ = [
    "FormatOptions",
    "QuoteStyle",
    "_prepare_indent",
    "_resolve_format_options",
    "format_document_trailing",
    "format_inline_root",
    "format_slots",
    "set_comma_value_multiline",
]
