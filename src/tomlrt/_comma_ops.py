"""Mutate inline-array / inline-table item lists structurally.

The text between two items is one *gap*. Everything up to its first
newline belongs to the item on the left, comment lines below that to the
item on the right, and the last line indents the item on the right. The
comma may be on either item's row, or alone on a row that then belongs to
the item on the left. An edit leaves it where it is.

:mod:`tomlrt._format` is the counterpart that canonicalises an existing
layout without changing structure.
"""

from __future__ import annotations

import re
from functools import cache, partial
from itertools import pairwise
from typing import TYPE_CHECKING, Final, TypeVar

from tomlrt._trivia import (
    emptied_bracket_pad,
    leading_ws,
    newline_at,
    restamp_bracket_pad_for_first,
    split_line,
    strip_trailing_ws,
)
from tomlrt._values import CommaItem

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from tomlrt._values import (
        ArrayValue,
        CommaValue,
        InlineTableEntry,
        InlineTableValue,
    )


_CV_ItemT = TypeVar("_CV_ItemT", bound=CommaItem)

# Everything up to and including a gap's comma, skipping comments.
_RE_THROUGH_COMMA: Final = re.compile(r"(?:[^#,\n]*+(?:#[^\n]*+)?\n)*+[^#,\n]*+,")


def comma_end(text: str) -> int:
    """The offset just past the comma in ``text``, or zero if it has none."""
    m = _RE_THROUGH_COMMA.match(text)
    return m.end() if m is not None else 0


def _with_comment(row: str, comment: str) -> str:
    return row[: comma_end(row)] + comment + split_line(row)[2]


def _comment_suffix(row: str) -> str:
    """A comment and the space before it, without the comma or newline."""
    return row[comma_end(row) :].rstrip("\r\n")


class Gap:
    """One gap, split into the lines that belong to each side of it."""

    __slots__ = ("comma_row", "head", "lower", "tail", "upper")

    def __init__(self, text: str) -> None:
        first = text.find("\n") + 1
        last = text.rfind("\n") + 1
        self.head = text[:first]
        """The left item's row, or empty if both items share one."""
        self.tail = text[last:]
        """The right item's row, up to the item."""
        self.upper = self.comma_row = ""
        """The row of a comma that shares it with neither item, and the lines above."""
        self.lower = text[first:last]
        """Lines directly above the right item."""
        if "," in self.lower and (end := comma_end(self.lower)):
            middle = self.lower
            start = middle.rfind("\n", 0, end) + 1
            stop = middle.find("\n", end) + 1
            self.upper = middle[:start]
            self.comma_row = middle[start:stop]
            self.lower = middle[stop:]

    def join(self) -> str:
        return self.head + self.upper + self.comma_row + self.lower + self.tail

    @property
    def comma_is_left(self) -> bool:
        """Whether the comma is on a row belonging to the left item."""
        return bool(self.comma_row or comma_end(self.head))

    @property
    def above(self) -> str:
        """The lines that belong to the right item."""
        return self.upper + self.lower

    def set_above(
        self, above: str, nl: str = "", indent: Callable[[], str] = str
    ) -> None:
        if above:
            self._break_row(nl, indent)
            self.tail = self.tail or indent()
        if not above.startswith(self.upper):
            self.upper = ""
        self.lower = above[len(self.upper) :]

    def set_comment(
        self, comment: str, nl: str = "", indent: Callable[[], str] = str
    ) -> None:
        """Replace the first EOL comment, if only with nothing."""
        if comment:
            self._break_row(nl, indent)
        if "#" in self.comma_row and "#" not in self.head:
            self.comma_row = _with_comment(self.comma_row, comment)
        elif comment or "#" in self.head:
            self.head = _with_comment(self.head, comment)

    @property
    def comment_rows(self) -> tuple[str, str]:
        """The left item's first and second commented rows, empty if absent."""
        head = self.head if "#" in self.head else ""
        comma = self.comma_row if "#" in self.comma_row else ""
        return (head, comma) if head else (comma, "")

    def set_comment_rows(
        self,
        rows: tuple[str, str],
        nl: str,
        indent: Callable[[], str] = str,
        *,
        reordering: bool = False,
    ) -> None:
        """Keep both rows of a surviving item. A reorder keeps positional layout."""
        first, second = rows
        if second:
            self._break_row(nl, indent)
            if reordering:
                first = _comment_suffix(first) + split_line(self.head)[2]
                if self.comma_row:
                    second = _with_comment(self.comma_row, _comment_suffix(second))
            self.set_left_rows(first, second)
            return
        if "#" in self.head and "#" in self.comma_row:
            self.comma_row = _with_comment(self.comma_row, "")
        self.set_comment(_comment_suffix(first), nl, indent)

    def set_left_rows(self, head: str, comma_row: str) -> None:
        """Take the left item's rows, keeping the next item in its column."""
        self.head, self.comma_row = head, comma_row
        self.tail = self.tail.replace(",", " ")

    def _break_row(self, nl: str, indent: Callable[[], str]) -> None:
        """Give the right item a row of its own."""
        if not self.head:
            self.head = strip_trailing_ws(self.tail[: comma_end(self.tail)]) + nl
            self.tail = indent()


def get_gap(cv: CommaValue[_CV_ItemT], i: int) -> Gap:
    """The gap before item ``i``, or before the closing bracket."""
    return Gap(cv.gap_before(i))


def set_gap(cv: CommaValue[_CV_ItemT], i: int, gap: Gap) -> None:
    if i:
        cv.items[i - 1].gap = gap.join()
    else:
        cv.opening = gap.join()


# ---------------------------------------------------------------------------
# Style detection
# ---------------------------------------------------------------------------


def _value_newline(value: CommaValue[_CV_ItemT]) -> str:
    """Return the newline a multi-line ``value`` first breaks a row with."""
    gap = next(gap for gap in _gaps(value) if "\n" in gap)
    return newline_at(gap, gap.index("\n"))


def _gaps(value: CommaValue[_CV_ItemT]) -> Iterator[str]:
    yield value.opening
    for item in value.items:
        yield item.gap


def _value_indent(value: CommaValue[_CV_ItemT]) -> str:
    """Return the row indent sampled from ``value`` (4 spaces if none).

    The first indented row wins, even below rows at column zero, as when a
    comment sits hard against the bracket. Only a value whose rows are all
    flush left means column zero.
    """
    opens_row = False
    for gap in _gaps(value):
        for row in gap.split("\n")[1:]:
            opens_row = True
            if ws := leading_ws(row):
                return ws
    return "" if opens_row else "    "


def separator(value: CommaValue[_CV_ItemT]) -> str:
    """The comment-free gap that ``value`` puts between two items."""
    several = len(value.items) > 1
    if not value.is_multiline():
        text = value.items[0].gap if several else ", "
        return text[comma_end(text) - 1 :]
    nl = _value_newline(value)
    comma = "," + nl
    if value.items:
        gap = get_gap(value, 1)
        if gap.head and comma_end(gap.tail):
            return nl + gap.tail
        if gap.comma_row:
            comma = nl + _with_comment(gap.comma_row, "")
        if several and gap.head:
            return comma + gap.tail
    return comma + _value_indent(value)


# ---------------------------------------------------------------------------
# Insert / remove / reorder
# ---------------------------------------------------------------------------


def _separate(before: Gap, after: Gap, nl: str, indent: Callable[[], str]) -> None:
    """Fit a new item between the separator ``before`` and the old gap ``after``.

    The item on the left keeps its comment, and its own rows if the two gaps
    have the same shape.
    """
    if bool(before.head) == bool(after.head) and (
        before.comma_is_left == after.comma_is_left
    ):
        before.head, after.head = after.head, before.head
        before.comma_row, after.comma_row = after.comma_row, before.comma_row
    else:
        before.set_comment_rows(after.comment_rows, nl, indent)
        after.set_comment_rows(("", ""), nl)


def splice_in(
    cv: CommaValue[_CV_ItemT], new_item: _CV_ItemT, sep: str, nl: str
) -> None:
    """Append ``new_item``, after ``sep``."""
    items = cv.items
    if not items:
        opening, closing = restamp_bracket_pad_for_first(cv.opening)
        if cv._single_line_pad and not opening and not closing:  # noqa: SLF001
            opening = closing = cv._single_line_pad  # noqa: SLF001
        new_item.gap = "," + closing if cv.is_multiline() else closing
        cv.opening = opening
        items.append(new_item)
        return
    indent = partial(_value_indent, cv)
    closing_gap = get_gap(cv, len(items))
    gap = Gap(sep)
    _separate(gap, closing_gap, nl, indent)
    if "#" in closing_gap.above:
        # A comment above the closing bracket belongs above the appended item.
        if gap.comma_row:
            gap.upper = closing_gap.upper
        gap.set_above(closing_gap.above, nl, indent)
        closing_gap.set_above("")
    items[-1].gap = gap.join()
    new_item.gap = closing_gap.join()
    items.append(new_item)


def splice_insert(
    cv: CommaValue[_CV_ItemT], new_items: Sequence[_CV_ItemT], index: int, nl: str
) -> None:
    """Insert a non-empty run ahead of an existing item."""
    if len(new_items) > 1:
        # The first insertion can change the sampled separator.
        splice_insert(cv, new_items[:1], index, nl)
        index += 1
        new_items = new_items[1:]
    sep = separator(cv)
    indent = partial(_value_indent, cv)
    for item in new_items:
        item.gap = sep
    gap = Gap(sep)
    displaced = get_gap(cv, index)
    if index:
        _separate(gap, displaced, nl, indent)
        new_items[-1].gap = displaced.join()
        set_gap(cv, index, gap)
    else:
        if "#" in displaced.above:
            gap.set_above(displaced.above, nl, indent)
            displaced.set_above("")
        new_items[-1].gap = gap.join()
        set_gap(cv, 0, displaced)
    cv.items[index:index] = new_items


def _close_up(left: Gap, right: Gap, *, closing: bool, nl: str) -> Gap:
    """Join the gaps either side of a removed run.

    The item on the left keeps its rows, and the one on the right its own.
    """
    if not (closing or right.head):
        # The next item takes the removed one's place on its row.
        left.set_above("")
        return left
    if left.comma_is_left and (
        right.comma_is_left or (not closing and "," in right.tail)
    ):
        above = right.above
        right.set_left_rows(left.head, left.comma_row)
        right.upper, right.lower = "", above
    else:
        right.head = _with_comment(right.head, "")
        right.comma_row = _with_comment(right.comma_row, "")
        right.set_comment_rows(left.comment_rows, nl)
    return right


def _join_gap(cv: CommaValue[_CV_ItemT], start: int, stop: int, nl: str) -> None:
    """Repair one boundary while both neighbours are still in place."""
    left, right = get_gap(cv, start), get_gap(cv, stop)
    if start:
        left = _close_up(left, right, closing=stop == len(cv.items), nl=nl)
    elif stop < len(cv.items):
        left.set_above(right.above, nl, partial(_value_indent, cv))
    else:
        closing = (
            split_line(right.head)[2]
            + right.above
            + right.tail[comma_end(right.tail) :]
        )
        cv.opening = emptied_bracket_pad(cv.opening, closing)
        return
    set_gap(cv, start, left)


def splice_out(cv: ArrayValue, selection: slice, nl: str) -> None:
    """Remove a non-empty, ascending array slice."""
    indices = range(len(cv.items))[selection]
    if indices.step == 1:
        _join_gap(cv, indices.start, indices.stop, nl)
    else:
        for i in indices:
            _join_gap(cv, i, i + 1, nl)
    del cv.items[selection]
    cv.items_removed()


def splice_out_entries(cv: InlineTableValue, indices: list[int], nl: str) -> None:
    """Remove sorted entries, retaining intervening siblings in a single splice."""
    retained: list[InlineTableEntry] = []
    start = indices[0]
    for left, right in pairwise(indices):
        if right != left + 1:
            _join_gap(cv, start, left + 1, nl)
            retained.extend(cv.items[left + 1 : right])
            start = right
    stop = indices[-1] + 1
    _join_gap(cv, start, stop, nl)
    cv.items[indices[0] : stop] = retained
    cv.items_removed()


def reorder_owned(
    cv: CommaValue[_CV_ItemT],
    owned_positions: Sequence[int],
    new_owned: Sequence[_CV_ItemT],
    nl: str,
) -> None:
    """Reorder selected items, which take their comments; all else stays put."""
    items = cv.items
    gaps: dict[int, Gap] = {}

    def gap_at(i: int) -> Gap:
        """Both neighbours may need to edit the same gap."""
        if i not in gaps:
            gaps[i] = get_gap(cv, i)
        return gaps[i]

    # Raw gaps stay at their positions. Only comments follow the moving items.
    comments: dict[_CV_ItemT, tuple[str, str]] = {}
    aboves: dict[_CV_ItemT, str] = {}
    moves: list[tuple[int, _CV_ItemT, str]] = []
    for pos, incoming in zip(owned_positions, new_owned, strict=True):
        item = items[pos]
        if item is incoming:
            continue
        moves.append((pos, incoming, item.gap))
        if "#" in item.gap and any(rows := gap_at(pos + 1).comment_rows):
            comments[item] = rows
        if "#" in cv.gap_before(pos) and "#" in (above := gap_at(pos).above):
            aboves[item] = above

    if comments or aboves:
        indent = cache(partial(_value_indent, cv))
        for pos, item, _ in moves:
            if items[pos] in comments or item in comments:
                rows = comments.get(item, ("", ""))
                gap_at(pos + 1).set_comment_rows(rows, nl, indent, reordering=True)
            if items[pos] in aboves:
                gap_at(pos).set_above(aboves.get(item, ""), nl, indent)
            elif item in aboves:
                gap = gap_at(pos)
                gap.set_above(gap.above + aboves[item], nl, indent)

    for pos, item, text in moves:
        items[pos] = item
        item.gap = text
    for i, gap in gaps.items():
        set_gap(cv, i, gap)


def project_layout(
    source: CommaValue[_CV_ItemT],
    cv: CommaValue[_CV_ItemT],
    indices: list[int],
    nl: str,
) -> None:
    """Join copied items across skipped runs, dropping bracket-owned comments."""
    indent = partial(_value_indent, source)
    opening = get_gap(source, 0)
    opening.set_comment("")
    opening.set_above(get_gap(source, indices[0]).above, nl, indent)
    set_gap(cv, 0, opening)
    end = len(source.items)
    for pos, (left, right) in enumerate(pairwise((*indices, end)), 1):
        gap = get_gap(source, right)
        if right != left + 1:
            kept = get_gap(source, left + 1)
            gap = _close_up(kept, gap, closing=right == end, nl=nl)
        if right == end:
            gap.set_above("")
        set_gap(cv, pos, gap)


__all__ = [
    "Gap",
    "get_gap",
    "project_layout",
    "reorder_owned",
    "separator",
    "set_gap",
    "splice_in",
    "splice_insert",
    "splice_out",
    "splice_out_entries",
]
