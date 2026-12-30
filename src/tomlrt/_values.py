"""Represent byte-exact inline TOML values.

Values are pure data with no slot-stream awareness. Scalars carry their
source ``lexeme``; arrays and inline tables carry every separator,
comment, and whitespace run needed for exact re-emission.

Records use explicit slotted constructors rather than generating methods
at import time. Fieldless leaves inherit their storage and constructors.
"""

from __future__ import annotations

import bisect
import operator
import re
import sys
from datetime import date, datetime, time
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar

if sys.version_info >= (3, 12):
    from typing import override  # pragma: no cover -- Python >= 3.12
else:  # pragma: no cover -- backport for Python < 3.12
    from typing_extensions import override

from tomlrt._trivia import retarget_newlines

if TYPE_CHECKING:
    from typing import Self


Scalar = bool | int | float | str | datetime | date | time


class ScalarValue:
    """A TOML scalar value together with its verbatim source ``lexeme``.

    Every scalar re-emits verbatim from the ``lexeme`` it was parsed
    from -- quotes, radix prefix, digit separators, and case all
    included.

    Never written in place: a mutation gives the owner a fresh node, so
    copies share this one, and the ``value`` its user supplied.
    """

    __slots__ = ("lexeme", "value")

    def __init__(self, lexeme: str, value: Scalar) -> None:
        self.lexeme = lexeme
        self.value = value

    def render_into(self, out: list[str]) -> None:
        out.append(self.lexeme)

    def clone(self) -> Self:
        """The node itself, being immutable."""
        return self


# ---------------------------------------------------------------------------
# Dotted keys
# ---------------------------------------------------------------------------


def respell_key_prefix(
    parts: tuple[str, ...],
    seps: tuple[str, ...],
    path: tuple[str, ...],
    drop: int,
    prefix: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Replace a prefix, preserving the spelling of its unchanged suffix."""
    shared = 0
    while (
        shared < min(drop, len(prefix))
        and path[drop - shared - 1] == prefix[-shared - 1]
    ):
        shared += 1
    if shared:
        drop -= shared
        prefix = prefix[:-shared]
    if not drop and not prefix:
        return parts, seps, path
    tail = parts[drop:]
    head = make_keyparts(prefix)
    joins = len(head) - 1 + bool(head and tail)
    return head + tail, (".",) * max(joins, 0) + seps[drop:], prefix + path[drop:]


_KEY_ESCAPES: dict[int, str] = {0x22: '\\"', 0x5C: "\\\\"}
for _c in (*range(0x20), 0x7F):
    _KEY_ESCAPES[_c] = f"\\u{_c:04X}"
del _c


def quote_basic_key(s: str) -> str:
    """Encode ``s`` as a basic-quoted TOML key (escaping where required)."""
    return f'"{str.translate(s, _KEY_ESCAPES)}"'


_RE_BARE_KEY_FULL = re.compile(r"\A[A-Za-z0-9_\-]+\Z")


def make_keyparts(path: tuple[str, ...]) -> tuple[str, ...]:
    """Spell a path, sharing it when every component is its own spelling."""
    parts: list[str] = []
    shared = True
    for name in path:
        if not _RE_BARE_KEY_FULL.match(name):
            parts.append(quote_basic_key(name))
            shared = False
        elif type(name) is str:
            parts.append(name)
        else:
            # A subclass, such as an enum, may format as something else.
            parts.append(str.__str__(name))
            shared = False
    return path if shared else tuple(parts)


def render_dotted(parts: tuple[str, ...], seps: tuple[str, ...]) -> str:
    """Join verbatim key components and separators."""
    if len(parts) == 1:
        return parts[0]
    out = [""] * (len(parts) + len(seps))
    out[::2] = parts
    out[1::2] = seps
    return "".join(out)


# ---------------------------------------------------------------------------
# Comma-separated values (inline arrays + inline tables)
# ---------------------------------------------------------------------------


class CommaItem:
    """One payload and the verbatim text up to the next item or bracket.

    That gap holds the comma, if any, wherever its author put it. See
    :mod:`tomlrt._comma_ops` for which side owns each part of a gap.
    """

    __slots__ = ("gap", "value")

    def __init__(self, value: Value, gap: str = "") -> None:
        self.value = value
        self.gap = gap

    def clone(self) -> Self:
        """An independent copy of the item and its payload."""
        return type(self)(self.value.clone(), self.gap)

    def render_into(self, out: list[str]) -> None:
        self.value.render_into(out)
        out.append(self.gap)


class ArrayItem(CommaItem):
    """Represent one bare-value slot inside an inline array."""

    __slots__ = ()


class InlineTableEntry(CommaItem):
    """One ``key = value`` slot inside an inline table.

    Adds the key prefix and an order label for locating its current position.
    """

    __slots__ = ("_order", "key_parts", "key_path", "key_seps", "post_eq", "pre_eq")

    key_parts: tuple[str, ...]
    key_seps: tuple[str, ...]
    key_path: tuple[str, ...]
    pre_eq: str
    post_eq: str

    def __init__(
        self,
        value: Value,
        key_parts: tuple[str, ...],
        key_seps: tuple[str, ...],
        key_path: tuple[str, ...],
        pre_eq: str,
        post_eq: str,
        gap: str = "",
    ) -> None:
        self.value = value
        self.gap = gap
        self.key_parts = key_parts
        self.key_seps = key_seps
        self.key_path = key_path
        self.pre_eq = pre_eq
        self.post_eq = post_eq
        self._order = 0

    @override
    def clone(self) -> Self:
        return type(self)(
            self.value.clone(),
            self.key_parts,
            self.key_seps,
            self.key_path,
            self.pre_eq,
            self.post_eq,
            self.gap,
        )

    @override
    def render_into(self, out: list[str]) -> None:
        out.append(
            f"{render_dotted(self.key_parts, self.key_seps)}"
            f"{self.pre_eq}={self.post_eq}"
        )
        self.value.render_into(out)
        out.append(self.gap)


_ItemT = TypeVar("_ItemT", bound=CommaItem)


class CommaValue(Generic[_ItemT]):
    """Shared backbone of `ArrayValue` and `InlineTableValue`.

    ``opening`` owns the gap before item zero, or all interior trivia when
    empty. Each item owns the gap that follows it, the last one's running up
    to the closing bracket.
    Concrete subclasses bind ``_ItemT`` and set the bracket ClassVars.
    """

    __slots__ = ("_ml_cache", "items", "opening")

    # Memoised `is_multiline()` result; None means "not computed". Mutations
    # that preserve multi-line shape (append/insert/sort/reorder) leave it
    # warm; item removal and the explicit single<->multi toggle invalidate it.
    _ml_cache: bool | None

    _open: ClassVar[str] = ""
    _close: ClassVar[str] = ""

    # Canonical inner bracket padding for the single-line form: one
    # space for inline tables (``{ a = 1 }``), none for inline arrays
    # (``[1, 2]``). An empty value carries no padding regardless.
    _single_line_pad: ClassVar[str] = ""

    def __init__(
        self,
        items: list[_ItemT] | None = None,
        opening: str = "",
    ) -> None:
        self.items = [] if items is None else items
        self.opening = opening
        self._ml_cache = None

    def clone(self) -> Self:
        """An independent copy of the value and everything in it."""
        return type(self)([item.clone() for item in self.items], self.opening)

    def render_into(self, out: list[str]) -> None:
        out.append(f"{self._open}{self.opening}")
        for item in self.items:
            item.render_into(out)
        out.append(f"{self._close}")

    def end_single_line(self) -> None:
        """Finish items laid out ``", "``-separated on one line.

        The last item loses its comma and, like the opening, takes the
        bracket padding -- which an empty value goes without.
        """
        if self.items:
            self.opening = self.items[-1].gap = self._single_line_pad
        else:
            self.opening = ""

    def gap_before(self, i: int) -> str:
        """The text before item ``i``, or before the closing bracket."""
        return self.items[i - 1].gap if i else self.opening

    def is_multiline(self) -> bool:
        """Whether this value's own trivia contains a row break.

        Nested values and scalar lexemes do not determine the outer shape.
        Memoised via `_ml_cache`: the first call after a cache-invalidating
        mutation costs an O(n) scan, every other call is O(1).
        """
        if self._ml_cache is None:
            self._ml_cache = self._own_trivia_contains("\n")
        return self._ml_cache

    def has_own_comment(self) -> bool:
        """Whether this value's own trivia carries a comment, without caching.

        Unlike `value_has_any_comment`, excludes comments in nested values.
        """
        return self._own_trivia_contains("#")

    def _own_trivia_contains(self, needle: str) -> bool:
        """Search own-level trivia, excluding nested values and scalar lexemes."""
        if needle in self.opening:
            return True
        return any(needle in item.gap for item in self.items)

    def items_removed(self) -> None:
        """Deletion can remove the last newline, but cannot introduce one."""
        if self._ml_cache:
            self._ml_cache = None

    def reset_multiline_cache(self) -> None:
        """Forget the previous shape after an explicit single/multiline toggle."""
        self._ml_cache = None


class ArrayValue(CommaValue[ArrayItem]):
    """Inline array literal (``[ ... ]``)."""

    __slots__ = ()

    _open: ClassVar[str] = "["
    _close: ClassVar[str] = "]"


class EmptyAoTValue(ArrayValue):
    """Synthetic ``[]`` placeholder retaining an empty array-of-tables' shape."""

    __slots__ = ()


_entry_order = operator.attrgetter("_order")


class InlineTableValue(CommaValue[InlineTableEntry]):
    """Inline table literal with direct key bindings and ordered entries.

    Order labels increase along ``items``. Deletion leaves labels intact;
    reordering transfers the existing labels between moved entries.
    """

    __slots__ = ("_key_index",)

    _open: ClassVar[str] = "{"
    _close: ClassVar[str] = "}"
    _single_line_pad: ClassVar[str] = " "
    _key_index: dict[tuple[str, ...], InlineTableEntry]

    def __init__(
        self,
        items: list[InlineTableEntry] | None = None,
        opening: str = "",
    ) -> None:
        self.items = [] if items is None else items
        self.opening = opening
        self._ml_cache = None
        self.reindex()

    def find_entry(self, path: tuple[str, ...]) -> tuple[int, InlineTableEntry] | None:
        """Resolve a key and locate its entry in physical order."""
        entry = self._key_index.get(path)
        if entry is None:
            return None
        position = bisect.bisect_left(self.items, entry._order, key=_entry_order)  # noqa: SLF001
        assert self.items[position] is entry, "inline entry index is stale"
        return position, entry

    def entry_indices(self, entries: list[InlineTableEntry]) -> list[int]:
        """Locate indexed entries, skipping unrelated gaps by exponential search."""
        items = self.items
        indices: list[int] = []
        position = 0
        for entry in sorted(entries, key=_entry_order):
            step = 1
            while items[position] is not entry:
                hi = min(position + step, len(items) - 1)
                if items[hi]._order >= entry._order:  # noqa: SLF001
                    position = bisect.bisect_left(
                        items,
                        entry._order,  # noqa: SLF001
                        position + 1,
                        hi + 1,
                        key=_entry_order,
                    )
                    assert items[position] is entry, "inline entry index is stale"
                    break
                position = hi
                step *= 2
            indices.append(position)
            position += 1
        return indices

    def record_entry(self, entry: InlineTableEntry) -> None:
        """Index an entry just appended to ``items``."""
        entry._order = self.items[-2]._order + 1 if len(self.items) > 1 else 0  # noqa: SLF001
        self._key_index[entry.key_path] = entry

    def forget_entries(self, indices: list[int]) -> None:
        """Unindex entries before their positions are spliced out."""
        for index in indices:
            del self._key_index[self.items[index].key_path]
        if not self._key_index:
            self._key_index.clear()

    def shorten_key(self, entry: InlineTableEntry, depth: int) -> None:
        """Rebind an entry to its dotted prefix without changing its position."""
        del self._key_index[entry.key_path]
        entry.key_parts = entry.key_parts[:depth]
        entry.key_seps = entry.key_seps[: depth - 1]
        entry.key_path = entry.key_path[:depth]
        self._key_index[entry.key_path] = entry

    def transfer_order(
        self, positions: list[int], incoming: list[InlineTableEntry]
    ) -> None:
        """Give incoming entries the labels of their destinations before reorder."""
        labels = [self.items[pos]._order for pos in positions]  # noqa: SLF001
        for entry, order in zip(incoming, labels, strict=True):
            entry._order = order  # noqa: SLF001

    def reindex(self) -> None:
        """Rebuild key bindings and physical order after copying or reordering."""
        self._key_index = {}
        for position, entry in enumerate(self.items):
            entry._order = position  # noqa: SLF001
            self._key_index[entry.key_path] = entry


Value = ScalarValue | ArrayValue | InlineTableValue


def value_has_any_comment(v: Value) -> bool:
    """Whether any comment appears anywhere within ``v`` (recursively)."""
    if not isinstance(v, CommaValue):
        return False
    if v.has_own_comment():
        return True
    return any(value_has_any_comment(it.value) for it in v.items)


def retarget_value_newlines(v: Value, target: str) -> None:
    """Recursively rewrite every line terminator under ``v`` to ``target``.

    Scalar values have no trivia. Multi-line string content lives in
    ``ScalarValue.lexeme``, not trivia, so literal CR/LF bytes
    inside strings are preserved.
    """
    if not isinstance(v, CommaValue):
        return
    v.opening = retarget_newlines(v.opening, target)
    for it in v.items:
        it.gap = retarget_newlines(it.gap, target)
        retarget_value_newlines(it.value, target)


__all__ = [
    "ArrayItem",
    "ArrayValue",
    "CommaItem",
    "CommaValue",
    "InlineTableEntry",
    "InlineTableValue",
    "Scalar",
    "ScalarValue",
    "Value",
    "retarget_value_newlines",
]
