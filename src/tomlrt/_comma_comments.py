"""Flavour-agnostic comment plumbing shared by inline arrays and tables.

Both `Array` (int-keyed) and inline-table (str-keyed) comment views
operate on the same `CommaValue` gaps (see :mod:`tomlrt._comma_ops` for
who owns which part of one), so the per-item read /
write of EOL comments and above-item comment blocks lives here once.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import MutableMapping
from functools import partial
from typing import TYPE_CHECKING, Generic, TypeVar

if sys.version_info >= (3, 12):
    from typing import override  # pragma: no cover -- Python >= 3.12
else:  # pragma: no cover -- backport for Python < 3.12
    from typing_extensions import override

from tomlrt._comma_ops import _value_indent, get_gap, set_gap
from tomlrt._comment_text import (
    _encode_comment,
    _extract_leading_comments,
    _line_to_comment,
    _render_comment_lines,
    _split_attached_block,
    _validate_comment_entries,
    _validate_comment_seq,
    _validate_comment_str,
)
from tomlrt._trivia import leading_ws, split_lines
from tomlrt._values import CommaItem

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tomlrt._values import CommaValue

_ItemT = TypeVar("_ItemT", bound=CommaItem)
_KeyT = TypeVar("_KeyT")
_ValueT = TypeVar("_ValueT")
_EntriesT = TypeVar("_EntriesT", bound="tuple[str | None, ...]")


# ---------------------------------------------------------------------------
# Per-item reads and writes
# ---------------------------------------------------------------------------


def _read_eol(value: CommaValue[_ItemT], idx: int) -> str | None:
    """Decoded EOL comment on item ``idx``, or None."""
    return _line_to_comment(get_gap(value, idx + 1).comment)


def _set_eol(value: CommaValue[_ItemT], idx: int, comment: str, nl: str) -> None:
    gap = get_gap(value, idx + 1)
    gap.set_comment(f" {comment}", nl, partial(_value_indent, value))
    set_gap(value, idx + 1, gap)


def _clear_eol(value: CommaValue[_ItemT], idx: int) -> None:
    gap = get_gap(value, idx + 1)
    gap.set_comment("")
    set_gap(value, idx + 1, gap)


def _read_above_block(value: CommaValue[_ItemT], idx: int) -> tuple[str | None, ...]:
    """Decoded full block above item ``idx``."""
    return tuple(_line_to_comment(x) for x in split_lines(get_gap(value, idx).above))


def _read_above_comments(value: CommaValue[_ItemT], idx: int) -> tuple[str, ...]:
    """Decoded comment run attached to the top of item ``idx``."""
    return _extract_leading_comments(get_gap(value, idx).lower)


def _set_above_block(
    value: CommaValue[_ItemT],
    i: int,
    block: tuple[str | None, ...],
    nl: str,
    ind: str,
    kept: str = "",
) -> None:
    """Replace the full block above item ``i``, below any ``kept`` lines."""
    gap = get_gap(value, i)
    gap.set_above(kept + _render_comment_lines(block, nl, ind), nl, lambda: ind)
    if block and not leading_ws(gap.tail):
        # Line the item up with its comment.
        gap.tail = ind + gap.tail
    set_gap(value, i, gap)


def _set_attached_comments(
    value: CommaValue[_ItemT], i: int, comments: tuple[str, ...], nl: str, ind: str
) -> None:
    """Replace only the attached comment run, preserving earlier lines."""
    gap = get_gap(value, i)
    kept, _attached, _indent = _split_attached_block(gap.lower)
    _set_above_block(value, i, comments, nl, ind, gap.upper + kept)


# ---------------------------------------------------------------------------
# Keyed mapping views
# ---------------------------------------------------------------------------


class CommaCommentAdapter(ABC, Generic[_KeyT, _ItemT]):
    """Flavour hooks that bind a comma-value comment view to its owner.

    `Array` keys comments by item index; an inline table keys them by
    entry leaf key. Each flavour supplies these few hooks; the generic
    views below own all of the read / write / mapping logic on top.
    """

    __slots__ = ()

    @abstractmethod
    def value(self) -> CommaValue[_ItemT]:
        """The backing comma-value whose items carry the comments."""

    @abstractmethod
    def resolve(self, key: object) -> int | None:
        """Item index for ``key``, or None when no such item exists.

        May raise ``TypeError`` for a key of the wrong type; callers that
        must not propagate it (``__contains__``) catch it.
        """

    def ensure_value(
        self,
        key: _KeyT,  # noqa: ARG002
        *,
        materialize: bool,  # noqa: ARG002
    ) -> bool:
        """Ready the backing value for a write on ``key``.

        Returns ``False`` when there is no backing value and the caller
        asked for none to be built. Adapters whose value always exists
        accept the default.
        """
        return True

    @abstractmethod
    def promote(self) -> None:
        """Ensure the value is multi-line so a comment has somewhere to live."""

    @abstractmethod
    def newline(self) -> str:
        """The owning document's newline string."""

    @abstractmethod
    def indexed_candidates(self) -> Iterator[tuple[_KeyT, int]]:
        """The candidate keys and item indices, in item order."""


class _CommaView(
    MutableMapping[_KeyT, _ValueT],
    Generic[_KeyT, _ValueT, _ItemT],
):
    """Shared mapping plumbing over a `CommaCommentAdapter`.

    Subclasses supply ``_get(idx)`` — the current stored value or None
    when absent — and their own writers; this base derives membership,
    iteration, and ``__getitem__`` from that hook.
    """

    __slots__ = ("_a",)

    def __init__(self, adapter: CommaCommentAdapter[_KeyT, _ItemT]) -> None:
        self._a = adapter

    @abstractmethod
    def _get(self, idx: int) -> _ValueT | None:
        """Return the value at ``idx``, or None when absent."""

    @abstractmethod
    def _clear(self, idx: int) -> None:
        """Remove this view's value from the item at ``idx``."""

    @override
    def __delitem__(self, key: _KeyT) -> None:
        idx = self._idx(key)
        if self._get(idx) is None:
            raise KeyError(key)
        self._clear(idx)

    def _idx(self, key: _KeyT) -> int:
        idx = self._a.resolve(key)
        if idx is None:
            raise KeyError(key)
        return idx

    def _write_idx(self, key: _KeyT, *, materialize: bool) -> int | None:
        """Index to write at, or ``None`` when nothing backs ``key`` yet.

        ``None`` means an empty assignment to an unmaterialised factory:
        a clear with nothing to clear.
        """
        if not self._a.ensure_value(key, materialize=materialize):
            return None
        return self._idx(key)

    @override
    def __contains__(self, key: object) -> bool:
        try:
            idx = self._a.resolve(key)
        except TypeError:
            return False
        return idx is not None and self._get(idx) is not None

    @override
    def __iter__(self) -> Iterator[_KeyT]:
        for key, idx in self._a.indexed_candidates():
            if self._get(idx) is not None:
                yield key

    @override
    def __len__(self) -> int:
        return sum(1 for _ in self)

    @override
    def clear(self) -> None:
        for _key, idx in self._a.indexed_candidates():
            # A lone comma can have a comment of its own.
            while self._get(idx) is not None:
                self._clear(idx)

    @override
    def __getitem__(self, key: _KeyT) -> _ValueT:
        v = self._get(self._idx(key))
        if v is None:
            raise KeyError(key)
        return v

    @override
    def __repr__(self) -> str:
        return repr(dict(self))

    def _write_above(
        self,
        key: _KeyT,
        entries: _EntriesT,
        writer: Callable[[CommaValue[_ItemT], int, _EntriesT, str, str], None],
    ) -> None:
        idx = self._write_idx(key, materialize=bool(entries))
        if idx is None:
            return
        if not entries:
            # Empty assignment clears any existing block without promoting.
            if self._get(idx) is not None:
                self._clear(idx)
            return
        self._a.promote()
        value_obj = self._a.value()
        writer(value_obj, idx, entries, self._a.newline(), _value_indent(value_obj))


class CommaEolView(_CommaView[_KeyT, str, _ItemT]):
    """EOL-comment mapping over a comma-value, keyed by ``_KeyT``."""

    __slots__ = ()

    @override
    def _get(self, idx: int) -> str | None:
        return _read_eol(self._a.value(), idx)

    @override
    def __setitem__(self, key: _KeyT, value: str) -> None:
        _validate_comment_str(value, "comment")
        # Resolve before any structural change: a missing key must not
        # leave a partially-promoted single-line value in multi-line form.
        idx = self._write_idx(key, materialize=True)
        assert idx is not None
        self._a.promote()
        # Promotion preserves item order, so the resolved index is stable.
        _set_eol(self._a.value(), idx, _encode_comment(value), self._a.newline())

    @override
    def _clear(self, idx: int) -> None:
        _clear_eol(self._a.value(), idx)


class CommaLeadingView(_CommaView[_KeyT, "tuple[str, ...]", _ItemT]):
    """Above-item comment-block mapping over a comma-value, keyed by ``_KeyT``."""

    __slots__ = ()

    @override
    def _get(self, idx: int) -> tuple[str, ...] | None:
        return _read_above_comments(self._a.value(), idx) or None

    @override
    def __setitem__(self, key: _KeyT, value: tuple[str, ...] | list[str]) -> None:
        seq = _validate_comment_seq(value, "leading_comments")
        self._write_above(key, seq, _set_attached_comments)

    @override
    def _clear(self, idx: int) -> None:
        _set_attached_comments(self._a.value(), idx, (), "", "")


class CommaLeadingBlockView(_CommaView[_KeyT, "tuple[str | None, ...]", _ItemT]):
    """Full above-item block mapping over a comma-value, keyed by ``_KeyT``."""

    __slots__ = ()

    @override
    def _get(self, idx: int) -> tuple[str | None, ...] | None:
        return _read_above_block(self._a.value(), idx) or None

    @override
    def __setitem__(
        self, key: _KeyT, value: tuple[str | None, ...] | list[str | None]
    ) -> None:
        block = _validate_comment_entries(value, "leading_block", allow_none=True)
        self._write_above(key, block, _set_above_block)

    @override
    def _clear(self, idx: int) -> None:
        _set_above_block(self._a.value(), idx, (), "", "")


__all__ = [
    "CommaCommentAdapter",
    "CommaEolView",
    "CommaLeadingBlockView",
    "CommaLeadingView",
]
