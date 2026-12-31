"""Physical slot layer.

A document is an intrusive doubly linked list of physical slots:
``KVSlot`` for ``key = value`` lines and ``StructuralHeaderSlot`` for
``[a.b]`` / ``[[a.b]]`` headers.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tomlrt._container import Container, Document
    from tomlrt._values import Value

if sys.version_info >= (3, 12):
    from typing import override  # pragma: no cover -- Python >= 3.12
else:  # pragma: no cover -- backport for Python < 3.12
    from typing_extensions import override

from tomlrt._trivia import retarget_newlines, separator_end
from tomlrt._values import (
    make_keyparts,
    render_dotted,
    retarget_value_newlines,
)

# ---------------------------------------------------------------------------
# Slot base + kinds
# ---------------------------------------------------------------------------


class Slot:
    """Base for physical slots, subclassed by `KVSlot` and `StructuralHeaderSlot`.

    Every slot spells one physical line as ``leading`` + body + ``eol``;
    those trivia fields live here so every kind exposes them uniformly
    and only the body differs.

    Deliberately not an `abc.ABC`: an `ABCMeta` metaclass would slow every
    `isinstance(slot, KVSlot)` / `isinstance(slot, StructuralHeaderSlot)`
    check on the parse/mutation hot path. `render` raises rather than
    being left unimplemented so a missing override fails loudly.

    Constructor fields are positional and required — a slot is built once
    per line and keyword binding roughly doubles that cost. ``_prev`` /
    ``_next`` / ``_order`` are runtime wiring, initialized independently
    for every new slot. Concrete constructors initialize inherited fields
    directly to avoid a base-initializer call per line.
    """

    __slots__ = (
        "_next",
        "_order",
        "_prev",
        "eol",
        "leading",
    )

    leading: str
    """Trivia before the slot's own text: blank lines, comment lines, indent."""

    eol: str
    """Trivia after the slot's own text: gap, comment, line terminator.

    Verbatim source text, like ``leading``. Empty of a terminator only
    for the last line of a file that ends without one.
    """

    _prev: Slot | None
    _next: Slot | None
    _order: int
    """Doc-stream order key: strictly increasing along ``_next``.

    Maintained by `stitch_run` (and streaming parse append); meaningless
    for an unlinked slot, which is stamped afresh when spliced back in.
    """

    def clone(self) -> Slot:
        """Copy the slot's own state, sharing everything immutable.

        Clones start with no doc-stream links; callers splice them in.
        """
        raise NotImplementedError

    def render_into(self, out: list[str]) -> None:
        """Append the slot's text to ``out``, a fragment buffer joined once."""
        raise NotImplementedError


class KVSlot(Slot):
    """A single ``key = value`` line.

    ``key_parts`` holds verbatim spellings aligned with ``key_path``'s
    decoded names; ``key_seps`` has one separator between each pair.
    All three tuples are replaced together when rebasing a key.
    """

    __slots__ = (
        "host_path",
        "key_parts",
        "key_path",
        "key_seps",
        "post_eq",
        "pre_eq",
        "value",
    )

    host_path: tuple[str, ...]
    """Full path of the table body this KV physically belongs to."""

    key_parts: tuple[str, ...]
    key_seps: tuple[str, ...]
    key_path: tuple[str, ...]

    pre_eq: str
    post_eq: str
    value: Value

    def __init__(
        self,
        leading: str,
        eol: str,
        host_path: tuple[str, ...],
        key_parts: tuple[str, ...],
        key_seps: tuple[str, ...],
        key_path: tuple[str, ...],
        pre_eq: str,
        post_eq: str,
        value: Value,
    ) -> None:
        self.leading = leading
        self.eol = eol
        self._prev = None
        self._next = None
        self._order = 0
        self.host_path = host_path
        self.key_parts = key_parts
        self.key_seps = key_seps
        self.key_path = key_path
        self.pre_eq = pre_eq
        self.post_eq = post_eq
        self.value = value

    @override
    def clone(self) -> KVSlot:
        return KVSlot(
            self.leading,
            self.eol,
            self.host_path,
            self.key_parts,
            self.key_seps,
            self.key_path,
            self.pre_eq,
            self.post_eq,
            self.value.clone(),
        )

    @override
    def render_into(self, out: list[str]) -> None:
        out.append(
            f"{self.leading}{render_dotted(self.key_parts, self.key_seps)}"
            f"{self.pre_eq}={self.post_eq}"
        )
        self.value.render_into(out)
        out.append(self.eol)


class StructuralHeaderSlot(Slot):
    """One ``[a.b]`` or ``[[a.b]]`` header line.

    ``is_aot`` distinguishes ``[[a.b]]`` from ``[a.b]``; ``container``
    names the live `Table` that owns this header once bound.
    """

    __slots__ = (
        "container",
        "inner_post",
        "inner_pre",
        "is_aot",
        "key_parts",
        "key_path",
        "key_seps",
        "synthetic",
    )

    key_parts: tuple[str, ...]
    key_seps: tuple[str, ...]
    key_path: tuple[str, ...]
    inner_pre: str
    inner_post: str

    is_aot: bool
    """Whether this header spells an ``[[array.of.tables]]`` entry."""

    synthetic: bool
    """Whether mutation may omit this header when its section becomes implicit."""

    container: Container | None
    """The logical `Table` owning this header, or ``None`` while unattached."""

    def __init__(
        self,
        leading: str,
        eol: str,
        key_parts: tuple[str, ...],
        key_seps: tuple[str, ...],
        key_path: tuple[str, ...],
        inner_pre: str,
        inner_post: str,
        is_aot: bool,  # noqa: FBT001
        synthetic: bool,  # noqa: FBT001
    ) -> None:
        self.leading = leading
        self.eol = eol
        self._prev = None
        self._next = None
        self._order = 0
        self.key_parts = key_parts
        self.key_seps = key_seps
        self.key_path = key_path
        self.inner_pre = inner_pre
        self.inner_post = inner_post
        self.is_aot = is_aot
        self.synthetic = synthetic
        self.container = None

    @override
    def clone(self) -> StructuralHeaderSlot:
        return StructuralHeaderSlot(
            self.leading,
            self.eol,
            self.key_parts,
            self.key_seps,
            self.key_path,
            self.inner_pre,
            self.inner_post,
            self.is_aot,
            self.synthetic,
        )

    @override
    def render_into(self, out: list[str]) -> None:
        open_br, close_br = ("[[", "]]") if self.is_aot else ("[", "]")
        out.append(
            f"{self.leading}{open_br}{self.inner_pre}"
            f"{render_dotted(self.key_parts, self.key_seps)}"
            f"{self.inner_post}{close_br}{self.eol}"
        )


def synthetic_header(
    path: tuple[str, ...],
    leading: str,
    nl: str,
    *,
    opens_entry: bool = False,
) -> StructuralHeaderSlot:
    """Spell a new section or entry header."""
    return StructuralHeaderSlot(
        leading,
        nl,
        make_keyparts(path),
        (".",) * (len(path) - 1),
        path,
        "",
        "",
        opens_entry,
        True,  # noqa: FBT003
    )


# ---------------------------------------------------------------------------
# Doc-stream order keys
#
# Handing every item of a list an integer label that stays monotone in
# list order under insertion is the *list-labeling* problem, and the
# shape here — lay keys out with gaps, and on collision redistribute a
# neighbourhood — is its standard solution, not something invented for
# tomlrt.
#
# `_respread` is a folklore variant of that solution rather than one of
# the published algorithms, though. Those (Itai, Konheim and Rodeh, ICALP
# 1981; Bender et al., ESA 2002) redistribute an interval of the *label
# range*, aligned to an implicit binary tree over it, and pick which
# interval by a density threshold that tightens the larger the interval
# gets. The tightening is what keeps labels inside a bounded range, which
# matters when they have to fit a fixed universe. `_respread` instead
# redistributes a window of neighbouring *slots*, unaligned, taking the
# first window whose keys leave room for the run.
#
# So there is no published amortised bound here. What there is: a repair
# stays next to the edit that caused it, and these labels are Python ints
# with no universe to keep them inside, so a tightening threshold buys
# nothing — measured, it only makes each respread reach further for room
# it does not need.
# ---------------------------------------------------------------------------

_ORDER_GAP = 1 << 16
"""Nominal spacing between the order keys of adjacent slots.

Fresh keys are laid out this far apart so that a slot spliced into a
seam can take the midpoint; only a seam that has absorbed
``log2(_ORDER_GAP)`` inserts runs out of room and needs `_respread`.
"""

_ORDER_MIN_STEP = 8
"""Spacing `_respread` settles for when it has to compress a window.

Small enough to keep the respread window local — insisting on the
nominal spacing makes it reach further for the room — but not so small
that the window is exhausted again immediately.
"""


def stitch_run(prev: Slot | None, run: Sequence[Slot], nxt: Slot | None) -> None:
    """Link ``run``, in order, between ``prev`` and ``nxt``, stamping order keys.

    Every post-parse splice enters the doc-stream here (the parser
    streams initial slots directly in source order). The whole run's
    keys are allocated up front, from the stream state before any of it
    is linked. The caller is responsible for the document's own head and
    tail.
    """
    if run:
        key, step = _order_run_between(prev, nxt, len(run))
        for slot in run:
            slot._order = key  # noqa: SLF001
            key += step
            slot._prev = prev  # noqa: SLF001
            if prev is not None:
                prev._next = slot  # noqa: SLF001
            prev = slot
    if prev is not None:
        prev._next = nxt  # noqa: SLF001
    if nxt is not None:
        nxt._prev = prev  # noqa: SLF001


def _order_run_between(
    prev: Slot | None, nxt: Slot | None, count: int
) -> tuple[int, int]:
    """First key and step for ``count`` keys between two adjacent slots.

    The keys ``first + i * step`` for ``i`` in ``range(count)`` all lie
    strictly between the two slots' own keys. ``None`` means "no slot
    on that side" — the head or tail seam, with unlimited room at
    nominal spacing. Respreads a neighbourhood of the stream if the
    seam can't hold the whole run; allocating one run in a single pass
    is what keeps a bulk splice (reorder, block move) linear, rather
    than respreading per slot.
    """
    if prev is None:
        stop = nxt._order if nxt is not None else count * _ORDER_GAP  # noqa: SLF001
        return stop - count * _ORDER_GAP, _ORDER_GAP
    if nxt is None:
        return prev._order + _ORDER_GAP, _ORDER_GAP  # noqa: SLF001
    if nxt._order - prev._order <= count:  # noqa: SLF001
        _respread(prev, nxt, count)
    step = (nxt._order - prev._order) // (count + 1)  # noqa: SLF001
    return prev._order + step, step  # noqa: SLF001


def _respread(left: Slot, right: Slot, count: int) -> None:
    """Re-lay the order keys of a window around an exhausted seam.

    Grows a window of slots outward from ``left``/``right`` until the
    enclosing key range can hold ``count`` slots at ``_ORDER_MIN_STEP``
    spacing — or wider, if the slots about to be inserted need more room
    than that — then redistributes them evenly. Growth always terminates
    because reaching an end of the stream gives the window room to expand
    into rather than compress.

    The window doubles at each probe rather than creeping outward one
    slot at a time, which settles within a factor of two of the smallest
    window that would serve; the room that overshoot carries is what
    pushes the next exhaustion of the same seam further out.
    """
    need = max(_ORDER_MIN_STEP, count + 1)
    lo, hi, window = left, right, 2
    below, above = lo._prev, hi._next  # noqa: SLF001
    while below is not None and above is not None:
        room = above._order - below._order  # noqa: SLF001
        if room >= (window + 1) * need:
            break
        target = window * 2
        while window < target and below is not None and above is not None:
            lo, hi, window = below, above, window + 2
            below, above = lo._prev, hi._next  # noqa: SLF001

    # An absent bound is an end of the stream, where the window can have
    # all the room it wants; keys are plain ints, so a head-end window
    # simply extends below the current head key, negative if need be.
    span = (window + 1) * max(_ORDER_GAP, need)
    low = below._order if below is not None else lo._order - span  # noqa: SLF001
    high = above._order if above is not None else low + span  # noqa: SLF001

    step = (high - low) // (window + 1)
    cur: Slot | None = lo
    for i in range(1, window + 1):
        assert cur is not None
        cur._order = low + i * step  # noqa: SLF001
        cur = cur._next  # noqa: SLF001


def leading_at(slot: Slot, position: Slot) -> str:
    """Keep the position's separator and the moving slot's attached comments."""
    source, target = slot.leading, position.leading
    if source == target:
        return source
    return target[: separator_end(target)] + source[separator_end(source) :]


def retarget_separator(slot: Slot, new_separator: str) -> None:
    """Replace ``slot.leading``'s positional prefix with ``new_separator``.

    Keep all comment groups and their indentation; only the blank
    separator before them is replaced.
    """
    slot.leading = new_separator + slot.leading[separator_end(slot.leading) :]


def ensure_terminator(slot: Slot, nl: str) -> None:
    """Give ``slot`` a trailing ``nl`` if it lacks one.

    A slot parsed as the file's final line carries no terminator. Once a
    mutation moves it off the tail it needs one, or it would run into
    whatever now follows it.
    """
    if not slot.eol.endswith("\n"):
        slot.eol += nl


def retarget_slot_newlines(slot: Slot, target: str) -> None:
    """Rewrite every line terminator reachable from ``slot`` to ``target``.

    Used when splicing slots across documents, so they adopt the
    destination's line ending, including in nested inline values.
    """
    slot.leading = retarget_newlines(slot.leading, target)
    slot.eol = retarget_newlines(slot.eol, target)
    if isinstance(slot, KVSlot):
        retarget_value_newlines(slot.value, target)


def link_run_between(
    prev: Slot | None, run: Sequence[Slot], nxt: Slot | None, doc: Document
) -> None:
    """Link ``run``, in order, between ``prev`` and ``nxt`` in ``doc``.

    `stitch_run` does the linking and the order-key stamping; this adds
    the document's own ends, which it knows nothing about. A ``prev`` or
    ``nxt`` of ``None`` names one of those ends, so the run — which may
    be empty, leaving the two ends to meet — takes it over.
    """
    stitch_run(prev, run, nxt)
    if prev is None:
        doc._head = run[0] if run else nxt  # noqa: SLF001
    if nxt is None:
        doc._tail = run[-1] if run else prev  # noqa: SLF001


def cut_slots(
    doc: Document,
    slots: list[Slot],
    anchor: Slot | None = None,
    tail: Slot | None = None,
) -> tuple[Slot | None, Slot | None]:
    """Cut ordered slots and return the surviving positions of two markers.

    A marker in a removed run falls back to the run's predecessor.
    Other markers stay put. Both refer to the original slot order.
    Leave old links readable until the caller relinks the slots.
    """
    pending = iter(slots)
    first = next(pending)
    while True:
        last = first
        for following in pending:
            if last._next is not following:  # noqa: SLF001
                break
            last = following
        nxt = last._next  # noqa: SLF001
        prev = first._prev  # noqa: SLF001
        if anchor is not None and first._order <= anchor._order <= last._order:  # noqa: SLF001
            anchor = prev
        if tail is not None and first._order <= tail._order <= last._order:  # noqa: SLF001
            tail = prev
        link_run_between(prev, (), nxt, doc)
        if last is slots[-1]:
            return anchor, tail
        first = following


def terminate_unless_tail(slot: Slot, doc: Document) -> None:
    """Ensure ``slot`` has a trailing newline, unless it is now the doc tail.

    The last line of a file may lack one, and keeps it that way only while
    it is last.
    """
    if slot is not doc._tail:  # noqa: SLF001
        ensure_terminator(slot, doc._newline)  # noqa: SLF001


__all__ = [
    "KVSlot",
    "Slot",
    "StructuralHeaderSlot",
    "cut_slots",
    "ensure_terminator",
    "leading_at",
    "link_run_between",
    "retarget_separator",
    "retarget_slot_newlines",
    "stitch_run",
    "synthetic_header",
    "terminate_unless_tail",
]
