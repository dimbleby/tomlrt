"""Mutate section-side layout.

This module owns linked-list and per-container updates for section-side
insert, delete, reorder, and rehome. Inline-table mutation lives in
``_inline_ops.py``.

Design notes:

* The doc-stream linked list is the single source of physical ordering;
  inserts splice a slot run at an explicit anchor.
* Headed containers (``Document`` and ``SECTION``) maintain ``_body_tail``
  in O(1) from their contiguous body links.
* Only headerless (``IMPLICIT_SECTION``) tables holding outer-hosted
  dotted keys populate ``_dotted_kvs``, kept sorted by ``Slot._order``.
"""

from __future__ import annotations

import bisect
import contextlib
import copy
import itertools
import operator
from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING

from tomlrt import _array, _container
from tomlrt._comment_text import _split_preamble
from tomlrt._kind import _Kind
from tomlrt._list_ops import delete_runs, index_runs, replace_range, replacement_indices
from tomlrt._scalar import SCALAR_TYPES
from tomlrt._slots import (
    KVSlot,
    StructuralHeaderSlot,
    ensure_terminator,
    retarget_slot_newlines,
    stitch_run,
    synthetic_header,
)
from tomlrt._trivia import (
    leading_has_blank_line,
    retarget_newlines,
    separator_end,
    split_line,
    strip_trailing_ws,
    trailing_ws,
)
from tomlrt._typecheck import _mapping_items
from tomlrt._values import (
    ArrayValue,
    EmptyAoTValue,
    InlineTableValue,
    make_keyparts,
    respell_key_prefix,
)
from tomlrt._view import _View, is_inline_value

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator, Sequence

    from _typeshed import SupportsRichComparison

    from tomlrt._array import AoT, Array
    from tomlrt._container import Container, Document, Table, TomlInput
    from tomlrt._slots import Slot
    from tomlrt._values import InlineTableEntry, Value


# ---------------------------------------------------------------------------
# Pure linked-list ops
# ---------------------------------------------------------------------------


class PromotedHeader:
    """External support created when an inline binding promotes its parent."""

    __slots__ = ("displaced", "header")

    def __init__(
        self,
        header: StructuralHeaderSlot,
        displaced: tuple[Slot, str, Slot | None] | None,
    ) -> None:
        self.header = header
        self.displaced = displaced


class Replacement:
    """Placement information the caller cannot derive from the new binding."""

    __slots__ = ("anchor", "dotted", "in_body", "promotion")

    def __init__(self, anchor: Slot | None, *, dotted: bool, in_body: bool) -> None:
        self.anchor = anchor
        self.dotted = dotted
        self.in_body = in_body
        self.promotion: PromotedHeader | None = None


def _slot_is_linked(slot: Slot, doc: Document) -> bool:
    """Return whether ``slot`` is currently in ``doc``'s linked list."""
    return (
        slot is doc._head  # noqa: SLF001
        or slot._prev is not None  # noqa: SLF001
        or slot._next is not None  # noqa: SLF001
    )


@contextlib.contextmanager
def reposition_install(parent: Container, key: str) -> Generator[Replacement]:
    """Replace ``parent[key]`` while preserving its physical position.

    Delete an existing binding, then gather its replacement's completed layout
    and move it back to the saved anchor. The caller reports any promotion of
    the destination parent, whose header lies outside the binding's own layout.
    Value preparation belongs to the caller; a failed installation is not
    rolled back.

    Structural installs use their normal append anchors, keeping `_insert_new`
    and the attach paths under it anchor-free: a ``[a]`` header claims each
    following line until the next, so a part-built block mid-stream
    owns the wrong lines while one at the tail can swallow nothing.
    Only its position is then wrong. The move is best-effort — an
    anchor the reinstall invalidated, or a destination that would
    change what the block owns, leaves it at the tail.

    Direct KVs can use the captured body anchor on their first splice.
    They introduce no header, so deletion cannot change the anchor's scope
    and installation cannot demote it. The remaining checks and trivia
    restoration are shared with structural installs.

    A surviving neighbour keeps its pre-op leading iff, after the move,
    it sits immediately after the slot that legitimately precedes it:
    the relocated block tail for the original successor, or the original
    predecessor for a sibling temporarily displaced by synthetic header
    insertion.

    A header-less new binding (scalar / synth-inline) is left where
    ``_insert_new`` placed it when the captured anchor lies outside
    ``parent``'s body region — moving it there would silently
    re-parent it. A header-bearing binding carries its own scope, but
    must not move ahead of an unrelated KV that its header would capture.
    Declaration comments follow the replacement even when it cannot move.

    Precondition: ``key`` is currently bound under ``parent``.
    """
    path = (*parent._path, key)  # noqa: SLF001
    old_declaration = _binding_declaration(parent, key)
    old_primary = _binding_primary(parent, key)
    saved_anchor_prev, successor_slot = _binding_run_neighbours(old_primary, path)
    saved_leading = old_primary.leading
    previous_comments = _declaration_comments(old_declaration)
    successor_leading = successor_slot.leading if successor_slot is not None else None
    # The header-less safety check reads the doc-stream around the
    # captured anchor, so evaluate it before ``del`` perturbs the
    # links. The header-bearing check is done after install, against
    # the actual installed slots.
    in_body = _anchor_in_parent_direct_body(parent, saved_anchor_prev)
    # A dotted-key binding (primary slot is a KVSlot, not a header) keeps
    # the dotted form when re-emitted into an emptied implicit container
    # — replacing ``a.b.c = 1`` with a scalar yields ``a.b = "str"``, not
    # a new ``[a]`` header.
    old_is_kv = isinstance(old_primary, KVSlot)
    doc = parent._attached_doc  # noqa: SLF001
    old_head = doc._head  # noqa: SLF001
    delete_key(parent, key)
    replacement = Replacement(saved_anchor_prev, dotted=old_is_kv, in_body=in_body)
    yield replacement
    if run := _relocatable_run(parent, key, replacement):
        _move_slots_to_anchor(
            parent, run, saved_anchor_prev, saved_leading, from_kv=old_is_kv
        )
        # Restore neighbours only if the move left them at the expected seam.
        promotion = replacement.promotion
        if promotion is not None and promotion.displaced is not None:
            slot, original, expected_pred = promotion.displaced
            if slot._prev is expected_pred:  # noqa: SLF001
                slot.leading = original
        if successor_slot is not None and successor_slot._prev is run[-1]:  # noqa: SLF001
            assert successor_leading is not None
            successor_slot.leading = successor_leading
    if any(previous_comments):
        declaration = _binding_declaration(parent, key)
        if declaration is not None:
            _merge_comments(
                declaration, _declaration_comments(declaration), previous_comments
            )
    _keep_new_head_comments_attached(doc, old_head)


def _binding_declaration(parent: Container, key: str) -> Slot | None:
    """Find the declaration for the binding itself, not its first descendant."""
    direct = parent._bindings.get(key)  # noqa: SLF001
    if direct is not None:
        return direct
    value = dict.__getitem__(parent, key)
    return value._header if _container._is_section(value) else None  # noqa: SLF001


def _binding_primary(parent: Container, key: str) -> Slot:
    """Find the binding's own declaration, else its primary owned slot."""
    decl = _binding_declaration(parent, key)
    if decl is not None:
        return decl
    val = dict.__getitem__(parent, key)
    if isinstance(val, _array.AoT):
        header = val[0]._header  # noqa: SLF001
        assert header is not None
        return header
    assert _container._is_section(val)  # noqa: SLF001
    if val._dotted_kvs:  # noqa: SLF001
        return val._dotted_kvs[0]  # noqa: SLF001
    return min(_iter_subtree_headers(val, first_per_aot=True), key=_slot_order)


def _iter_subtree_headers(
    view: Container | AoT, *, first_per_aot: bool = False
) -> Iterator[StructuralHeaderSlot]:
    """Yield subtree headers, optionally pruning an AoT at its opening header."""
    pending: list[Container | AoT] = [view]
    while pending:
        node = pending.pop()
        if isinstance(node, _array.AoT):
            if first_per_aot and list.__len__(node):
                # A factory may not have an opening header yet.
                first = list.__getitem__(node, 0)._header  # noqa: SLF001
                if first is not None:
                    yield first
                    continue
            pending.extend(reversed(node))
            continue
        header = node._header  # noqa: SLF001
        if header is not None:
            yield header
        if len(node._bindings) == len(node):  # noqa: SLF001
            continue
        pending.extend(
            child
            for child in dict.values(node)
            if _container._is_section(child) or isinstance(child, _array.AoT)  # noqa: SLF001
        )


def has_owned_headers(view: Container | AoT) -> bool:
    """Whether the logical subtree contains a header, independent of splice anchors."""
    return next(_iter_subtree_headers(view, first_per_aot=True), None) is not None


def binding_has_header(parent: Container, key: str) -> bool:
    """Whether ``parent[key]`` or its descendants own a structural header."""
    if key in parent._bindings:  # noqa: SLF001
        return False
    val = dict.get(parent, key)
    if _container._is_section(val) or isinstance(val, _array.AoT):  # noqa: SLF001
        return has_owned_headers(val)
    return False


def _relocatable_run(
    parent: Container, key: str, replacement: Replacement
) -> list[Slot] | None:
    """Gather the completed binding if moving it would preserve TOML scope.

    The saved anchor can disappear through header demotion. Even if it
    survives, foreign slots between the binding's runs must not travel
    with it, so scattered bindings stay put. A promoted parent header is
    outside the binding's ownership but belongs to the physical move.
    """
    doc = parent._attached_doc  # noqa: SLF001
    anchor = replacement.anchor
    if anchor is not None and not _slot_is_linked(anchor, doc):
        return None
    value = dict.__getitem__(parent, key)
    if _container._is_section(value) or isinstance(value, _array.AoT):  # noqa: SLF001
        slots = owned_slots(value)
    else:
        slots = [parent._bindings[key]]  # noqa: SLF001
    promotion = replacement.promotion
    if promotion is not None and _slot_is_linked(promotion.header, doc):
        header = promotion.header
        slots.insert(bisect.bisect_left(slots, header._order, key=_slot_order), header)  # noqa: SLF001
    for prev, slot in itertools.pairwise(slots):
        if prev._next is not slot:  # noqa: SLF001
            return None
    first = slots[0]
    if isinstance(first, KVSlot) and not replacement.in_body:
        return None
    if not any(isinstance(s, StructuralHeaderSlot) for s in slots):
        return slots

    successor = anchor._next if anchor is not None else doc._head  # noqa: SLF001
    if successor is first:
        successor = slots[-1]._next  # noqa: SLF001
    if isinstance(successor, KVSlot):
        return None
    return slots


def _anchor_in_parent_direct_body(parent: Container, anchor_prev: Slot | None) -> bool:
    """True iff a direct KV spliced after ``anchor_prev`` would belong to ``parent``."""
    host = _nearest_header_host(parent)
    host_header = host._header  # noqa: SLF001
    if anchor_prev is None:
        return host_header is None
    if isinstance(anchor_prev, StructuralHeaderSlot):
        return anchor_prev is host_header
    assert isinstance(anchor_prev, KVSlot)
    if anchor_prev.host_path != host._path:  # noqa: SLF001
        return False
    if host_header is None:
        return True
    tail = host._body_tail  # noqa: SLF001
    assert tail is not None
    return host_header._order < anchor_prev._order <= tail._order  # noqa: SLF001


_slot_order = operator.attrgetter("_order")
"""The sort key of linked slots in doc-stream order."""

_STALE_TAIL = object()
"""Sentinel marking a container's ``_tail_header`` for lazy recomputation."""


def _note_header_chain(start: Container, header: StructuralHeaderSlot) -> None:
    """Advance ``_tail_header`` along ``[start, ..., doc]`` if not stale."""
    order = header._order  # noqa: SLF001
    cur: Container | None = start
    while cur is not None:
        th = cur._tail_header  # noqa: SLF001
        if th is not _STALE_TAIL and (
            th is None or (isinstance(th, StructuralHeaderSlot) and th._order < order)  # noqa: SLF001
        ):
            cur._tail_header = header  # noqa: SLF001
        cur = cur._parent  # noqa: SLF001


def _invalidate_tail_header_chain(start: Container) -> None:
    """Mark ``_tail_header`` stale along ``[start, ..., doc]``."""
    cur: Container | None = start
    while cur is not None:
        cur._tail_header = _STALE_TAIL  # noqa: SLF001
        cur = cur._parent  # noqa: SLF001


def _adjacent_surviving_tail_header(
    c: Container, departing_th: StructuralHeaderSlot, departing: set[int]
) -> StructuralHeaderSlot | object:
    """Try an O(1) exact replacement for ``c._tail_header`` before ``departing_th``.

    If a surviving child's ``_tail_header`` (or ``c._header``) has its
    body ending immediately before ``departing_th``, no other header can
    sit between them, so it is guaranteed to be the new maximum-order header.
    """
    prev = departing_th._prev  # noqa: SLF001
    if prev is None:
        return None
    if isinstance(prev, KVSlot):
        path = prev.host_path
    else:
        assert isinstance(prev, StructuralHeaderSlot)
        path = prev.key_path
    depth = len(c._path)  # noqa: SLF001
    cand: object = c._header  # noqa: SLF001
    if len(path) > depth:
        val = dict.get(c, path[depth])
        if isinstance(val, _array.AoT) and val:
            val = val[-1]
        if not _container._is_section(val):  # noqa: SLF001
            return _STALE_TAIL
        cand = val._tail_header  # noqa: SLF001
    if isinstance(cand, StructuralHeaderSlot) and id(cand) not in departing:
        assert cand.container is not None
        # A path can also name a sibling AoT entry. Prove identity at the seam.
        if cand.container._body_tail is prev:  # noqa: SLF001
            return cand
    return _STALE_TAIL


def _repair_tail_header_on_removal(
    start: Container | None,
    departing: set[int],
) -> None:
    """Repair or invalidate ``_tail_header`` along ``[start, ..., doc]``."""
    cur = start
    while cur is not None:
        th = cur._tail_header  # noqa: SLF001
        if isinstance(th, StructuralHeaderSlot) and id(th) in departing:
            cur._tail_header = _adjacent_surviving_tail_header(cur, th, departing)  # noqa: SLF001
        cur = cur._parent  # noqa: SLF001


def _resolve_tail_header(c: Container) -> StructuralHeaderSlot | None:
    """Return the maximum-order header in ``c``'s subtree, caching if stale."""
    th = c._tail_header  # noqa: SLF001
    if th is _STALE_TAIL:
        th = max(_iter_subtree_headers(c), key=_slot_order, default=None)
        c._tail_header = th  # noqa: SLF001
    assert th is None or isinstance(th, StructuralHeaderSlot)
    return th


def _advance_body_tail(host: Container, slot: KVSlot) -> None:
    """Advance ``host._body_tail`` when ``slot`` sits past it."""
    tail = host._body_tail  # noqa: SLF001
    if tail is None or tail._order < slot._order:  # noqa: SLF001
        host._body_tail = slot  # noqa: SLF001


def _repair_body_tail_on_unlink(host: Container, slot: KVSlot) -> None:
    """Update ``host._body_tail`` in O(1) when ``slot`` is unlinked."""
    if host._body_tail is not slot:  # noqa: SLF001
        return
    prev = slot._prev  # noqa: SLF001
    host._body_tail = (  # noqa: SLF001
        prev
        if isinstance(prev, KVSlot) and prev.host_path == host._path  # noqa: SLF001
        else host._header  # noqa: SLF001
    )


def _file_dotted_kv_ordered(c: Container, kv: KVSlot) -> None:
    """File ``kv`` in doc order into implicit container ``c._dotted_kvs``."""
    kvs = c._dotted_kvs  # noqa: SLF001
    order = kv._order  # noqa: SLF001
    if kvs is None:
        c._dotted_kvs = [kv]  # noqa: SLF001
    elif kvs[-1]._order < order:  # noqa: SLF001
        kvs.append(kv)
    else:
        kvs.insert(bisect.bisect_left(kvs, order, key=_slot_order), kv)


def _file_dotted_chain(host: Container, leaf: Container, kv: KVSlot) -> None:
    """File ``kv`` into ``_dotted_kvs`` along ``(host, ..., leaf]``."""
    cur: Container | None = leaf
    while cur is not None and cur is not host:
        _file_dotted_kv_ordered(cur, kv)
        cur = cur._parent  # noqa: SLF001


def _unfile_one_dotted_kv(c: Container, kv: KVSlot) -> None:
    """Remove ``kv`` from implicit container ``c._dotted_kvs``."""
    kvs = c._dotted_kvs  # noqa: SLF001
    assert kvs is not None
    if kvs[-1] is kv:
        kvs.pop()
    elif kvs[0] is kv:
        kvs.pop(0)
    else:
        i = bisect.bisect_left(kvs, kv._order, key=_slot_order)  # noqa: SLF001
        assert kvs[i] is kv, "dotted KV index is stale"
        kvs.pop(i)
    if not kvs:
        c._dotted_kvs = None  # noqa: SLF001


def _unfile_many_dotted_kvs(c: Container, removed: Sequence[KVSlot]) -> None:
    """Remove doc-ordered ``removed`` from ``c._dotted_kvs`` in one pass."""
    kvs = c._dotted_kvs  # noqa: SLF001
    assert kvs is not None
    if len(kvs) == len(removed):
        c._dotted_kvs = None  # noqa: SLF001
        return
    positions: list[int] = []
    i = 0
    for kv in removed:
        if kvs[i] is not kv:
            i = bisect.bisect_left(kvs, kv._order, lo=i, key=_slot_order)  # noqa: SLF001
        assert kvs[i] is kv, "dotted KV index is stale"
        positions.append(i)
        i += 1
    delete_runs(kvs, index_runs(positions))


def _unfile_dotted_above(
    start: Container | None, host: Container, removed: Sequence[KVSlot]
) -> None:
    """Remove ``removed`` from ``_dotted_kvs`` on ``[start, ..., host)``."""
    assert removed
    cur = start
    if len(removed) == 1:
        kv = removed[0]
        while cur is not None and cur is not host:
            _unfile_one_dotted_kv(cur, kv)
            cur = cur._parent  # noqa: SLF001
        return
    while cur is not None and cur is not host:
        _unfile_many_dotted_kvs(cur, removed)
        cur = cur._parent  # noqa: SLF001


def _resort_dotted_ancestors(start: Container, host: Container) -> None:
    """Re-sort ``_dotted_kvs`` along ``(host, ..., start]`` after a reorder."""
    cur: Container | None = start
    while cur is not None and cur is not host:
        assert cur._dotted_kvs is not None  # noqa: SLF001
        cur._dotted_kvs.sort(key=_slot_order)  # noqa: SLF001
        cur = cur._parent  # noqa: SLF001


def _bind_own_header(c: Container, header: StructuralHeaderSlot) -> None:
    """Bind ``header`` as ``c``'s own physical header and empty-body anchor."""
    header.container = c
    c._header = header  # noqa: SLF001
    c._dotted_kvs = None  # noqa: SLF001
    c._body_tail = header  # noqa: SLF001
    _note_header_chain(c, header)


def ensure_implicit_chain(
    parent: Container,
    sub_path: tuple[str, ...],
) -> Container:
    """Navigate or create implicit Tables along ``sub_path`` under ``parent``.

    Returns the deepest container. Missing components become new
    implicit (header-less) tables wired into ``parent._attached_doc``;
    existing components are always ``Container`` instances.
    """
    doc = parent._attached_doc  # noqa: SLF001
    cur: Container = parent
    for j, comp in enumerate(sub_path):
        if comp in cur:
            nxt = dict.__getitem__(cur, comp)
            assert isinstance(nxt, _container.Container)
            cur = nxt
            continue
        implicit = _container.Table()
        implicit._wire(  # noqa: SLF001
            layout_root=doc,
            parent=cur,
            path=(*parent._path, *sub_path[: j + 1]),  # noqa: SLF001
        )
        dict.__setitem__(cur, comp, implicit)
        cur = implicit
    return cur


def _link_run_between(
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


def insert_after(anchor: Slot, new_slot: Slot, doc: Document) -> None:
    """Splice ``new_slot`` immediately after ``anchor`` in ``doc``."""
    _link_run_between(anchor, (new_slot,), anchor._next, doc)  # noqa: SLF001


def insert_before(anchor: Slot, new_slot: Slot, doc: Document) -> None:
    """Splice ``new_slot`` immediately before ``anchor`` in ``doc``."""
    _link_run_between(anchor._prev, (new_slot,), anchor, doc)  # noqa: SLF001


def insert_before_head(new_slot: Slot, doc: Document) -> None:
    """Splice ``new_slot`` at the start of ``doc``'s linked list.

    Purely mechanical; does not touch ``doc._trailing``. Callers
    inserting the very first slot into an empty doc that may carry
    preamble trivia in ``_trailing`` (e.g. set via
    :attr:`Document.preamble` or parsed from a comment-only source)
    should follow up with :func:`_promote_trailing_to_preamble`.
    """
    _link_run_between(None, (new_slot,), doc._head, doc)  # noqa: SLF001


def _promote_trailing_to_preamble(doc: Document) -> None:
    """Ensure the doc preamble carries a blank-line separator before the head.

    Called on the empty-to-non-empty transition (first slot insert).
    Idempotent and a no-op when the preamble is empty.
    """
    preamble = doc._preamble  # noqa: SLF001
    if not preamble:
        return
    breaks = 0
    rest = preamble
    while breaks < 2 and rest.endswith("\n"):
        rest = rest[: -2 if rest.endswith("\r\n") else -1]
        breaks += 1
    doc._preamble = preamble + doc._newline * (2 - breaks)  # noqa: SLF001


def unlink_slot(
    slot: Slot, doc: Document, *, strip_new_head_leading: bool = True
) -> None:
    """Remove ``slot`` from ``doc``'s linked list.

    When ``strip_new_head_leading`` is True (default) and the unlink
    promotes a successor to be the new doc head, blank lines on that
    successor's leading are stripped — a separator from the removed
    first slot must not show up as a stray blank at the top of the
    file. Pass False for transient unlinks (e.g. AoT renormalise that
    re-splices the same slots) where the leading must be preserved.
    """
    p = slot._prev  # noqa: SLF001
    n = slot._next  # noqa: SLF001
    if p is not None:
        p._next = n  # noqa: SLF001
    else:
        doc._head = n  # noqa: SLF001
        if n is not None and strip_new_head_leading:
            _strip_leading_blank_lines(n)
    if n is not None:
        n._prev = p  # noqa: SLF001
    else:
        doc._tail = p  # noqa: SLF001
    slot._prev = None  # noqa: SLF001
    slot._next = None  # noqa: SLF001


def _strip_leading_blank_lines(slot: Slot) -> None:
    """Drop the run of blank lines that starts ``slot.leading``.

    Comments are preserved (we don't want to silently drop user
    comments): the walk stops at the first line that is not a bare
    terminator.
    """
    leading = slot.leading
    i = 0
    while leading.startswith("\n", i) or leading.startswith("\r\n", i):
        i += 2 if leading[i] == "\r" else 1
    slot.leading = leading[i:]


# ---------------------------------------------------------------------------
# Higher-level ops
# ---------------------------------------------------------------------------


def _splice_body_slot(
    new_slot: Slot,
    *,
    anchor_body_tail: Slot | None,
    doc: Document,
) -> None:
    """Splice ``new_slot`` into the doc-stream at the canonical body anchor.

    Anchor preference: body tail (which for a header-bearing container
    with no body yet is that header) > head-of-doc seam > empty doc.
    """
    if anchor_body_tail is not None:
        ensure_terminator(anchor_body_tail, doc._newline)  # noqa: SLF001
        insert_after(anchor_body_tail, new_slot, doc)
        return
    if doc._head is not None:  # noqa: SLF001
        # Section-only doc: splice before the first slot, separating it.
        old_head = doc._head  # noqa: SLF001
        insert_before_head(new_slot, doc)
        _ensure_leading_blank_line(old_head, doc)
        return
    # Empty doc: splice in as head, hoisting any preamble trivia.
    insert_before_head(new_slot, doc)
    _promote_trailing_to_preamble(doc)


def append_direct_kv(
    c: Container,
    key: str,
    value: Value,
    *,
    reinstall_as_dotted: bool = False,
    replacement: Replacement | None = None,
    key_parts: tuple[str, ...] | None = None,
    key_seps: tuple[str, ...] | None = None,
) -> PromotedHeader | None:
    """Append a fresh direct (non-dotted) KV to ``c``.

    Updates ``c._bindings`` / ``_body_tail`` (or implicit ``_dotted_kvs``).
    """
    if c._kind is _Kind.IMPLICIT_SECTION:  # noqa: SLF001
        if not c._dotted_kvs and not reinstall_as_dotted:  # noqa: SLF001
            return _synthesise_header_then_insert_kv(c, key, value)
        host = _nearest_header_host(c)
        install_dotted_kv_slot(
            host,
            (*c._path[len(host._path) :], key),  # noqa: SLF001
            value,
            leaf_parent=c,
        )
        return None
    doc = c._attached_doc  # noqa: SLF001
    body_tail = (
        replacement.anchor
        if replacement is not None and replacement.in_body
        else c._body_tail  # noqa: SLF001
    )

    new_slot = _build_kv_slot(
        c,
        key,
        value,
        doc,
        key_parts=key_parts,
        key_seps=key_seps,
    )

    _splice_body_slot(
        new_slot,
        anchor_body_tail=body_tail,
        doc=doc,
    )
    c._bindings[key] = new_slot  # noqa: SLF001
    _advance_body_tail(c, new_slot)
    return None


def append_synth_kv(
    c: Container,
    key: str,
    v: TomlInput,
) -> PromotedHeader | None:
    """Append ``key = v`` to ``c`` as a freshly synthesised KV line."""
    cst, dec = c._synth_local_value(key, v)  # noqa: SLF001
    layout = append_direct_kv(c, key, cst)
    dict.__setitem__(c, key, dec)
    return layout


def _nearest_header_host(c: Container) -> Container:
    """The closest ancestor (or ``c``) owning a header, else the subtree root.

    The walk stops at a document boundary. A popped subtree's root keeps
    pointing at the parent it was detached from, which lives in another
    document; climbing into it would host the new slot there, physically
    splicing orphan content into a document that does not own it.
    """
    host = c
    while (
        host._header is None  # noqa: SLF001
        and host._parent is not None  # noqa: SLF001
        and host._parent._layout_root is host._layout_root  # noqa: SLF001
    ):
        host = host._parent  # noqa: SLF001
    return host


def _replace_primary_in_place(
    new_slot: Slot,
    primary: Slot,
    doc: Document,
) -> None:
    """Splice ``new_slot`` into the doc-stream where ``primary`` sits.

    The caller is materialising a replacement for an about-to-be-deleted
    binding whose doc-stream-first slot is ``primary``. ``new_slot``
    takes ``primary``'s position and trivia. It is inserted *before* it, so
    unlinking ``primary`` leaves ``new_slot`` exactly where it was. If
    ``primary`` was the doc head, ``new_slot`` becomes the head and the
    unlink never strips the following separator.
    """
    new_slot.leading = primary.leading
    new_slot.eol = primary.eol
    insert_before(primary, new_slot, doc)


def _materialise_empty_section_header(
    c: Container,
    primary: Slot,
    doc: Document,
) -> None:
    """Re-materialise a header for a now-empty header-origin section."""
    header = synthetic_header(c._path, "", doc._newline)  # noqa: SLF001
    _replace_primary_in_place(header, primary, doc)
    _bind_own_header(c, header)


def _materialise_empty_inline_table(
    c: Container,
    primary: KVSlot,
    doc: Document,
) -> None:
    """Re-materialise an empty inline table for a now-empty dotted section."""
    parent = c._parent  # noqa: SLF001
    assert parent is not None
    host = _find_kv_host(c, primary)
    key_path = c._path[len(host._path) :]  # noqa: SLF001

    val = InlineTableValue()
    kv = _new_kv_slot(
        host_path=host._path,  # noqa: SLF001
        key=key_path,
        value=val,
        doc=doc,
        leading="",
    )
    _replace_primary_in_place(kv, primary, doc)
    _file_dotted_chain(host, parent, kv)
    parent._bindings[key_path[-1]] = kv  # noqa: SLF001

    c._bindings.clear()  # noqa: SLF001
    c._dotted_kvs = None  # noqa: SLF001
    c._tail_header = None  # noqa: SLF001
    c._inline = True  # noqa: SLF001
    c._value = val  # noqa: SLF001


def _root_orphan_subtree(
    orphan: Document, val: Container | AoT, outer: Sequence[KVSlot]
) -> None:
    """Give a transplanted subtree a valid, self-consistent home in ``orphan``."""
    path = val._path  # noqa: SLF001
    chain: list[Container] = [orphan]
    for depth, part in enumerate(path[:-1], start=1):
        step = _container.Table()
        step._wire(  # noqa: SLF001
            layout_root=orphan,
            parent=chain[-1],
            path=path[:depth],
        )
        dict.__setitem__(chain[-1], part, step)
        chain.append(step)
    parent = chain[-1]
    val._host = parent  # noqa: SLF001
    dict.__setitem__(parent, path[-1], val)

    if outer:
        orphan._body_tail = outer[-1]  # noqa: SLF001
        for anc in chain[1:]:
            anc._dotted_kvs = list(outer)  # noqa: SLF001
        if isinstance(val, _array.AoT):
            parent._bindings[path[-1]] = outer[0]  # noqa: SLF001
    if isinstance(val, _array.AoT):
        tail = val[-1]._tail_header if val else None  # noqa: SLF001
    else:
        tail = val._tail_header  # noqa: SLF001
    if tail is not None:
        for anc in chain:
            anc._tail_header = tail  # noqa: SLF001


def _find_kv_host(c: Container, kv: KVSlot) -> Container:
    """Locate the ancestor of ``c`` (or ``c`` itself) matching ``kv.host_path``."""
    host = c
    while host._path != kv.host_path:  # noqa: SLF001
        nxt = host._parent  # noqa: SLF001
        assert nxt is not None, "KV host must be an ancestor of its binding"
        host = nxt
    return host


def _unlink_direct_kv(parent: Container, key: str, kv: KVSlot, doc: Document) -> None:
    """Unbind and unlink a single direct-KV slot from ``parent``."""
    del parent._bindings[key]  # noqa: SLF001
    host = _find_kv_host(parent, kv)
    if host is not parent:
        _unfile_dotted_above(parent, host, (kv,))
    _repair_body_tail_on_unlink(host, kv)
    unlink_slot(kv, doc)


def delete_key(c: Container, key: str, *, materialise_empty: bool = False) -> None:
    """Delete a child binding without pruning its empty ancestors."""
    delete_keys(c, (key,), materialise_empty=materialise_empty)


def delete_keys(c: Container, keys: Sequence[str], *, materialise_empty: bool) -> None:
    """Delete one child binding or all bindings without pruning empty ancestors.

    Structural views retain their layout in private orphan documents.
    Public deletion materialises an emptied headerless section using the
    last key's origin; internal delete-then-reinstall callers opt out.
    """
    if not keys:
        return
    clear_all = len(keys) == len(c)
    assert len(keys) == 1 or clear_all, "delete one binding or the whole container"
    doc = c._attached_doc  # noqa: SLF001
    will_materialise = (
        materialise_empty
        and clear_all
        and bool(c._path)  # noqa: SLF001
        and not c._inline  # noqa: SLF001
        and c._header is None  # noqa: SLF001
    )

    if len(keys) == 1 and not will_materialise:
        key = keys[0]
        kv = c._bindings.get(key)  # noqa: SLF001
        if kv is not None:
            value = dict.__getitem__(c, key)
            if not isinstance(value, _array.AoT):
                _unlink_direct_kv(c, key, kv, doc)
                reset_displaced_views(value)
                dict.__delitem__(c, key)
                return

    plans: list[tuple[str, TomlInput, list[Slot]]] = []
    slots: list[Slot] = []
    outer_kvs: list[KVSlot] = []
    c_depth = len(c._path)  # noqa: SLF001
    for key in keys:
        value = dict.__getitem__(c, key)  # raises KeyError if absent
        child_slots: list[Slot]
        if _container._is_section(value) or isinstance(value, _array.AoT):  # noqa: SLF001
            child_slots = owned_slots(value)
        else:
            child_slots = [c._bindings[key]]  # noqa: SLF001
        plans.append((key, value, child_slots))
        slots.extend(child_slots)
        outer_kvs.extend(
            s
            for s in child_slots
            if isinstance(s, KVSlot) and len(s.host_path) <= c_depth
        )
    if len(plans) > 1:
        slots.sort(key=_slot_order)
        outer_kvs.sort(key=_slot_order)

    was_implicit = c._header is None  # noqa: SLF001
    if will_materialise:
        primary = plans[-1][2][0]
        if isinstance(primary, KVSlot):
            _materialise_empty_inline_table(c, primary, doc)
        else:
            _materialise_empty_section_header(c, primary, doc)

    for key in keys:
        c._bindings.pop(key, None)  # noqa: SLF001

    outer_host: Container | None = None
    if outer_kvs:
        outer_host = _find_kv_host(c, outer_kvs[0])
        if was_implicit and outer_host is not c:
            unfile_start = (
                c._parent  # noqa: SLF001
                if (c._inline or c._header is not None)  # noqa: SLF001
                else c
            )
            _unfile_dotted_above(unfile_start, outer_host, outer_kvs)

    departing_headers = {id(s) for s in slots if isinstance(s, StructuralHeaderSlot)}
    if clear_all:
        c._tail_header = c._header  # noqa: SLF001
        if departing_headers:
            _repair_tail_header_on_removal(c._parent, departing_headers)  # noqa: SLF001
    elif departing_headers:
        _repair_tail_header_on_removal(c, departing_headers)

    # Unlinking the document head strips leading blanks from its successor.
    # Work backwards so only a surviving slot can be promoted and changed.
    for slot in reversed(slots):
        if (
            outer_host is not None
            and isinstance(slot, KVSlot)
            and slot.host_path == outer_host._path  # noqa: SLF001
        ):
            _repair_body_tail_on_unlink(outer_host, slot)
        unlink_slot(slot, doc)

    for key, value, child_slots in plans:
        if _container._is_section(value) or isinstance(value, _array.AoT):  # noqa: SLF001
            _transplant_to_orphan(value, child_slots, doc)
        else:
            reset_displaced_views(value)
        dict.__delitem__(c, key)


def _transplant_to_orphan(
    val: Container | AoT, slots: list[Slot], source: Document
) -> None:
    """Give ``val``'s unlinked ``slots`` a private document to live on.

    Any outer-hosted dotted KVs are rebased to ``orphan``'s root scope
    (``host_path=()``) and hoisted ahead of descendant headers so the
    orphan is a valid TOML document with contiguous root body KVs.
    """
    orphan = _container.Document()
    orphan._newline = nl = source._newline  # noqa: SLF001
    orphan._section_blank_separated = source._section_blank_separated  # noqa: SLF001
    orphan._detached_root = val  # noqa: SLF001
    path = val._path  # noqa: SLF001
    outer: Sequence[KVSlot]
    if isinstance(val, _container.Container):
        outer = val._dotted_kvs or ()  # noqa: SLF001
    elif slots and isinstance(slots[0], KVSlot):
        outer = (slots[0],)
    else:
        outer = ()
    if outer:
        for slot in outer:
            if slot.host_path:
                _rebase_slot(slot, path, path, (), nl)
        if slots[0] is not outer[0]:
            ensure_terminator(outer[-1], nl)
            _retarget_separator(slots[0], nl if orphan._section_blank_separated else "")  # noqa: SLF001
            blocks = (s for s in slots if not _spells_own_key(s, len(path)))
            slots = [*outer, *blocks]
    _link_run_between(None, slots, None, orphan)
    for view in _walk_views((val,)):
        assert isinstance(view, (_container.Container, _array.AoT, _array.Array))
        view._layout_root = orphan  # noqa: SLF001
    _root_orphan_subtree(orphan, val, outer)


def _walk_views(vals: Iterable[_View]) -> Iterator[_View]:
    """Yield subtree views in preorder without recursive calls.

    Resume each parent's child iterator after its child's whole subtree.
    Scalars are skipped, and the pending stack grows only with depth.
    """
    pending: list[Iterator[object]] = [iter(vals)]
    while pending:
        for node in pending[-1]:
            if isinstance(node, _View):
                yield node
                pending.append(node._view_children())  # noqa: SLF001
                break
        else:
            pending.pop()


def _detach_displaced_inline(root: Container | Array) -> None:
    """Free CST components, keeping the bindings inside each component intact."""
    pending: list[Container | Array] = [root]
    while pending:
        current = pending.pop()
        current._host = None  # noqa: SLF001
        if isinstance(current, _array.Array) or current._value is not None:  # noqa: SLF001
            for node in _walk_views((current,)):
                node._reset_displaced()  # noqa: SLF001
        else:
            current._reset_displaced()  # noqa: SLF001
            pending.extend(
                child for child in current.values() if is_inline_value(child)
            )


def reset_displaced_views(*vals: object) -> None:
    """Detach inline roots removed from their current materialised owner.

    A CST-owning root becomes adoptable while keeping its descendants
    bound to their existing occurrences. A CST-less dotted navigator
    becomes a factory and frees each child CST component independently.
    """
    for val in vals:
        if is_inline_value(val):
            _detach_displaced_inline(val)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _last_body_kv(c: Container) -> KVSlot | None:
    """``c``'s latest body-region KV, or ``None`` if its body holds none.

    A direct read of ``_body_tail``, which stays at the last body KV or
    ``c``'s own header when the body is empty.
    """
    tail = c._body_tail  # noqa: SLF001
    return tail if isinstance(tail, KVSlot) else None


_header_order = operator.attrgetter("_header._order")


def _aot_sibling_last_kv(c: Container) -> KVSlot | None:
    """Sample the immediately preceding entry's body, then the following one."""
    aot = c._host  # noqa: SLF001
    if not isinstance(aot, _array.AoT) or len(aot) <= 1:
        return None
    header = c._header  # noqa: SLF001
    assert header is not None
    index = bisect.bisect_left(
        aot,
        header._order,  # noqa: SLF001
        key=_header_order,
    )
    assert aot[index] is c
    for neighbor in (index - 1, index + 1):
        if 0 <= neighbor < len(aot):
            slot = _last_body_kv(aot[neighbor])
            if slot is not None:
                return slot
    return None


def _peer_separator(prev_leading: str | None, doc: Document) -> str:
    """Mirror a peer's blank-gap when emitting a new structural sibling.

    Returns a single blank-line newline iff ``prev_leading`` itself
    contains a blank line, or when there is no peer to mirror (the
    conventional default for the first sibling of its kind). Otherwise
    returns the empty string.

    Callers supply the kind-specific peer lookup and any extra
    decoration, such as a KV's indent.
    """
    if prev_leading is None or leading_has_blank_line(prev_leading):
        return doc._newline  # noqa: SLF001
    return ""


def _kv_leading_after(
    prev: KVSlot | None, doc: Document, fallback_indent: str = ""
) -> str:
    """Build leading trivia for a new KV slot following ``prev``.

    Inherits indent from ``prev`` and mirrors its blank-gap so the
    new KV continues the user's most recent spacing convention. With
    no prior sibling, falls back to a bare ``fallback_indent``.
    """
    if prev is None:
        return fallback_indent
    return _peer_separator(prev.leading, doc) + trailing_ws(prev.leading)


def _kv_separator_leading(c: Container, doc: Document) -> str:
    """Pick leading trivia for a new direct-KV slot in container ``c``.

    The new slot lands straight after ``c``'s body tail, so that KV is
    the peer whose indent and blank-gap it continues — the same
    question `install_dotted_kv_slot` asks, and neither cares whether
    the peer is dotted. An empty body samples its adjacent AoT entries,
    falling back to its own header's indentation.
    """
    last = _last_body_kv(c)
    if last is not None:
        return _kv_leading_after(last, doc)
    peer: Slot | None = _aot_sibling_last_kv(c)
    if peer is None:
        peer = c._header  # noqa: SLF001
    fallback = trailing_ws(peer.leading) if peer is not None else ""
    return _kv_leading_after(None, doc, fallback_indent=fallback)


def _new_kv_slot(
    *,
    host_path: tuple[str, ...],
    key: tuple[str, ...],
    value: Value,
    doc: Document,
    leading: str,
    key_parts: tuple[str, ...] | None = None,
    key_seps: tuple[str, ...] | None = None,
) -> KVSlot:
    """Synthesise a fresh KV slot, leaving linking to the caller.

    Keys use canonical spelling unless supplied, as inline promotion does.
    """
    return KVSlot(
        leading,
        doc._newline,  # noqa: SLF001
        host_path,
        make_keyparts(key) if key_parts is None else key_parts,
        (".",) * (len(key) - 1) if key_seps is None else key_seps,
        key,
        " ",
        " ",
        value,
    )


def _build_kv_slot(
    c: Container,
    key: str,
    value: Value,
    doc: Document,
    *,
    key_parts: tuple[str, ...] | None = None,
    key_seps: tuple[str, ...] | None = None,
) -> KVSlot:
    """Synthesise a new ``KVSlot`` carrying default trivia + style."""
    return _new_kv_slot(
        host_path=c._path,  # noqa: SLF001
        key=(key,),
        value=value,
        doc=doc,
        leading=_kv_separator_leading(c, doc),
        key_parts=key_parts,
        key_seps=key_seps,
    )


def install_dotted_kv_slot(
    host: Container,
    leaf_keypath: tuple[str, ...],
    value: Value,
    *,
    leaf_parent: Container,
    key_parts: tuple[str, ...] | None = None,
    key_seps: tuple[str, ...] | None = None,
) -> None:
    """Insert a single dotted-KV slot hosted by ``host``."""
    assert len(leaf_keypath) >= 2
    doc = host._attached_doc  # noqa: SLF001

    body_tail = (
        leaf_parent._dotted_kvs[-1]  # noqa: SLF001
        if leaf_parent._dotted_kvs  # noqa: SLF001
        else host._body_tail  # noqa: SLF001
    )

    new_slot = _new_kv_slot(
        host_path=host._path,  # noqa: SLF001
        key=leaf_keypath,
        value=value,
        doc=doc,
        leading=_kv_leading_after(_last_body_kv(host), doc),
        key_parts=key_parts,
        key_seps=key_seps,
    )

    _splice_body_slot(
        new_slot,
        anchor_body_tail=body_tail,
        doc=doc,
    )
    _file_dotted_chain(host, leaf_parent, new_slot)
    leaf_parent._bindings[leaf_keypath[-1]] = new_slot  # noqa: SLF001
    _advance_body_tail(host, new_slot)


def _synthesise_header_then_insert_kv(
    c: Container, key: str, value: Value
) -> PromotedHeader:
    """Promote a purely-implicit container ``c`` to an explicit section."""
    doc = c._attached_doc  # noqa: SLF001
    anchor_slot = min(
        _iter_subtree_headers(c, first_per_aot=True), key=_slot_order, default=None
    )
    displaced: tuple[Slot, str, Slot | None] | None = None

    if anchor_slot is not None:
        leading = anchor_slot.leading
        displaced = (anchor_slot, leading, anchor_slot._prev)  # noqa: SLF001
        header_slot = synthetic_header(
            c._path,  # noqa: SLF001
            leading[: separator_end(leading)],
            doc._newline,  # noqa: SLF001
        )
        insert_before(anchor_slot, header_slot, doc)
        _retarget_separator(anchor_slot, _build_section_leading(doc))
    else:
        host_tail = _nearest_header_host_tail(c)
        header_slot = synthetic_header(
            c._path,  # noqa: SLF001
            _build_section_leading(doc),
            doc._newline,  # noqa: SLF001
        )
        _splice_block_after([header_slot], host_tail, doc)
        if isinstance(header_slot._prev, StructuralHeaderSlot):  # noqa: SLF001
            header_slot.leading = ""

    _bind_own_header(c, header_slot)
    new_kv = _new_kv_slot(
        host_path=c._path,  # noqa: SLF001
        key=(key,),
        value=value,
        doc=doc,
        leading="",
    )
    insert_after(header_slot, new_kv, doc)
    c._bindings[key] = new_kv  # noqa: SLF001
    c._body_tail = new_kv  # noqa: SLF001
    return PromotedHeader(header_slot, displaced)


def _terminate_unless_tail(slot: Slot, doc: Document) -> None:
    """Ensure ``slot`` has a trailing newline, unless it is now the doc tail.

    A slot cloned or moved from a no-final-newline source (it was
    previously the very last slot there) can arrive with no trailing
    newline of its own. That's fine if it lands at this doc's own tail
    too, but anywhere else it now runs into whatever follows on the
    same line.
    """
    if slot is not doc._tail:  # noqa: SLF001
        ensure_terminator(slot, doc._newline)  # noqa: SLF001


def _ensure_leading_blank_line(slot: Slot, doc: Document) -> None:
    """Ensure ``slot.leading`` begins with a blank line.

    A leading run starts with a blank line when its first line is
    blank. If a comment comes first, prepend a fresh newline so the
    comment block stays visually detached from the slot.
    """
    leading = slot.leading
    if "\n" in leading and "#" not in leading.split("\n", 1)[0]:
        return
    slot.leading = doc._newline + slot.leading  # noqa: SLF001


# ---------------------------------------------------------------------------
# Structural attach — section / AoT synthesis
# ---------------------------------------------------------------------------


def _parent_subtree_tail(parent: Container) -> Slot | None:
    """Return the last slot in ``parent``'s physical subtree."""
    if isinstance(parent, _container.Document):
        return parent._tail  # noqa: SLF001
    last_header = _resolve_tail_header(parent)
    best: Slot | None = None
    if last_header is not None:
        assert last_header.container is not None
        best = last_header.container._body_tail  # noqa: SLF001
    if parent._dotted_kvs and (  # noqa: SLF001
        best is None or parent._dotted_kvs[-1]._order > best._order  # noqa: SLF001
    ):
        best = parent._dotted_kvs[-1]  # noqa: SLF001
    return best


def _nearest_header_host_tail(c: Container) -> Slot | None:
    """Return the subtree tail of ``c``'s nearest header-bearing host."""
    return _parent_subtree_tail(_nearest_header_host(c))


def _safe_header_anchor(anchor: Slot | None) -> Slot | None:
    """Extend a subtree-tail anchor past any immediately-following bare KVs."""
    while anchor is not None and isinstance(anchor._next, KVSlot):  # noqa: SLF001
        anchor = anchor._next  # noqa: SLF001
    return anchor


def _child_header_anchor(parent: Container) -> Slot | None:
    """Return a safe anchor for a new header-backed child of ``parent``."""
    return _safe_header_anchor(
        _parent_subtree_tail(parent) or _nearest_header_host_tail(parent)
    )


def _splice_block_after(slots: list[Slot], anchor: Slot | None, doc: Document) -> None:
    """Splice a block after ``anchor``, allocating its order keys as one run."""
    if not slots:
        return
    tail = doc._tail if anchor is None else anchor  # noqa: SLF001
    nxt = tail._next if tail is not None else doc._head  # noqa: SLF001
    _splice_block_between(slots, tail, nxt, doc)


def _splice_block_between(
    slots: list[Slot], prev: Slot | None, nxt: Slot | None, doc: Document
) -> None:
    """Install a completed block at an explicit seam."""
    if prev is not None:
        ensure_terminator(prev, doc._newline)  # noqa: SLF001
    _link_run_between(prev, slots, nxt, doc)
    for slot in slots:
        _terminate_unless_tail(slot, doc)
    if prev is None and nxt is None:
        _promote_trailing_to_preamble(doc)


def _maybe_demote_synthetic_empty_header(parent: Container) -> None:
    """Drop ``parent``'s header if it is synthetic and has no direct KV body."""
    header = parent._header  # noqa: SLF001
    if header is None or not header.synthetic or header.is_aot:
        return
    successor = header._next  # noqa: SLF001
    if successor is None or isinstance(successor, KVSlot):
        return
    doc = parent._attached_doc  # noqa: SLF001
    _repair_tail_header_on_removal(parent, {id(header)})
    unlink_slot(header, doc, strip_new_head_leading=True)
    _strip_leading_blank_lines(successor)
    successor.leading = header.leading + successor.leading
    header.container = None
    parent._header = None  # noqa: SLF001
    parent._body_tail = None  # noqa: SLF001


def _leading_at(slot: Slot, position: Slot) -> str:
    """Keep the position's separator and the moving slot's attached comments."""
    source, target = slot.leading, position.leading
    if source == target:
        return source
    return target[: separator_end(target)] + source[separator_end(source) :]


def _retarget_separator(slot: Slot, new_separator: str) -> None:
    """Replace ``slot.leading``'s positional prefix with ``new_separator``.

    Keep all comment groups and their indentation; only the blank
    separator before them is replaced.
    """
    slot.leading = new_separator + slot.leading[separator_end(slot.leading) :]


def _leading_comment_block(leading: str) -> str:
    return strip_trailing_ws(leading[separator_end(leading) :])


def _with_leading_comment_block(leading: str, block: str) -> str:
    separator = separator_end(leading)
    return leading[:separator] + block + trailing_ws(leading)


def _declaration_comments(
    slot: Slot | None, *, nl: str | None = None
) -> tuple[str, str]:
    if slot is None or ("#" not in slot.leading and "#" not in slot.eol):
        return "", ""
    leading = _leading_comment_block(slot.leading)
    if leading and nl is not None:
        leading = retarget_newlines(leading, nl)
    eol = slot.eol.rstrip("\r\n") if "#" in slot.eol else ""
    return leading, eol


def _merge_comments(
    slot: Slot, incoming: tuple[str, str], previous: tuple[str, str]
) -> None:
    """Prefer incoming comments in each channel, retaining the destination frame."""
    leading, eol = incoming[0] or previous[0], incoming[1] or previous[1]
    if leading:
        slot.leading = _with_leading_comment_block(slot.leading, leading)
    if eol:
        slot.eol = eol + split_line(slot.eol)[2]
    if (leading or eol) and isinstance(slot, StructuralHeaderSlot):
        slot.synthetic = False


def _keep_new_head_comments_attached(doc: Document, old_head: Slot | None) -> None:
    """Keep a transplanted block from being parsed as the file preamble."""
    head = doc._head  # noqa: SLF001
    if (
        head is not None
        and head is not old_head
        and not doc._preamble  # noqa: SLF001
        and "#" in head.leading
        and _split_preamble(head.leading)[0]
    ):
        head.leading = doc._newline + head.leading  # noqa: SLF001


def restore_promoted_leading(header: StructuralHeaderSlot, saved: str) -> None:
    """Reapply the leading trivia of the KV that became this section or AoT.

    Keep it verbatim unless it would glue the new header to the line above:
    in that case retain the installation's separator as well. This depends on
    the header's final position, and is distinct from merging two declarations'
    comment blocks on overwrite.
    """
    if header._prev is not None and not leading_has_blank_line(saved):  # noqa: SLF001
        saved = header.leading + saved
    header.leading = saved


def _build_section_leading(doc: Document) -> str:
    """Trivia for a fresh section header.

    Empty doc → no leading; otherwise use the document's stable
    structural-header spacing convention learned when it was parsed
    (or the canonical blank-separated default for a fresh document).
    """
    if doc._head is None:  # noqa: SLF001
        return ""
    return doc._newline if doc._section_blank_separated else ""  # noqa: SLF001


def attach_aot(
    parent: Container, key: str, aot: AoT, outer: _SourceCapture | None
) -> PromotedHeader | None:
    """Prepare borrowed inputs before replacement; publish with the first slot."""
    path = (*parent._path, key)  # noqa: SLF001
    doc = parent._attached_doc  # noqa: SLF001
    capture = _SourceCapture((parent,), outer, doc, departing=dict.get(parent, key))
    entries = [_prepare_entry(path, body, capture) for body in list(aot)]
    placement = (
        reposition_install(parent, key) if key in parent else contextlib.nullcontext()
    )
    with placement as replacement:
        if aot._layout_root is not None:  # noqa: SLF001
            assert not entries, "populated private AoTs move as whole blocks"
            _release_private_binding(aot)
        _bind_aot(parent, key, aot)
        list.clear(aot)
        if not entries:
            promotion = _materialise_empty_aot(aot)
            dict.__setitem__(parent, key, aot)
            if replacement is not None:
                replacement.promotion = promotion
            return promotion
        for index, entry in enumerate(entries):
            _install_entry(aot, entry)
            if index == 0:
                dict.__setitem__(parent, key, aot)
            _populate_prepared_entry(entry, capture)
    return None


def _bind_aot(parent: Container, key: str, aot: AoT) -> None:
    """Wire an AoT to its host without creating or changing its slots."""
    aot._layout_root = parent._layout_root  # noqa: SLF001
    aot._path = (*parent._path, key)  # noqa: SLF001
    aot._host = parent  # noqa: SLF001


def _materialise_empty_aot(aot: AoT) -> PromotedHeader | None:
    """Splice a ``key = []`` placeholder for a now-empty attached AoT.

    The placeholder is a normal direct KV (an ``EmptyAoTValue``) under
    the AoT's parent, so it lands in the parent's body region rather
    than at a header position a re-parse would misattribute. Dict
    storage at ``parent[key]`` is left as the AoT — only the physical
    slot is created.
    """
    parent = aot._host  # noqa: SLF001
    assert parent is not None
    assert len(aot) == 0
    key = aot._path[-1]  # noqa: SLF001
    return append_direct_kv(parent, key, EmptyAoTValue())


def _empty_aot_placeholder_slot(aot: AoT) -> KVSlot | None:
    """Return the ``key = []`` placeholder backing an empty AoT, if any.

    An empty AoT's only physical presence is one ``KVSlot`` whose value is an empty
    ``EmptyAoTValue``. Returns ``None`` before a fresh AoT has received
    its first entry or placeholder.
    """
    assert not list.__len__(aot)
    parent = aot._host  # noqa: SLF001
    assert parent is not None
    key = aot._path[-1]  # noqa: SLF001
    slot = parent._bindings.get(key)  # noqa: SLF001
    if slot is None:
        return None
    assert isinstance(slot.value, EmptyAoTValue), (
        "empty AoT key must be bound to an array placeholder"
    )
    return slot


def _consume_first_entry_placeholder(aot: AoT, ordinal: int) -> None:
    """Drop the ``key = []`` placeholder before the AoT's first entry lands."""
    if ordinal != 0:
        return
    slot = _empty_aot_placeholder_slot(aot)
    if slot is None:
        return
    doc = aot._attached_doc  # noqa: SLF001
    parent = aot._host  # noqa: SLF001
    assert parent is not None
    _unlink_direct_kv(parent, aot._path[-1], slot, doc)  # noqa: SLF001


def _aot_separator(aot: AoT, doc: Document) -> str:
    """Pick the leading-trivia for a newly-appended AoT entry header.

    Mirrors the most recent entry's blank-gap; for the first entry,
    defaults to one blank line.
    """
    if len(aot) <= 1:
        return _peer_separator(None, doc)
    header = aot[-1]._header  # noqa: SLF001
    assert header is not None
    return _peer_separator(header.leading, doc)


def _aot_header_indent(aot: AoT, index: int | None = None) -> str:
    """Borrow column indentation from the insertion target, or the last entry."""
    if not list.__len__(aot):
        return ""
    peer = aot[-1 if index is None else min(index, len(aot) - 1)]
    header = peer._header  # noqa: SLF001
    assert header is not None
    return trailing_ws(header.leading)


def add_aot_entry(
    aot: AoT,
    body: Mapping[str, TomlInput] | None,
    *,
    index: int | None = None,
) -> Table:
    """Insert one entry through the shared batch preparation path."""
    insert_aot_entries(
        aot,
        ({} if body is None else body,),
        index=index,
    )
    return aot[-1 if index is None else index]


def insert_aot_entries(
    aot: AoT,
    bodies: Sequence[Mapping[str, TomlInput]],
    *,
    index: int | None = None,
) -> None:
    """Capture all entry sources before publishing any new occurrences."""
    capture = _SourceCapture((aot,), entry_doc=aot._attached_doc)  # noqa: SLF001
    prepared = [_prepare_entry(aot._path, body, capture) for body in bodies]  # noqa: SLF001
    for offset, entry in enumerate(prepared):
        _install_entry(
            aot,
            entry,
            index=None if index is None else index + offset,
        )
        _populate_prepared_entry(entry, capture)


def prepare_promoted_inline_entries(
    entries: Sequence[InlineTableEntry],
) -> list[tuple[InlineTableEntry, Value]]:
    """Capture inline entries for section-side installation.

    Scalar value nodes are immutable after construction and can be shared
    safely. Composite values are copied so held views displaced by promotion
    remain detached from the new section.
    """
    return [
        (
            entry,
            copy.deepcopy(entry.value)
            if isinstance(entry.value, (ArrayValue, InlineTableValue))
            else entry.value,
        )
        for entry in entries
    ]


def populate_promoted_inline_entries(
    target: Container,
    entries: Sequence[tuple[InlineTableEntry, Value]],
) -> None:
    """Install captured inline entries as section-backed KV slots."""
    from tomlrt._build import _decode_value  # noqa: PLC0415

    doc = target._attached_doc  # noqa: SLF001
    for source, value in entries:
        key_path = source.key_path
        leaf_parent = ensure_implicit_chain(target, key_path[:-1])
        leaf = key_path[-1]
        decoded = _decode_value(value, doc, leaf_parent, leaf)
        if len(key_path) == 1:
            append_direct_kv(
                target,
                leaf,
                value,
                key_parts=source.key_parts,
                key_seps=source.key_seps,
            )
        else:
            install_dotted_kv_slot(
                target,
                key_path,
                value,
                leaf_parent=leaf_parent,
                key_parts=source.key_parts,
                key_seps=source.key_seps,
            )
        dict.__setitem__(leaf_parent, leaf, decoded)


def clone_graft_slots(
    view: Container | AoT,
    *,
    target_path: tuple[str, ...],
    host_path: tuple[str, ...],
    nl: str,
) -> list[Slot]:
    """Deep-clone ``view``'s block, rebased to ``target_path``."""
    own_header = view._header if isinstance(view, _container.Container) else None  # noqa: SLF001
    cloned, _head = _clone_entry_slots(
        owned_slots(view),
        head_is_aot=False,
        src_prefix=view._path,  # noqa: SLF001
        target_prefix=target_path,
        dst_newline=nl,
        head=own_header,
        host_path=host_path,
    )
    return cloned


def _expand_header_run(header: StructuralHeaderSlot, out: list[Slot]) -> None:
    """Append ``header`` and its contiguous body KVs to ``out``."""
    out.append(header)
    host_path = header.key_path
    body = header._next  # noqa: SLF001
    while isinstance(body, KVSlot) and body.host_path == host_path:
        out.append(body)
        body = body._next  # noqa: SLF001


def owned_slots(view: Container | AoT) -> list[Slot]:
    """Every slot ``view``'s subtree spans, in doc-stream order."""
    if isinstance(view, _container.Document):
        slots: list[Slot] = []
        cur = view._head  # noqa: SLF001
        while cur is not None:
            slots.append(cur)
            cur = cur._next  # noqa: SLF001
        return slots
    if isinstance(view, _array.AoT) and not view:
        assert view._layout_root is not None  # noqa: SLF001
        placeholder = _empty_aot_placeholder_slot(view)
        return [] if placeholder is None else [placeholder]
    headers = sorted(_iter_subtree_headers(view), key=_slot_order)
    dotted = (
        view._dotted_kvs  # noqa: SLF001
        if isinstance(view, _container.Container) and view._dotted_kvs  # noqa: SLF001
        else None
    )
    owned: list[Slot] = []
    if dotted is None:
        for h in headers:
            _expand_header_run(h, owned)
        return owned
    i = 0
    n_dotted = len(dotted)
    for h in headers:
        h_order = h._order  # noqa: SLF001
        while i < n_dotted and dotted[i]._order < h_order:  # noqa: SLF001
            owned.append(dotted[i])
            i += 1
        _expand_header_run(h, owned)
    if i < n_dotted:
        owned.extend(dotted[i:])
    return owned


def _hoist_root_level_kvs(run: list[Slot], doc: Document) -> list[Slot]:
    """Move the document root's own keys ahead of any header in ``run``.

    A re-rooted key is only in scope before the first header, and a
    forward-declared descendant (``[a.b]`` written above its own ``[a]``)
    leaves one after one. The seam that opens was never a boundary in
    the source, so it takes the document's section spacing.
    """
    body, blocks = split_subtree_slots(run, 1)
    if body == run[: len(body)]:
        return run
    _retarget_separator(blocks[0], _build_section_leading(doc))
    return body + blocks


def _promoted_header_comments(head: StructuralHeaderSlot, nl: str) -> str:
    """Render a dropped header's own comments as free-standing lines.

    Extraction discards the table's header, so the comments that would
    travel with it under reorder — its above-block and its EOL comment —
    become the extracted document's opening block instead. The trailing
    blank keeps that block from attaching itself to the first construct.
    """
    above = _leading_comment_block(head.leading)
    if "#" in head.eol:
        above += f"{split_line(head.eol)[1]}{nl}"
    if not above:
        return ""
    return above if above.endswith(nl * 2) else above + nl


def extract_subtree_slots(src_table: Container) -> tuple[list[Slot], str]:
    """Clone ``src_table``'s subtree as a stand-alone document's slot run.

    Returns the cloned run — linked, rebased to a document root, and
    ordered so a re-parse sees the same shape — plus the comment text
    promoted off the table's own header, which re-rooting drops. The
    source document is left untouched.
    """
    doc = src_table._layout_root  # noqa: SLF001
    assert doc is not None, "subtree extraction requires an attached container"
    nl = doc._newline  # noqa: SLF001
    # A forward-declared descendant can precede the table's own header.
    head = src_table._header  # noqa: SLF001
    src_slots = owned_slots(src_table)
    assert src_slots, "implicit section has no slots"

    cloned, cloned_head = _clone_entry_slots(
        src_slots,
        head_is_aot=False,
        src_prefix=src_table._path,  # noqa: SLF001
        target_prefix=(),
        dst_newline=nl,
        head=head,
    )
    promoted = ""
    if cloned_head is not None:
        promoted = _promoted_header_comments(cloned_head, nl)
        cloned = [s for s in cloned if s is not cloned_head]
    cloned = _hoist_root_level_kvs(cloned, doc)
    if cloned:
        # The run starts a document of its own: it keeps the comment
        # block it owns but not the separator that positioned it, and
        # the source document's final line may lack a terminator.
        _retarget_separator(cloned[0], "")
        for s in cloned[:-1]:
            ensure_terminator(s, nl)
    stitch_run(None, cloned, None)
    return cloned, promoted


def clone_headered_layout(
    parent: Container,
    key: str,
    source: Container | AoT,
) -> PromotedHeader | None:
    """Clone a header-bearing section, document, or AoT under ``parent[key]``.

    A table keeps its physical order and spelling, with an AoT entry's
    own header normalised to a section. A document supplies its body,
    without its file envelope, beneath a fresh destination header.
    """
    if isinstance(source, _array.AoT) and not source:
        empty = _array.AoT()
        _bind_aot(parent, key, empty)
        dict.__setitem__(parent, key, empty)
        return _materialise_empty_aot(empty)
    doc = parent._attached_doc  # noqa: SLF001
    target_path = (*parent._path, key)  # noqa: SLF001
    slots = clone_graft_slots(
        source,
        target_path=target_path,
        host_path=target_path,
        nl=doc._newline,  # noqa: SLF001
    )
    if isinstance(source, _container.Document):
        header = synthetic_header(target_path, "", doc._newline)  # noqa: SLF001
        slots.insert(0, header)
    first = slots[0]
    assert isinstance(first, StructuralHeaderSlot)
    _retarget_separator(first, _build_section_leading(doc))
    _splice_block_after(slots, _child_header_anchor(parent), doc)
    _build_cloned_views(parent, slots)
    _maybe_demote_synthetic_empty_header(parent)
    return None


def _release_private_binding(value: Container | AoT) -> None:
    """Discard a detached root's holder."""
    root = value._layout_root  # noqa: SLF001
    assert root is not None
    assert root._detached_root is value  # noqa: SLF001
    root._detached_root = None  # noqa: SLF001
    root._head = root._tail = None  # noqa: SLF001
    parent = value._host  # noqa: SLF001
    assert isinstance(parent, _container.Container)
    dict.__delitem__(parent, value._path[-1])  # noqa: SLF001
    node: Container | None = parent
    while node is not None:
        node._bindings.clear()  # noqa: SLF001
        node._dotted_kvs = None  # noqa: SLF001
        node._body_tail = None  # noqa: SLF001
        node._tail_header = None  # noqa: SLF001
        node = node._parent  # noqa: SLF001
    value._host = None  # noqa: SLF001


def _note_moved_headers(dest_parent: Container, slots: list[Slot]) -> None:
    """Propagate the last header in ``slots`` up ``dest_parent``'s chain."""
    for slot in reversed(slots):
        if isinstance(slot, StructuralHeaderSlot):
            _note_header_chain(dest_parent, slot)
            return


def adopt_private_block(
    dest_parent: Container,
    key: str,
    value: Container | AoT,
) -> None:
    """Rehome a detached header-bearing block under ``dest_parent[key]``."""
    doc = dest_parent._attached_doc  # noqa: SLF001
    new_prefix = (*dest_parent._path, key)  # noqa: SLF001
    slots = _move_private_subtree(value, dest_parent, new_prefix)

    # A forward-declared descendant may physically precede value's header.
    first = slots[0]
    assert isinstance(first, StructuralHeaderSlot)
    _retarget_separator(first, _build_section_leading(doc))
    _splice_block_after(slots, _child_header_anchor(dest_parent), doc)
    _note_moved_headers(dest_parent, slots)
    dict.__setitem__(dest_parent, key, value)
    _maybe_demote_synthetic_empty_header(dest_parent)


def _move_private_subtree(
    value: Container | AoT,
    dest_host: Container | AoT,
    new_prefix: tuple[str, ...],
    *,
    host_path: tuple[str, ...] | None = None,
) -> list[Slot]:
    """Detach and rebase private layout, leaving publication to the caller."""
    doc = dest_host._attached_doc  # noqa: SLF001
    old_prefix = value._path  # noqa: SLF001
    slots = owned_slots(value)
    _release_private_binding(value)
    if host_path is None:
        host_path = new_prefix
    for slot in slots:
        _rebase_slot(
            slot,
            old_prefix,
            new_prefix,
            host_path,
            doc._newline,  # noqa: SLF001
        )
    _rehome_view_tree(value, dest_host, new_prefix, doc)
    return slots


def _rehome_view_tree(
    root: Container | AoT,
    dest_host: Container | AoT,
    new_prefix: tuple[str, ...],
    doc: Document,
) -> None:
    """Re-point ``root``'s subtree at ``doc``, deriving paths from its owners."""
    if isinstance(root, _array.AoT):
        assert isinstance(dest_host, _container.Container)
        root._host = dest_host  # noqa: SLF001
    else:
        root._host = dest_host  # noqa: SLF001
    root._path = new_prefix  # noqa: SLF001
    for node in _walk_views((root,)):
        assert isinstance(node, (_container.Container, _array.AoT, _array.Array))
        node._layout_root = doc  # noqa: SLF001
        if isinstance(node, (_container.Container, _array.AoT)) and node is not root:
            host = node._host  # noqa: SLF001
            if isinstance(host, _array.AoT):
                node._path = host._path  # noqa: SLF001
            elif isinstance(host, _container.Container):
                node._path = (*host._path, node._path[-1])  # noqa: SLF001
            else:
                assert isinstance(host, _array.Array), "rehomed view has no owner"
                node._path = ()  # noqa: SLF001


def adopt_private_implicit(
    dest_parent: Container,
    key: str,
    value: Container,
) -> None:
    """Rehome a header-less (dotted) private-orphan section in place."""
    new_prefix = (*dest_parent._path, key)  # noqa: SLF001
    host = _nearest_header_host(dest_parent)
    host_path = host._path  # noqa: SLF001

    slots = _move_private_subtree(
        value,
        dest_parent,
        new_prefix,
        host_path=host_path,
    )
    slots = _splice_implicit_run(dest_parent, host, slots)
    _note_moved_headers(dest_parent, slots)
    for s in slots:
        if isinstance(s, KVSlot) and s.host_path == host_path:
            _file_dotted_chain(host, dest_parent, s)
            _advance_body_tail(host, s)
    dict.__setitem__(dest_parent, key, value)


def clone_implicit_section(dest_parent: Container, key: str, source: Container) -> None:
    """Clone an implicit section's physical run, preserving its dotted shape."""
    doc = dest_parent._attached_doc  # noqa: SLF001
    host = _nearest_header_host(dest_parent)
    slots = clone_graft_slots(
        source,
        target_path=(*dest_parent._path, key),  # noqa: SLF001
        host_path=host._path,  # noqa: SLF001
        nl=doc._newline,  # noqa: SLF001
    )
    slots = _splice_implicit_run(dest_parent, host, slots)
    _build_cloned_views(host, slots)


def _spells_own_key(slot: Slot, depth: int) -> bool:
    """Whether a subtree slot is a dotted KV hosted above its root."""
    return isinstance(slot, KVSlot) and len(slot.host_path) < depth


def implicit_body_slots(container: Container) -> list[Slot]:
    """Outer-hosted dotted KVs owned by an implicit section, in source order."""
    return list(container._dotted_kvs or ())  # noqa: SLF001


def split_subtree_slots(
    slots: Iterable[Slot], depth: int
) -> tuple[list[Slot], list[Slot]]:
    """Separate a subtree's outer-hosted body from its structural blocks."""
    body: list[Slot] = []
    blocks: list[Slot] = []
    for slot in slots:
        (body if _spells_own_key(slot, depth) else blocks).append(slot)
    return body, blocks


def _splice_implicit_run(
    dest_parent: Container, host: Container, slots: list[Slot]
) -> list[Slot]:
    """Place an implicit subtree's body and blocks in their respective regions."""
    doc = host._attached_doc  # noqa: SLF001
    body, blocks = split_subtree_slots(slots, len(dest_parent._path) + 1)  # noqa: SLF001
    if body:
        anchor = host._body_tail  # noqa: SLF001
        if anchor is None and doc._head is not None:  # noqa: SLF001
            old_head = doc._head  # noqa: SLF001
            _retarget_separator(body[0], "")
            _splice_block_between(body, None, old_head, doc)
            _ensure_leading_blank_line(old_head, doc)
        else:
            _splice_block_after(body, anchor, doc)
    if blocks:
        if slots[0] is blocks[0]:
            _retarget_separator(blocks[0], _build_section_leading(doc))
        anchor = (
            _safe_header_anchor(body[-1]) if body else _child_header_anchor(dest_parent)
        )
        _splice_block_after(blocks, anchor, doc)
    return body + blocks


def _rebase_slot(
    s: Slot,
    old_prefix: tuple[str, ...],
    new_prefix: tuple[str, ...],
    host_path: tuple[str, ...],
    nl: str,
) -> None:
    """Rebase a slot and its trivia to the destination subtree.

    In-subtree KVs replace their host prefix; headers replace their spelled prefix.
    Dotted KVs hosted above the source subtree instead move to ``host_path``,
    keeping the spelling of key components within the subtree.
    """
    retarget_slot_newlines(s, nl)
    if isinstance(s, KVSlot):
        if s.host_path[: len(old_prefix)] == old_prefix:
            if old_prefix != new_prefix:
                s.host_path = new_prefix + s.host_path[len(old_prefix) :]
        else:
            within = (*s.host_path, *s.key_path)[len(old_prefix) :]
            new_key = (*new_prefix, *within)[len(host_path) :]
            head_n = len(new_key) - len(within)
            s.host_path = host_path
            s.key_parts, s.key_seps, s.key_path = respell_key_prefix(
                s.key_parts,
                s.key_seps,
                s.key_path,
                len(s.key_path) - len(within),
                new_key[:head_n],
            )
        return
    assert isinstance(s, StructuralHeaderSlot)
    s.key_parts, s.key_seps, s.key_path = respell_key_prefix(
        s.key_parts, s.key_seps, s.key_path, len(old_prefix), new_prefix
    )


def _clone_entry_slots(
    src_slots: list[Slot],
    *,
    head_is_aot: bool,
    src_prefix: tuple[str, ...],
    target_prefix: tuple[str, ...],
    dst_newline: str | None,
    head: StructuralHeaderSlot | None = None,
    host_path: tuple[str, ...] | None = None,
) -> tuple[list[Slot], StructuralHeaderSlot | None]:
    r"""Deep-clone a slot run with path rebasing.

    ``head``, if given, identifies ``src_slots``' own boundary header by
    identity; its clone takes ``head_is_aot`` so a table header can be
    converted to an AoT entry header and vice versa. Nested ``[[..]]``
    headers preserve their ``is_aot`` flag automatically.
    """
    if host_path is None:
        host_path = target_prefix
    cloned: list[Slot] = []
    cloned_head: StructuralHeaderSlot | None = None
    memo: dict[int, object] = {}
    for s in src_slots:
        c = s.__deepcopy__(memo)
        if dst_newline is not None:
            _rebase_slot(c, src_prefix, target_prefix, host_path, dst_newline)
        if isinstance(c, StructuralHeaderSlot) and s is head:
            c.is_aot = head_is_aot
            cloned_head = c
        cloned.append(c)

    return cloned, cloned_head


def _build_cloned_views(root: Container, slots: list[Slot]) -> None:
    """Build cloned views over already-linked ``slots`` beneath ``root``."""
    from tomlrt._build import _build_containers  # noqa: PLC0415

    _build_containers(root, slots)


def materialise_section(source: Table, *, preserve_header: bool) -> None:
    """Give a validated section factory private layout until its first attachment."""
    holder = _container.Document()
    attach_section_at(holder, ("",), source, preserve_header=preserve_header)
    holder._detached_root = source  # noqa: SLF001


def attach_section_at(
    parent: Container,
    sub_path: tuple[str, ...] | list[str],
    source: Table,
    *,
    preserve_header: bool = False,
    capture: _SourceCapture | None = None,
) -> Table:
    """Synthesise ``[parent_path.sub_path]`` beside the parent's children."""
    sub = tuple(sub_path)
    assert sub, "attach_section_at requires a non-empty sub_path"
    assert source._layout_root is None, "attach_section_at requires a detached source"  # noqa: SLF001

    doc = parent._attached_doc  # noqa: SLF001
    full_path = (*parent._path, *sub)  # noqa: SLF001

    leading = _build_section_leading(doc)
    header = synthetic_header(full_path, leading, doc._newline)  # noqa: SLF001
    if preserve_header:
        header.synthetic = False

    deepest_parent = ensure_implicit_chain(parent, sub[:-1])

    section = source
    pending: list[tuple[str, TomlInput]] = list(_mapping_items(source))
    dict.clear(section)

    section._wire(  # noqa: SLF001
        layout_root=doc,
        path=full_path,
        parent=deepest_parent,
    )
    _splice_block_after([header], _child_header_anchor(parent), doc)
    _bind_own_header(section, header)
    dict.__setitem__(deepest_parent, sub[-1], section)

    _maybe_demote_synthetic_empty_header(parent)

    scalars: list[tuple[str, TomlInput]] = []
    structurals: list[tuple[str, TomlInput]] = []
    for k, v in pending:
        if _container._is_inline_input(v):  # noqa: SLF001
            scalars.append((k, v))
        else:
            structurals.append((k, v))
    for k, v in scalars:
        append_synth_kv(section, k, v)
    for k, v in structurals:
        section._setitem_validated(k, v, capture)  # noqa: SLF001
    return section


def _aot_append_anchor(aot: AoT) -> Slot | None:
    """Return the anchor for a newly-appended ``[[path]]`` entry."""
    if list.__len__(aot):
        return _parent_subtree_tail(aot[-1])
    parent = aot._host  # noqa: SLF001
    assert parent is not None, "attached AoT must have a parent"
    return _child_header_anchor(parent)


def remove_aot_entries(aot: AoT, indices: Iterable[int]) -> list[Table]:
    """Remove ``aot[i]`` for each ``i`` in ``indices`` in one batch."""
    idx_list = list(indices)
    assert idx_list
    parent = aot._host  # noqa: SLF001
    assert parent is not None
    popped_entries = [aot[i] for i in idx_list]
    _orphan_aot_entries(aot, popped_entries)
    delete_runs(aot, index_runs(idx_list))

    last_key = aot._path[-1]  # noqa: SLF001
    if len(aot) == 0 and last_key not in parent._bindings:  # noqa: SLF001
        _materialise_empty_aot(aot)

    return popped_entries


def _orphan_aot_entries(aot: AoT, entries: Sequence[Table]) -> None:
    """Detach doc-ordered entries intact, leaving logical list edits to the caller."""
    doc = aot._attached_doc  # noqa: SLF001
    parent = aot._host  # noqa: SLF001
    assert parent is not None
    plans = [(entry, owned_slots(entry)) for entry in entries]
    departing_headers = {
        id(slot)
        for _, owned in plans
        for slot in owned
        if isinstance(slot, StructuralHeaderSlot)
    }
    _repair_tail_header_on_removal(parent, departing_headers)
    for _, owned in reversed(plans):
        for slot in reversed(owned):
            unlink_slot(slot, doc)

    for entry, owned in plans:
        header = entry._header  # noqa: SLF001
        assert header is not None
        header.is_aot = False
        _transplant_to_orphan(entry, owned, doc)


def stable_snapshot(view: Container | AoT) -> Container | AoT:
    """Copy a source subtree before a write can change it."""
    return copy.copy(view)


class _SourceCapture:
    """Capture sources and reserve reusable subtrees before an entry edit."""

    __slots__ = (
        "_ancestor_ids",
        "_claims",
        "_departing",
        "_entry_doc",
        "_factories",
        "_sites",
    )

    def __init__(
        self,
        sites: Iterable[Container | AoT],
        outer: _SourceCapture | None = None,
        entry_doc: Document | None = None,
        *,
        departing: object = None,
    ) -> None:
        self._sites = tuple(sites)
        self._entry_doc = entry_doc
        self._departing = departing
        self._ancestor_ids: set[int] | None = None
        self._claims: dict[int, Container | AoT] | None = None
        self._factories: dict[int, Container | AoT] = (
            {} if outer is None else outer._factories  # noqa: SLF001
        )

    def _contains_write_site(self, view: Container | AoT) -> bool:
        ancestors = self._ancestor_ids
        if ancestors is None:
            ancestors = set()
            for site in self._sites:
                cur: Container | AoT | Array | None = site
                while cur is not None and id(cur) not in ancestors:
                    ancestors.add(id(cur))
                    cur = cur._host  # noqa: SLF001
            self._ancestor_ids = ancestors
        return id(view) in ancestors

    def _claim(self, view: Container | AoT) -> bool:
        claims = self._claims
        if claims is None:
            claims = self._claims = {}
        identity = id(view)
        if identity in claims:
            return False
        claims[identity] = view
        return True

    def _available(self, view: Container | AoT) -> bool:
        """The departing root will become adoptable before entry installation."""
        return view is self._departing or _container._can_adopt(  # noqa: SLF001
            view, self._entry_doc
        )

    def entry_table(self, body: Mapping[str, TomlInput]) -> Table:
        """Claim a free entry view, or allocate an independent occurrence."""
        if (
            isinstance(body, _container.Table)
            and not body._inline  # noqa: SLF001
            and self._available(body)
            and (body._layout_root is None or not self._contains_write_site(body))  # noqa: SLF001
            and self._claim(body)
        ):
            return body
        return _container.Table()

    def capture_items(
        self, items: Iterable[tuple[str, TomlInput]]
    ) -> dict[str, TomlInput]:
        """Snapshot mapping storage, recursing only into compound values."""
        return {
            key: value if isinstance(value, SCALAR_TYPES) else self.capture(value)
            for key, value in items
        }

    def capture(self, value: TomlInput) -> TomlInput:
        """Capture overlapping sources, retaining detached factory identities."""
        if isinstance(value, (_container.Container, _array.AoT)):
            # Factories hold raw inputs; materialized views have their own slots.
            if value._layout_root is None:  # noqa: SLF001
                if (
                    self._entry_doc is not None
                    and not value._inline  # noqa: SLF001
                    and not self._claim(value)
                ):
                    return _container._copy_input(value)  # noqa: SLF001
                self._capture_factory(value)
            elif self._contains_write_site(value) or (
                self._entry_doc is not None
                and not value._inline  # noqa: SLF001
                and self._available(value)
                and not self._claim(value)
            ):
                return stable_snapshot(value)
            return value
        if is_inline_value(value):
            return value
        if isinstance(value, Mapping):
            return self.capture_items(_mapping_items(value))
        assert isinstance(value, list)
        return [v if isinstance(v, SCALAR_TYPES) else self.capture(v) for v in value]

    def _capture_factory(self, factory: Container | AoT) -> None:
        """Capture descendants once; installation still reads each live body."""
        if id(factory) in self._factories:
            return
        if isinstance(factory, _array.AoT):
            for index, entry in enumerate(factory):
                captured = self.capture(entry)
                assert isinstance(captured, _container.Table)
                list.__setitem__(factory, index, captured)
        else:
            dict.update(factory, self.capture_items(_mapping_items(factory)))
        self._factories[id(factory)] = factory


def hosts_site(view: Container | AoT, site: Container | AoT) -> bool:
    """True iff writing ``site`` writes ``view`` too.

    That is ``site`` itself, one of its ancestors, or an
    array-of-tables reached along the way — the views a source has to
    be read out of before the write, because the write is inside them.
    A descendant is not one of them: it leaves with its body intact in
    a private orphan, which an install adopts or copies from.

    The question is asked of the views themselves. A path cannot answer
    it: an array-of-tables gives all its entries one path, so a sibling
    entry prefixes the site without ever containing it.
    """
    cur: Container | AoT | Array | None = site
    while cur is not None:
        if cur is view:
            return True
        cur = cur._host  # noqa: SLF001
    return False


class _PreparedEntry:
    """Captured input or cloned slots; ``body=None`` retains the table's layout."""

    __slots__ = ("body", "body_indent", "header", "table")

    def __init__(
        self,
        table: Table,
        header: StructuralHeaderSlot | None,
        body: list[Slot] | dict[str, TomlInput] | None,
        body_indent: str | None,
    ) -> None:
        self.table = table
        self.header = header
        self.body = body
        self.body_indent = body_indent


def clone_aot_entry_layout(
    source: Container,
    *,
    path: tuple[str, ...],
    nl: str,
    keep_header: bool = True,
) -> tuple[StructuralHeaderSlot | None, list[Slot]]:
    """Clone a structural source as an AoT header and body ready for publication."""
    slots = owned_slots(source)
    head = source._header  # noqa: SLF001
    if not keep_header:
        slots = [slot for slot in slots if slot is not head]
        head = None
    cloned, cloned_head = _clone_entry_slots(
        slots,
        head_is_aot=True,
        src_prefix=source._path,  # noqa: SLF001
        target_prefix=path,
        dst_newline=nl,
        head=head,
    )
    return cloned_head, _aot_entry_body(cloned, cloned_head, path)


def _aot_entry_body(
    slots: Iterable[Slot],
    header: StructuralHeaderSlot | None,
    path: tuple[str, ...],
) -> list[Slot]:
    """Put an entry's own body before its forward-declared descendants."""
    body, blocks = split_subtree_slots(
        (slot for slot in slots if slot is not header), len(path) + 1
    )
    return body + blocks


def _prepare_entry(
    path: tuple[str, ...],
    body: Mapping[str, TomlInput],
    capture: _SourceCapture,
    *,
    body_indent: str | None = None,
    previous: Table | None = None,
) -> _PreparedEntry:
    """Capture a body without clearing, wiring or publishing its destination."""
    doc = capture._entry_doc  # noqa: SLF001
    assert doc is not None
    table = capture.entry_table(body)
    moving = table._layout_root is not None  # noqa: SLF001
    header = None
    header_source = previous if previous is not None else table if moving else None
    if header_source is not None and header_source._header is not None:  # noqa: SLF001
        cloned = header_source._header.__deepcopy__({})  # noqa: SLF001
        assert isinstance(cloned, StructuralHeaderSlot)
        header = cloned
        if previous is None:
            _rebase_slot(
                header,
                table._path,  # noqa: SLF001
                path,
                path,
                doc._newline,  # noqa: SLF001
            )
        header.is_aot = True
    if previous is not None:
        if header is not None and isinstance(body, _container.Container):
            incoming = _declaration_comments(body._header, nl=doc._newline)  # noqa: SLF001
            if any(incoming):
                _merge_comments(header, incoming, _declaration_comments(header))
        tail = _last_body_kv(previous)
        if tail is not None:
            body_indent = trailing_ws(tail.leading)
    payload: list[Slot] | dict[str, TomlInput] | None
    if moving:
        payload = None
    elif (
        isinstance(body, _container.Container)
        and body._layout_root is not None  # noqa: SLF001
        and not body._inline  # noqa: SLF001
    ):
        source_header, payload = clone_aot_entry_layout(
            body,
            path=path,
            nl=doc._newline,  # noqa: SLF001
            keep_header=header is None,
        )
        header = header or source_header
    else:
        payload = capture.capture_items(_mapping_items(body))
    return _PreparedEntry(table, header, payload, body_indent)


def _insert_entry_header(
    aot: AoT,
    header: StructuralHeaderSlot,
    *,
    index: int | None = None,
) -> None:
    """Splice a new entry's header at its logical position.

    The first entry takes the destination's section spacing. Later
    entries and positional insertions use their local AoT seam.
    """
    doc = aot._attached_doc  # noqa: SLF001
    length = list.__len__(aot)
    ordinal = length if index is None else index
    _consume_first_entry_placeholder(aot, length)
    if ordinal < length:
        target: Slot | None = aot[ordinal]._header  # noqa: SLF001
        assert target is not None
        header.leading = _leading_at(header, target)
        if ordinal == 0:
            _retarget_separator(target, _aot_separator(aot, doc))
        predecessor = target._prev  # noqa: SLF001
    else:
        if ordinal == 0:
            _retarget_separator(header, _build_section_leading(doc))
        else:
            _retarget_separator(header, _aot_separator(aot, doc))
        predecessor = _aot_append_anchor(aot) or doc._tail  # noqa: SLF001
        target = predecessor._next if predecessor is not None else doc._head  # noqa: SLF001
    _splice_block_between([header], predecessor, target, doc)


def _install_entry(
    aot: AoT,
    prepared: _PreparedEntry,
    *,
    index: int | None = None,
    previous: Table | None = None,
) -> None:
    """Publish an insertion or replacement, retaining moved views."""
    table = prepared.table
    parent = aot._host  # noqa: SLF001
    assert parent is not None
    doc = aot._attached_doc  # noqa: SLF001
    path = aot._path  # noqa: SLF001
    header = prepared.header
    if header is None:
        header = synthetic_header(
            path,
            _aot_header_indent(aot, index),
            doc._newline,  # noqa: SLF001
            opens_entry=True,
        )
    slots: list[Slot] = []
    if prepared.body is None:
        original_header = table._header  # noqa: SLF001
        slots = _move_private_subtree(table, aot, path)
        if original_header is not None:
            original_header.container = None
            slots.remove(original_header)
        table._tail_header = None  # noqa: SLF001
    else:
        dict.clear(table)
    table._wire(layout_root=doc, parent=aot, path=path)  # noqa: SLF001
    if previous is None:
        _insert_entry_header(aot, header, index=index)
    else:
        old = previous._header  # noqa: SLF001
        assert old is not None
        insert_before(old, header, doc)
    _bind_own_header(table, header)
    if slots:
        ordered = _aot_entry_body(slots, None, path)
        _splice_block_after(ordered, header, doc)
        _note_moved_headers(table, ordered)
        cur = header._next  # noqa: SLF001
        while isinstance(cur, KVSlot) and cur.host_path == path:
            table._body_tail = cur  # noqa: SLF001
            cur = cur._next  # noqa: SLF001
    if previous is None:
        list.insert(aot, list.__len__(aot) if index is None else index, table)
    _maybe_demote_synthetic_empty_header(parent)


def _populate_prepared_entry(prepared: _PreparedEntry, capture: _SourceCapture) -> None:
    """Fill an entry whose header and logical binding have been published."""
    table = prepared.table
    body_indent = prepared.body_indent
    if isinstance(prepared.body, dict):
        for key, value in prepared.body.items():
            table._setitem_validated(key, value, capture)  # noqa: SLF001
            if body_indent is not None:
                tail = _last_body_kv(table)
                if tail is not None and tail.key_path == (key,):
                    tail.leading = strip_trailing_ws(tail.leading) + body_indent
                    body_indent = None
    elif prepared.body is not None:
        header = table._header  # noqa: SLF001
        assert header is not None
        doc = table._attached_doc  # noqa: SLF001
        _splice_block_after(prepared.body, header, doc)
        _build_cloned_views(table, prepared.body)


def assign_aot_entries(
    aot: AoT, indices: range, bodies: Sequence[Mapping[str, TomlInput]]
) -> None:
    """Capture sources, replace changed pairs, then remove or insert excess entries."""
    start = indices.start
    changed = replacement_indices(aot, indices, bodies)
    if not changed and len(bodies) == len(indices):
        return
    doc = aot._attached_doc  # noqa: SLF001
    old_head = doc._head  # noqa: SLF001
    removed = indices[len(bodies) :]
    departing = [
        aot[index] for index in sorted([index for _, index in changed] + list(removed))
    ]
    sites: list[Container | AoT] = list(departing)
    if len(bodies) > len(indices):
        sites.append(aot)
    body_indent = None
    if len(bodies) > len(indices) and aot:
        tail = _last_body_kv(aot[min(start, len(aot) - 1)])
        if tail is not None:
            body_indent = trailing_ws(tail.leading)
    selected = [aot[index] for index in indices[: len(bodies)]]
    capture = _SourceCapture(sites, entry_doc=doc)
    prepared = [
        (
            offset,
            _prepare_entry(
                aot._path,  # noqa: SLF001
                bodies[offset],
                capture,
                previous=aot[index],
            ),
        )
        for offset, index in changed
    ]
    added = [
        _prepare_entry(
            aot._path,  # noqa: SLF001
            body,
            capture,
            body_indent=body_indent,
        )
        for body in bodies[len(indices) :]
    ]
    for offset, entry in prepared:
        _install_entry(aot, entry, previous=selected[offset])
        selected[offset] = entry.table
    if departing:
        _orphan_aot_entries(aot, departing)
    replace_range(aot, indices, selected)
    if departing and not aot:
        _materialise_empty_aot(aot)
    with _container._sources_kept_intact(aot._layout_root, departing):  # noqa: SLF001
        for _offset, entry in prepared:
            _populate_prepared_entry(entry, capture)
        for offset, entry in enumerate(added, start=start + len(indices)):
            _install_entry(aot, entry, index=offset)
            _populate_prepared_entry(entry, capture)
    _keep_new_head_comments_attached(doc, old_head)


def renormalise_aot_order(aot: AoT, new_logical_order: Sequence[Table]) -> None:
    """Re-order an attached AoT's entries to ``new_logical_order``.

    Entries exchange their original header positions, leaving foreign
    runs between those positions. Each entry's whole subtree moves as
    one contiguous block, gathering any internally scattered fragments.

    ``new_logical_order`` must be a permutation of the AoT's current
    entries (same set of `Table` objects, possibly reordered).
    """
    if len(aot) <= 1:
        return
    doc = aot._attached_doc  # noqa: SLF001

    # Include nested AoT owners so descendants cannot rebind to another
    # entry when reparsed. Logical order is also physical header order.
    blocks_by_id = {id(table): owned_slots(table) for table in aot}
    physical_blocks = list(blocks_by_id.values())
    output_blocks = [blocks_by_id[id(table)] for table in new_logical_order]

    region_predecessor = physical_blocks[0][0]._prev  # noqa: SLF001
    region_successor = physical_blocks[-1][-1]._next  # noqa: SLF001
    movable_slots = _slots_between(doc, region_predecessor, region_successor)
    owned = {slot for block in physical_blocks for slot in block}
    entry_placements = {
        position[0]: (block, _leading_at(block[0], position[0]))
        for position, block in zip(physical_blocks, output_blocks, strict=True)
    }
    placements: list[tuple[list[Slot], str]] = []
    foreign_run: list[Slot] = []
    for slot in movable_slots:
        if slot in entry_placements:
            placements.append(entry_placements[slot])
            foreign_run = []
        elif slot not in owned:
            if not foreign_run:
                placements.append((foreign_run, slot.leading))
            foreign_run.append(slot)
    _splice_blocks_in_order(
        doc, movable_slots, placements, anchor_prev=region_predecessor
    )
    parent = aot._host  # noqa: SLF001
    assert parent is not None
    _invalidate_tail_header_chain(parent)

    # Reflect the new order in the AoT's own list view.
    list.__setitem__(aot, slice(None), new_logical_order)


def _slots_between(
    doc: Document,
    predecessor: Slot | None,
    successor: Slot | None,
) -> list[Slot]:
    """Return the open linked-list interval between two stable boundary slots."""
    out: list[Slot] = []
    cur = predecessor._next if predecessor is not None else doc._head  # noqa: SLF001
    while cur is not successor:
        assert cur is not None, "slot interval successor is unreachable"
        out.append(cur)
        cur = cur._next  # noqa: SLF001
    return out


def _splice_blocks_in_order(
    doc: Document,
    movable_slots: list[Slot],
    placements: list[tuple[list[Slot], str]],
    *,
    anchor_prev: Slot | None,
) -> None:
    """Publish a block permutation as one completed physical region.

    Foreign slots retain their relative order; ``anchor_prev`` names
    the surviving slot after which the gathered blocks belong. An anchor
    beyond the movable span extends the region through that anchor.
    """
    assert movable_slots, "both callers permute a non-empty set of blocks"

    predecessor = movable_slots[0]._prev  # noqa: SLF001
    former_region_tail = movable_slots[-1]
    successor = former_region_tail._next  # noqa: SLF001
    if anchor_prev is not None and anchor_prev._order > former_region_tail._order:  # noqa: SLF001
        successor = anchor_prev._next  # noqa: SLF001
    region = _slots_between(doc, predecessor, successor)
    movable = set(movable_slots)
    final = [slot for slot in region if slot not in movable]
    at = 0
    if anchor_prev is not predecessor:
        assert anchor_prev is not None
        at = final.index(anchor_prev) + 1

    ordered: list[Slot] = []
    for block, leading in placements:
        block[0].leading = leading
        ordered.extend(block)
    final[at:at] = ordered
    assert len(final) == len(region)
    if anchor_prev is not None:
        ensure_terminator(anchor_prev, doc._newline)  # noqa: SLF001
    _link_run_between(predecessor, final, successor, doc)

    _terminate_unless_tail(former_region_tail, doc)


def _slot_binding_root(slot: Slot) -> tuple[str, ...]:
    """Return the full binding path represented by ``slot``."""
    if isinstance(slot, StructuralHeaderSlot):
        return slot.key_path
    assert isinstance(slot, KVSlot)
    return (*slot.host_path, *slot.key_path)


def _binding_run_neighbours(
    primary: Slot, path_prefix: tuple[str, ...]
) -> tuple[Slot | None, Slot | None]:
    """Return the slots immediately outside a binding's first physical run."""
    plen = len(path_prefix)

    predecessor = primary._prev  # noqa: SLF001
    while (
        predecessor is not None
        and _slot_binding_root(predecessor)[:plen] == path_prefix
    ):
        predecessor = predecessor._prev  # noqa: SLF001

    succ: Slot | None = primary
    while succ is not None and _slot_binding_root(succ)[:plen] == path_prefix:
        succ = succ._next  # noqa: SLF001
    return predecessor, succ


def _move_slots_to_anchor(
    parent: Container,
    slots: list[Slot],
    saved_anchor_prev: Slot | None,
    saved_leading: str,
    *,
    from_kv: bool,
) -> None:
    """Move ``slots`` to ``saved_anchor_prev`` in the doc-stream."""
    doc = parent._layout_root  # noqa: SLF001
    assert doc is not None
    assert slots
    head = slots[0]
    tail = slots[-1]

    if head._prev is not saved_anchor_prev:  # noqa: SLF001
        host: Container | None = None
        if isinstance(head, KVSlot):
            # A mixed KV+header replacement cannot move past surviving body KVs,
            # so any KV-headed run that actually relocates is KV-only in host.
            host = _find_kv_host(parent, head)
            assert isinstance(tail, KVSlot)
            assert tail.host_path == host._path  # noqa: SLF001
        for slot in reversed(slots):
            if host is not None:
                assert isinstance(slot, KVSlot)
                _repair_body_tail_on_unlink(host, slot)
            unlink_slot(slot, doc, strip_new_head_leading=False)
        nxt = (
            saved_anchor_prev._next  # noqa: SLF001
            if saved_anchor_prev is not None
            else doc._head  # noqa: SLF001
        )
        _link_run_between(saved_anchor_prev, slots, nxt, doc)
        if host is not None:
            assert isinstance(tail, KVSlot)
            _advance_body_tail(host, tail)
            _resort_dotted_ancestors(parent, host)
        else:
            _invalidate_tail_header_chain(parent)

    leading = saved_leading
    if "#" in saved_leading or "#" in head.leading:
        leading = _with_leading_comment_block(
            saved_leading, _leading_comment_block(head.leading)
        )
    if (
        from_kv
        and isinstance(head, StructuralHeaderSlot)
        and saved_anchor_prev is not None
        and not separator_end(saved_leading)
    ):
        leading = head.leading[: separator_end(head.leading)] + leading
    head.leading = leading
    _terminate_unless_tail(tail, doc)


def _owned_child_key(slot: Slot, depth: int) -> str | None:
    """Classify a slot already known to belong to the container at ``depth``.

    ``owned_slots`` establishes membership, including AoT-entry ownership.
    The container's own header names no child; KVs use host/key geometry.
    """
    if isinstance(slot, KVSlot):
        host = slot.host_path
        host_depth = len(host)
        if host_depth > depth:
            return host[depth]
        return slot.key_path[depth - host_depth]
    assert isinstance(slot, StructuralHeaderSlot)
    path = slot.key_path
    return path[depth] if len(path) > depth else None


def sort_container(
    c: Container,
    current: list[str],
    *,
    key: Callable[[str], SupportsRichComparison] | None = None,
    reverse: bool = False,
) -> list[str]:
    """Sort and reorder ``c``'s direct children in one slot pass.

    A pure leaf or structural key moves as one block; a mixed key splits
    into leaf and structural units so every mixed leaf stays ahead of
    every section header after sorting. Keys are sorted within three
    groups — pure leaves, mixed, then pure sections — so leaf content
    cannot move past a header. Positional separators stay within their
    unit kind; attached comments travel with their unit.

    Non-contiguous keys (e.g. ``[a]; [other]; [a.sub]``, where ``a`` has
    two runs at root) are gathered together. Interleaved foreign KVs
    still in the containing scope stay ahead of the gathered blocks,
    so a moved header cannot silently change their re-parse scope.

    An explicit ``[c]`` header moves to the start of the reordered
    region so direct KVs stay bound to ``c``. An implicit table's dotted
    body stays after its containing header, even when a forward-declared
    child starts the subtree before that header. For an AoT entry, only
    slots within ``c``'s own subtree participate (see
    :func:`owned_slots`): nested descendants move with their key, but
    same-path sibling entries are excluded.

    Only mutates the CST; dict storage is the caller's responsibility.
    """
    doc = c._layout_root  # noqa: SLF001
    assert doc is not None

    c_plen = len(c._path)  # noqa: SLF001

    # c's explicit header is the region marker, not a sortable peer: it
    # travels at the splice head so direct KVs keep their binding.
    header_slot: StructuralHeaderSlot | None = None
    header = c._header  # noqa: SLF001
    # Keep headers that demotion would preserve, so their body KVs cannot
    # move ahead of all headers and rebind to the document root.
    if header is not None and (
        header.is_aot or not header.synthetic or isinstance(header._next, KVSlot)  # noqa: SLF001
    ):
        header_slot = header

    leaves: dict[str, list[Slot]] = {}
    sections: dict[str, list[Slot]] = {}
    keys = set(current)
    movable_slots: list[Slot] = []
    for slot in owned_slots(c):
        if slot is not header_slot:
            name = _owned_child_key(slot, c_plen)
            if name is None or name not in keys:
                continue
            groups = leaves if _spells_own_key(slot, c_plen + 1) else sections
            groups.setdefault(name, []).append(slot)
        movable_slots.append(slot)

    pure_leaves: list[str] = []
    mixed_keys: list[str] = []
    pure_sections: list[str] = []
    for k in current:
        if k not in leaves:
            pure_sections.append(k)
        elif k in sections:
            mixed_keys.append(k)
        else:
            pure_leaves.append(k)
    for group in (pure_leaves, mixed_keys, pure_sections):
        group.sort(key=key, reverse=reverse)
    new_key_order = pure_leaves + mixed_keys + pure_sections

    # `Container.sort` only calls in with at least two keys, each
    # contributing a slot.
    assert movable_slots

    movable_ids = set(movable_slots)
    earliest_owned = movable_slots[0]
    region_predecessor = earliest_owned._prev  # noqa: SLF001

    # Foreign slots interleaved in c's owned span must keep their
    # re-parse scope. Hoist foreign KVs that still belong to c's
    # containing scope to the region head; stop at a foreign header,
    # which establishes its own scope and would capture c's dotted leaves
    # if hoisted.
    front_foreign: list[Slot] = []
    seen = 1  # earliest_owned itself
    scan: Slot | None = earliest_owned._next  # noqa: SLF001
    while scan is not None and seen < len(movable_ids):
        if scan in movable_ids:
            seen += 1
        elif isinstance(scan, StructuralHeaderSlot):
            break
        else:
            front_foreign.append(scan)
        scan = scan._next  # noqa: SLF001
    if front_foreign:
        leading = earliest_owned.leading
        cut = separator_end(leading)
        earliest_owned.leading = leading[cut:]
        front_foreign[0].leading = leading[:cut] + front_foreign[0].leading

    placements: list[tuple[list[Slot], str]] = []
    if header_slot is not None:
        placements.append(([header_slot], _leading_at(header_slot, earliest_owned)))
        if header_slot is not earliest_owned:
            earliest_owned.leading = _leading_at(earliest_owned, header_slot)
    for groups, other in ((leaves, sections), (sections, leaves)):
        # Dict insertion order is physical order within this partition.
        # Mixed keys exchange separators only with other mixed keys.
        pure: deque[Slot] = deque()
        mixed: deque[Slot] = deque()
        for name, block in groups.items():
            (mixed if name in other else pure).append(block[0])
        for name in new_key_order:
            if name in groups:
                block = groups[name]
                position = (mixed if name in other else pure).popleft()
                placements.append((block, _leading_at(block[0], position)))

    anchor_prev = front_foreign[-1] if front_foreign else region_predecessor
    first_slot = placements[0][0][0]
    if isinstance(first_slot, KVSlot):
        host = _nearest_header_host(c)
        host_header = host._header  # noqa: SLF001
        if (
            host_header is not None and host_header._order > earliest_owned._order  # noqa: SLF001
        ):
            # A forward-declared child precedes the header hosting c's
            # dotted body. Keep that header and its other body keys ahead
            # of the sorted run rather than moving leaves out of scope.
            anchor_prev = host._body_tail  # noqa: SLF001
            assert anchor_prev is not None
            while anchor_prev in movable_ids:
                anchor_prev = anchor_prev._prev  # noqa: SLF001
                assert anchor_prev is not None

    _splice_blocks_in_order(doc, movable_slots, placements, anchor_prev=anchor_prev)
    if sections:
        _invalidate_tail_header_chain(c)
    if leaves:
        host = _nearest_header_host(c)
        last_leaf = next(
            block[-1]
            for block, _leading in reversed(placements)
            if isinstance(block[-1], KVSlot) and block[-1].host_path == host._path  # noqa: SLF001
        )
        assert isinstance(last_leaf, KVSlot)
        if not (
            isinstance(last_leaf._next, KVSlot)  # noqa: SLF001
            and last_leaf._next.host_path == host._path  # noqa: SLF001
        ):
            host._body_tail = last_leaf  # noqa: SLF001
        _resort_dotted_ancestors(c, host)
    return new_key_order


__all__ = [
    "add_aot_entry",
    "append_direct_kv",
    "append_synth_kv",
    "assign_aot_entries",
    "attach_aot",
    "attach_section_at",
    "delete_key",
    "hosts_site",
    "renormalise_aot_order",
    "reposition_install",
    "sort_container",
    "stable_snapshot",
]
