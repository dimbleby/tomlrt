"""Reorder structural blocks without changing which views own their slots.

AoTs exchange entry positions. Container keys move within regions so
that a header cannot claim a key from another body.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

from tomlrt import _layout
from tomlrt._slots import (
    KVSlot,
    StructuralHeaderSlot,
    cut_slots,
    leading_at,
    link_run_between,
    terminate_unless_tail,
)
from tomlrt._trivia import separator_end
from tomlrt._view import is_container

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from _typeshed import SupportsRichComparison

    from tomlrt._array import AoT
    from tomlrt._container import Container, Document, Table
    from tomlrt._slots import Slot


def _place_blocks(
    doc: Document,
    anchor: Slot | None,
    placements: list[tuple[list[Slot], str]],
) -> None:
    """Insert all blocks sharing a surviving predecessor in one splice."""
    ordered: list[Slot] = []
    for block, leading in placements:
        block[0].leading = leading
        ordered.extend(block)
    nxt = anchor._next if anchor is not None else doc._head  # noqa: SLF001
    link_run_between(anchor, ordered, nxt, doc)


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
    blocks_by_id = {id(table): _layout.owned_slots(table) for table in aot}
    # Resolve the whole permutation before cutting any entries.
    moves = [
        (position, blocks_by_id[id(table)])
        for position, table in zip(
            blocks_by_id.values(), new_logical_order, strict=True
        )
    ]
    old_tail = doc._tail  # noqa: SLF001
    assert old_tail is not None
    # Cut in physical order so each predecessor already survives the permutation.
    groups: dict[Slot | None, list[tuple[list[Slot], str]]] = {}
    for position, block in moves:
        anchor = position[0]._prev  # noqa: SLF001
        groups.setdefault(anchor, []).append((block, leading_at(block[0], position[0])))
        cut_slots(doc, position)
    for anchor, placements in groups.items():
        _place_blocks(doc, anchor, placements)
    terminate_unless_tail(old_tail, doc)

    # Reflect the new order in the AoT's own list view.
    list.__setitem__(aot, slice(None), new_logical_order)


def _cut_for_sort(
    doc: Document, slots: list[Slot], outer: Container | None
) -> Slot | None:
    """Cut the sorted region, leaving any interleaved foreign KVs ahead of it."""
    first = slots[0]
    anchor = first._prev  # noqa: SLF001
    tail = outer._body_tail if outer is not None else None  # noqa: SLF001
    last_prev, tail = cut_slots(doc, slots, slots[-1], tail)
    if outer is None:
        return anchor

    outer._body_tail = tail  # noqa: SLF001
    header = outer._header  # noqa: SLF001
    if header is not None and header._order > first._order:  # noqa: SLF001
        # A forward-declared child precedes the body hosting the leaves.
        return tail
    foreign = anchor._next if anchor is not None else doc._head  # noqa: SLF001
    if not isinstance(foreign, KVSlot) or foreign._order > slots[-1]._order:  # noqa: SLF001
        return anchor
    cut = separator_end(first.leading)
    foreign.leading = first.leading[:cut] + foreign.leading
    first.leading = first.leading[cut:]
    # Stop at the end of the enclosing body or the last cut, whichever came first.
    assert tail is not None
    assert last_prev is not None
    return min(tail, last_prev, key=_layout.slot_order)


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
    :func:`_layout.owned_slots`): nested descendants move with their key, but
    same-path sibling entries are excluded.

    Only mutates the CST; dict storage is the caller's responsibility.
    """
    # Finish user callbacks before capturing physical positions.
    pure_leaves: list[str] = []
    mixed_keys: list[str] = []
    pure_sections: list[str] = []
    for k in current:
        if k in c._bindings:  # noqa: SLF001
            pure_leaves.append(k)
        else:
            child = c[k]
            if is_container(child) and _layout.has_dotted_kvs(child):
                group = (
                    pure_leaves if not _layout.has_owned_headers(child) else mixed_keys
                )
                group.append(k)
            else:
                pure_sections.append(k)
    for group in (pure_leaves, mixed_keys, pure_sections):
        group.sort(key=key, reverse=reverse)
    new_key_order = pure_leaves + mixed_keys + pure_sections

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
    movable_slots = _layout.owned_slots(c)
    if header is not None and header_slot is None:
        movable_slots.remove(header)
    pending = iter(movable_slots)
    for slot in pending:
        if isinstance(slot, KVSlot):
            name = slot.key_path[c_plen - slot.host_depth]
            leaves.setdefault(name, []).append(slot)
        elif slot is not header_slot:
            # The header determines the destination of its entire body.
            assert isinstance(slot, StructuralHeaderSlot)
            section = sections.setdefault(slot.key_path[c_plen], [])
            section.append(slot)
            assert slot.container is not None
            tail = slot.container._body_tail  # noqa: SLF001
            cursor: Slot = slot
            while cursor is not tail:
                cursor = next(pending)
                section.append(cursor)

    if (
        current != list(c)
        or leaves.keys() != set(pure_leaves + mixed_keys)
        or sections.keys() != set(mixed_keys + pure_sections)
    ):
        msg = "container modified during sort"
        raise ValueError(msg)
    assert movable_slots

    earliest_owned = movable_slots[0]
    old_tail = doc._tail  # noqa: SLF001
    assert old_tail is not None
    host = _layout.nearest_header_host(c) if leaves else None
    anchor_prev = _cut_for_sort(doc, movable_slots, host if host is not c else None)

    placements: list[tuple[list[Slot], str]] = []
    if header_slot is not None:
        placements.append(([header_slot], leading_at(header_slot, earliest_owned)))
        if header_slot is not earliest_owned:
            earliest_owned.leading = leading_at(earliest_owned, header_slot)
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
                placements.append((block, leading_at(block[0], position)))

    _place_blocks(doc, anchor_prev, placements)
    terminate_unless_tail(old_tail, doc)
    if host is not None:
        last_leaf = leaves[(mixed_keys or pure_leaves)[-1]][-1]
        assert isinstance(last_leaf, KVSlot)
        if not isinstance(last_leaf._next, KVSlot):  # noqa: SLF001
            host._body_tail = last_leaf  # noqa: SLF001
    return new_key_order
