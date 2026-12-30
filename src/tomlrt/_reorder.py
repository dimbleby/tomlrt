"""Reorder structural blocks without changing which views own their slots.

AoTs exchange entry positions. Container keys move within regions so
that a header cannot claim a key from another body.
"""

from __future__ import annotations

import itertools
from collections import deque
from typing import TYPE_CHECKING

from tomlrt import _layout
from tomlrt._slots import (
    KVSlot,
    StructuralHeaderSlot,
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


def _cut_slots(doc: Document, slots: list[Slot]) -> None:
    """Cut each contiguous run of ordered slots, leaving foreign runs linked."""
    prev = slots[0]._prev  # noqa: SLF001
    for left, right in itertools.pairwise(slots):
        if left._next is not right:  # noqa: SLF001
            link_run_between(prev, (), left._next, doc)  # noqa: SLF001
            prev = right._prev  # noqa: SLF001
    link_run_between(prev, (), slots[-1]._next, doc)  # noqa: SLF001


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
        _cut_slots(doc, position)
    for anchor, placements in groups.items():
        _place_blocks(doc, anchor, placements)
    terminate_unless_tail(old_tail, doc)

    # Reflect the new order in the AoT's own list view.
    list.__setitem__(aot, slice(None), new_logical_order)


def _owned_child_key(slot: Slot, depth: int) -> str | None:
    """Classify a slot already known to belong to the container at ``depth``.

    ``_layout.owned_slots`` establishes membership, including AoT-entry ownership.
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


def _sort_anchor(doc: Document, c: Container, slots: list[Slot]) -> Slot | None:
    """Find the surviving predecessor after cutting the sorted container."""
    first = slots[0]
    anchor = first._prev  # noqa: SLF001
    dotted = _layout.dotted_kvs(c)
    if not dotted:
        return anchor

    # Only dotted leaves share a body with foreign keys. Leave interleaved
    # keys ahead of the gathered blocks, but never cross a foreign header.
    host = _layout.nearest_header_host(c)
    header = host._header  # noqa: SLF001
    tail = host._body_tail  # noqa: SLF001
    assert tail is not None
    if header is not None and header._order > first._order:  # noqa: SLF001
        # A forward-declared child precedes the body hosting the leaves.
        anchor = tail
    else:
        foreign = anchor._next if anchor is not None else doc._head  # noqa: SLF001
        if not isinstance(foreign, KVSlot) or foreign._order > slots[-1]._order:  # noqa: SLF001
            return anchor
        cut = separator_end(first.leading)
        foreign.leading = first.leading[:cut] + foreign.leading
        first.leading = first.leading[cut:]
        anchor = min(tail, slots[-1], key=_layout.slot_order)

    for kv in reversed(dotted):
        if anchor is not kv:
            break
        anchor = kv._prev  # noqa: SLF001
    return anchor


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
    movable_slots: list[Slot] = []
    for slot in _layout.owned_slots(c):
        if slot is not header_slot:
            name = _owned_child_key(slot, c_plen)
            if name is None:
                continue
            groups = leaves if _layout.spells_own_key(slot, c_plen + 1) else sections
            groups.setdefault(name, []).append(slot)
        movable_slots.append(slot)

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
    _cut_slots(doc, movable_slots)
    anchor_prev = _sort_anchor(doc, c, movable_slots)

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
    if leaves:
        host = _layout.nearest_header_host(c)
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
    return new_key_order
