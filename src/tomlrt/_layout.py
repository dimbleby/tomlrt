"""Discover the slots belonging to a view and rebase subtree layout.

These operations can rewrite individual slots but never splice a live
document or change view ownership. Placement belongs to `_layout_ops`.
"""

from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING, TypeGuard

from tomlrt import _array, _container
from tomlrt._kind import _Kind
from tomlrt._slots import KVSlot, StructuralHeaderSlot, retarget_slot_newlines
from tomlrt._values import respell_key_prefix
from tomlrt._view import is_inline_value, is_structural

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from tomlrt._array import AoT, Array
    from tomlrt._container import Container
    from tomlrt._slots import Slot
slot_order = operator.attrgetter("_order")
"""The sort key of linked slots in doc-stream order."""


def host_kv_slot(view: Array | Container) -> KVSlot | None:
    """The KV slot whose value subtree contains ``view``, or ``None``.

    Climbs ``_host`` -- the one field naming whichever view holds this
    one -- to the outermost value view held by a section/document
    container, then reads that container's index in O(depth). ``None``
    only when ``view`` is detached.
    """
    if view._layout_root is None:  # noqa: SLF001
        return None
    cur: Array | Container = view
    up = cur._host  # noqa: SLF001
    while is_inline_value(up):
        cur = up
        up = cur._host  # noqa: SLF001
    assert isinstance(up, _container.Container), (
        "internal: attached value has no host container"
    )
    return up._bindings[cur._name]  # noqa: SLF001


def nearest_header_host(c: Container, names: list[str] | None = None) -> Container:
    """Find the physical host, optionally collecting the suffix leaf first."""
    while c._header is None:  # noqa: SLF001
        parent = c._host  # noqa: SLF001
        if not isinstance(parent, _container.Container) or (
            parent._layout_root is not c._layout_root  # noqa: SLF001
        ):
            break
        if names is not None:
            names.append(c._name)  # noqa: SLF001
        c = parent
    return c


def binding_declaration(parent: Container, key: str) -> Slot | None:
    """Find the declaration for the binding itself, not its first descendant."""
    direct = parent._bindings.get(key)  # noqa: SLF001
    if direct is not None:
        return direct
    value = dict.__getitem__(parent, key)
    return value._header if _container._is_section(value) else None  # noqa: SLF001


def binding_primary(parent: Container, key: str) -> Slot:
    """Find the binding's own declaration, else its primary owned slot."""
    decl = binding_declaration(parent, key)
    if decl is not None:
        return decl
    val = dict.__getitem__(parent, key)
    if isinstance(val, _array.AoT):
        header = val[0]._header  # noqa: SLF001
        assert header is not None
        return header
    assert _container._is_section(val)  # noqa: SLF001
    first = min(_iter_dotted_kvs(val), key=slot_order, default=None)
    if first is not None:
        return first
    return min(iter_subtree_headers(val, first_per_aot=True), key=slot_order)


def binding_has_header(parent: Container, key: str) -> bool:
    """Whether ``parent[key]`` or its descendants own a structural header."""
    if key in parent._bindings:  # noqa: SLF001
        return False
    val = dict.get(parent, key)
    if is_structural(val):
        return has_owned_headers(val)
    return False


def iter_subtree_headers(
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
        pending.extend(filter(is_structural, dict.values(node)))


def has_owned_headers(view: Container | AoT) -> bool:
    """Whether the logical subtree contains a header."""
    return next(iter_subtree_headers(view, first_per_aot=True), None) is not None


def last_headed(view: Container) -> Container | None:
    """The last headed descendant of ``view`` in key order, or ``view`` itself."""
    pending: list[tuple[Container | AoT, Iterator[Container | AoT]]] = [
        (view, _header_candidates(view))
    ]
    while pending:
        node, children = pending[-1]
        child = next(children, None)
        if child is not None:
            pending.append((child, _header_candidates(child)))
        elif isinstance(node, _array.AoT) or node._header is None:  # noqa: SLF001
            pending.pop()
        else:
            return node
    return None


def _header_candidates(view: Container | AoT) -> Iterator[Container | AoT]:
    """Visit children that can own headers, in reverse key or entry order."""
    if isinstance(view, _array.AoT):
        yield from list.__reversed__(view)
        return
    bindings = view._bindings  # noqa: SLF001
    if len(bindings) == len(view):
        return
    for key in itertools.filterfalse(bindings.__contains__, reversed(dict.keys(view))):
        child = dict.__getitem__(view, key)
        if isinstance(child, _container.Container):
            if child._header is not None or len(child._bindings) != len(child):  # noqa: SLF001
                yield child
        elif isinstance(child, _array.AoT):
            yield child


def _iter_dotted_kvs(view: Container | AoT) -> Iterator[KVSlot]:
    """Yield the KVs in an enclosing body that spell a headerless subtree."""
    pending: list[Container | AoT] = [view]
    while pending:
        node = pending.pop()
        if isinstance(node, _array.AoT) or node._header is not None:  # noqa: SLF001
            continue
        yield from node._bindings.values()  # noqa: SLF001
        if len(node._bindings) != len(node):  # noqa: SLF001
            pending.extend(filter(_container._is_section, dict.values(node)))  # noqa: SLF001


def has_dotted_kvs(view: Container) -> bool:
    """Whether any KV in an enclosing body spells ``view``."""
    return next(_iter_dotted_kvs(view), None) is not None


def last_dotted_kv(view: Container) -> KVSlot | None:
    """The KV of ``view``'s last dotted leaf, in key order."""
    pending = [(view, reversed(dict.items(view)))]
    while pending:
        node, children = pending[-1]
        for key, child in children:
            if isinstance(child, _container.Table) and not child._inline:  # noqa: SLF001
                if child._header is None:  # noqa: SLF001
                    pending.append((child, reversed(dict.items(child))))
                    break
            elif (kv := node._bindings.get(key)) is not None:  # noqa: SLF001
                return kv
        else:
            pending.pop()
    return None


def dotted_kvs(view: Container) -> list[Slot]:
    """The KVs in an enclosing body that spell ``view``, in doc-stream order."""
    return sorted(_iter_dotted_kvs(view), key=slot_order)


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
    owned: list[Slot] = []
    for slot in sorted(
        (*_iter_dotted_kvs(view), *iter_subtree_headers(view)), key=slot_order
    ):
        if isinstance(slot, StructuralHeaderSlot):
            _expand_header_run(slot, owned)
        else:
            owned.append(slot)
    return owned


def format_scopes(c: Container) -> Iterator[tuple[list[Slot], bool]]:
    """The disjoint slot runs `format` canonicalises, and who owns each gap.

    A header-bearing receiver is one run: its own block, complete
    with its subtree. An implicit one owns only the outer-hosted
    dotted keys that spell it -- lines in someone else's block, so
    it does not own the gaps between them -- and contributes its
    first header-bearing descendants as runs of their own.
    """
    implicit = c._kind is _Kind.IMPLICIT_SECTION  # noqa: SLF001
    if not implicit:
        yield owned_slots(c), True
        return
    yield dotted_kvs(c), False
    pending: list[Container] = [c]
    while pending:
        for child in pending.pop().values():
            if _container._is_section(child):  # noqa: SLF001
                if child._header is None:  # noqa: SLF001
                    pending.append(child)
                else:
                    yield owned_slots(child), True
            elif isinstance(child, _array.AoT):
                for entry in child:
                    yield owned_slots(entry), True


def subtree_depth(view: Container | AoT) -> int:
    """Measure a source from inside its subtree, independent of parent depth."""
    levels = 0
    while isinstance(view, _container.Table) and view._header is None and view:  # noqa: SLF001
        if view._bindings:  # noqa: SLF001
            kv = next(iter(view._bindings.values()))  # noqa: SLF001
            return len(kv.host_path) + len(kv.key_path) - 1 - levels
        # Without a direct binding, every child is structural.
        view = next(iter(dict.values(view)))
        levels += 1
    return len(view._path) - levels  # noqa: SLF001


def spells_own_key(slot: Slot, depth: int) -> TypeGuard[KVSlot]:
    """Whether a subtree slot is a dotted KV hosted above its root."""
    return isinstance(slot, KVSlot) and len(slot.host_path) < depth


def split_subtree_slots(
    slots: Iterable[Slot], depth: int
) -> tuple[list[KVSlot], list[Slot]]:
    """Separate a subtree's outer-hosted body from its structural blocks."""
    body: list[KVSlot] = []
    blocks: list[Slot] = []
    for slot in slots:
        if spells_own_key(slot, depth):
            body.append(slot)
        else:
            blocks.append(slot)
    return body, blocks


def rebase_slot(
    s: Slot,
    old_depth: int,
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
        # Ownership is known; only the host's depth determines the cut.
        drop = old_depth - len(s.host_path)
        if drop <= 0:
            if s.host_path[:old_depth] != new_prefix:
                s.host_path = new_prefix + s.host_path[old_depth:]
        else:
            s.host_path = host_path
            s.key_parts, s.key_seps, s.key_path = respell_key_prefix(
                s.key_parts,
                s.key_seps,
                s.key_path,
                drop,
                new_prefix[len(host_path) :],
            )
        return
    assert isinstance(s, StructuralHeaderSlot)
    s.key_parts, s.key_seps, s.key_path = respell_key_prefix(
        s.key_parts, s.key_seps, s.key_path, old_depth, new_prefix
    )


def clone_subtree(
    view: Container | AoT, path: tuple[str, ...], host_path: tuple[str, ...], nl: str
) -> tuple[list[Slot], StructuralHeaderSlot | None]:
    """Copy ``view``'s slots, rebased to ``path``, and pick out its own header."""
    depth = subtree_depth(view)
    own = None if isinstance(view, _array.AoT) else view._header  # noqa: SLF001
    cloned: list[Slot] = []
    header: StructuralHeaderSlot | None = None
    for slot in owned_slots(view):
        copy = slot.clone()
        rebase_slot(copy, depth, path, host_path, nl)
        cloned.append(copy)
        if slot is own:
            assert isinstance(copy, StructuralHeaderSlot)
            header = copy
    return cloned, header


def clone_graft_slots(
    view: Container | AoT,
    *,
    target_path: tuple[str, ...],
    host_path: tuple[str, ...],
    nl: str,
) -> list[Slot]:
    """Copy ``view``'s block, rebased to ``target_path``."""
    cloned, header = clone_subtree(view, target_path, host_path, nl)
    if header is not None:
        header.is_aot = False
    return cloned


def clone_aot_entry_layout(
    source: Container,
    *,
    path: tuple[str, ...],
    nl: str,
) -> tuple[StructuralHeaderSlot | None, list[KVSlot], list[Slot]]:
    """Copy a structural source as an AoT entry's header, body and blocks."""
    slots, header = clone_subtree(source, path, path, nl)
    if header is not None:
        header.is_aot = True
        slots.remove(header)
    return header, *split_subtree_slots(slots, len(path) + 1)
