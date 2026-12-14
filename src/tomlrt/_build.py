"""Build logical containers while parsing or replaying a trusted slot run.

Builds `Document`, `Table`, `Array`, and `AoT` views from a parsed
slot stream in doc-stream first-occurrence order. This is the one place
that derives implicit containers from slot paths.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tomlrt._array import AoT, Array
from tomlrt._comment_text import _split_preamble
from tomlrt._container import Container, Table, _reorder_dict_storage
from tomlrt._layout_ops import (
    _bind_aot,
    _clone_entry_slots,
    _file_dotted_kv_ordered,
    _note_header_chain,
    extract_subtree_slots,
    owned_slots,
)
from tomlrt._slots import KVSlot, StructuralHeaderSlot, stitch_run
from tomlrt._validator import (
    check_header,
    dotted_conflict,
    inline_key_conflict,
    key_conflict,
)
from tomlrt._values import (
    ArrayValue,
    EmptyAoTValue,
    InlineTableValue,
)

if TYPE_CHECKING:
    from tomlrt._container import DecodedValue, Document
    from tomlrt._slots import Slot
    from tomlrt._validator import ErrorBuilder
    from tomlrt._values import Value


def _build_containers(root: Container, slots: list[Slot]) -> None:
    """Walk ``slots`` and populate ``root`` and its descendants.

    The run is already linked, and its paths are known to be valid.
    Each KV's host is threaded through from the most recent header.
    """
    current_host = root
    for slot in slots:
        if isinstance(slot, StructuralHeaderSlot):
            current_host = _apply_header(root, slot)
        else:
            assert isinstance(slot, KVSlot)
            assert slot.host_path == current_host._path, (  # noqa: SLF001
                f"KV host_path {slot.host_path} != current section {current_host._path}"  # noqa: SLF001
            )
            _apply_kv(slot, current_host)


# ---------------------------------------------------------------------------
# Header handling
# ---------------------------------------------------------------------------


def _apply_header(
    root: Container,
    slot: StructuralHeaderSlot,
    error: ErrorBuilder | None = None,
    at: int = 0,
) -> Table:
    """Validate (when parsing) and open a table header or fresh AoT entry."""
    path = slot.key_path
    root_path = root._path  # noqa: SLF001
    assert path[: len(root_path)] == root_path
    parent = root
    for depth, name in enumerate(path[len(root_path) : -1], len(root_path) + 1):
        child = parent.get(name)
        if child is None:
            child = _make_table(parent, path[:depth])
            dict.__setitem__(parent, name, child)
        elif isinstance(child, AoT):
            child = child[-1]
        elif not isinstance(child, Table) or child._inline:  # noqa: SLF001
            assert error is not None
            joined = ".".join(path[:depth])
            msg = f"cannot use {joined!r} as a table: already defined as a value"
            raise error(msg, at=at)
        parent = child

    is_aot = slot.is_aot
    name = path[-1]
    existing = parent.get(name)
    if (
        error is not None
        and existing is not None
        and not (is_aot and isinstance(existing, AoT))
    ):
        check_header(existing, path, is_aot=is_aot, error=error, at=at)
    if not is_aot:
        if existing is None:
            table = _make_table(parent, path)
            dict.__setitem__(parent, name, table)
        else:
            assert isinstance(existing, Table)
            table = existing
    else:
        if existing is None:
            existing = AoT()
            _bind_aot(parent, name, existing)
            dict.__setitem__(parent, name, existing)
        assert isinstance(existing, AoT)
        table = _make_table(existing, path)
        list.append(existing, table)
    slot.container = table
    table._header = slot  # noqa: SLF001
    table._body_tail = slot  # noqa: SLF001
    table._dotted_kvs = None  # noqa: SLF001
    _note_header_chain(table, slot)
    return table


def _inline_target(
    table: Table, path: tuple[str, ...], error: ErrorBuilder | None = None, at: int = 0
) -> Table:
    """Resolve dotted prefixes without extending a literal inline table."""
    root = table
    for name in path[:-1]:
        child = table.get(name)
        if child is None:
            child = _make_table(table, (*table._path, name))  # noqa: SLF001
            child._inline = True  # noqa: SLF001
            dict.__setitem__(table, name, child)
        elif not isinstance(child, Table) or child._value is not None:  # noqa: SLF001
            assert error is not None
            depth = len(table._path) - len(root._path) + 1  # noqa: SLF001
            joined = ".".join(path[:depth])
            msg = f"inline-table key {joined!r} already defined as a value"
            raise error(msg, at=at)
        table = child
    if path[-1] in table:
        assert error is not None
        raise inline_key_conflict(table[path[-1]], path, error, at=at)
    return table


def _make_table(parent: Container | AoT, path: tuple[str, ...]) -> Table:
    table = Table()
    table._wire(  # noqa: SLF001
        layout_root=parent._layout_root,  # noqa: SLF001
        parent=parent,
        path=path,
    )
    return table


# ---------------------------------------------------------------------------
# KV slot handling
# ---------------------------------------------------------------------------


def _apply_kv(
    slot: KVSlot,
    host: Container,
    error: ErrorBuilder | None = None,
    at: int = 0,
    decoded: DecodedValue | None = None,
) -> None:
    """Validate (when parsing) and bind a KV into its current host."""
    path = slot.key_path
    target = host
    if len(path) > 1:
        target = _walk_dotted_kv(slot, host, error, at)
        # The parser resolves dotted hosts only after checking value syntax.
        if isinstance(decoded, (Container, Array)):
            decoded._host = target  # noqa: SLF001
    name = path[-1]
    if error is not None:
        assert decoded is not None
        if name in target:
            raise key_conflict(target[name], slot.host_path + path, error, at=at)
    else:
        assert name not in target
        assert host._body_tail is None or host._body_tail._order < slot._order  # noqa: SLF001
        decoded = _decode_value(slot.value, target._layout_root, target, name)  # noqa: SLF001
    host._body_tail = slot  # noqa: SLF001
    target._bindings[name] = slot  # noqa: SLF001
    dict.__setitem__(target, name, decoded)


def _walk_dotted_kv(
    slot: KVSlot, target: Container, error: ErrorBuilder | None, at: int
) -> Container:
    """Resolve and record dotted intermediates of a dotted KV's binding."""
    path = slot.key_path
    for depth, name in enumerate(path[:-1], 1):
        child = target.get(name)
        if child is None:
            child = _make_table(target, (*target._path, name))  # noqa: SLF001
            dict.__setitem__(target, name, child)
        elif error is not None:
            if isinstance(child, AoT) or (
                isinstance(child, Table) and child._header is not None  # noqa: SLF001
            ):
                raise dotted_conflict(child, slot.host_path, path, depth, error, at=at)
            if not isinstance(child, Table) or child._inline:  # noqa: SLF001
                joined = ".".join(slot.host_path + path[:depth])
                msg = f"key {joined!r} already defined as a value"
                raise error(msg, at=at)
        assert isinstance(child, Table)
        if error is None:
            _file_dotted_kv_ordered(child, slot)
        elif child._dotted_kvs is None:  # noqa: SLF001
            child._dotted_kvs = [slot]  # noqa: SLF001
        else:
            child._dotted_kvs.append(slot)  # noqa: SLF001
        target = child
    return target


# ---------------------------------------------------------------------------
# Value decoding
# ---------------------------------------------------------------------------


def _decode_value(
    value: Value,
    layout_root: Document | None,
    host: Container | Array | None,
    name: str | None = None,
) -> DecodedValue:
    """Decode a value at its keyed, array-element or detached binding."""
    if isinstance(value, ArrayValue):
        if isinstance(value, EmptyAoTValue):
            assert not value.items
            assert isinstance(host, Container)
            assert not host._inline  # noqa: SLF001
            assert name is not None
            aot = AoT()
            _bind_aot(host, name, aot)
            return aot
        arr = Array._view(value, layout_root, name, host)  # noqa: SLF001
        for item in value.items:
            list.append(arr, _decode_value(item.value, layout_root, arr, None))
        return arr
    if isinstance(value, InlineTableValue):
        table = _inline_view(value, layout_root, host, () if name is None else (name,))
        for entry in value.items:
            cur = _inline_target(table, entry.key_path)
            leaf = entry.key_path[-1]
            dict.__setitem__(
                cur, leaf, _decode_value(entry.value, layout_root, cur, leaf)
            )
        return table
    return value.value


def _inline_view(
    value: InlineTableValue,
    layout_root: Document | None,
    host: Container | Array | None,
    key_path: tuple[str, ...],
) -> Table:
    table = Table()
    table._wire(  # noqa: SLF001
        layout_root=layout_root,
        parent=host,
        path=host._path + key_path if isinstance(host, Container) else (),  # noqa: SLF001
    )
    table._inline = True  # noqa: SLF001
    table._value = value  # noqa: SLF001
    return table


def populate_extracted_document(doc: Document, src_table: Container) -> None:
    """Wire ``doc`` around a clone of ``src_table``'s subtree, re-rooted."""
    slots, promoted = extract_subtree_slots(src_table)
    root = src_table._layout_root  # noqa: SLF001
    assert root is not None
    if slots:
        slots[0].leading = promoted + slots[0].leading
    _assemble_document(
        doc,
        slots,
        trailing="" if slots else promoted,
        newline=root._newline,  # noqa: SLF001
        section_blank_separated=root._section_blank_separated,  # noqa: SLF001
    )


def populate_cloned_document(doc: Document, source: Document) -> None:
    """Clone a whole document's CST and its already-separated file envelope."""
    slots, _head = _clone_entry_slots(
        owned_slots(source),
        head_is_aot=False,
        src_prefix=(),
        target_prefix=(),
        dst_newline=None,
    )
    stitch_run(None, slots, None)
    _assemble_document(
        doc,
        slots,
        trailing=source._trailing,  # noqa: SLF001
        newline=source._newline,  # noqa: SLF001
        section_blank_separated=source._section_blank_separated,  # noqa: SLF001
        preamble=source._preamble,  # noqa: SLF001
    )
    keys = list(source)
    if list(doc) != keys:
        _reorder_dict_storage(doc, keys)


def _assemble_document(
    doc: Document,
    slots: list[Slot],
    *,
    trailing: str,
    newline: str,
    section_blank_separated: bool,
    preamble: str | None = None,
) -> None:
    """Wire ``doc`` around a linked slot run and build its views."""
    doc._head = slots[0] if slots else None  # noqa: SLF001
    doc._tail = slots[-1] if slots else None  # noqa: SLF001
    _finish_document(
        doc,
        trailing=trailing,
        newline=newline,
        section_blank_separated=section_blank_separated,
        preamble=preamble,
    )
    _build_containers(doc, slots)


def _finish_document(
    doc: Document,
    *,
    trailing: str,
    newline: str,
    section_blank_separated: bool,
    preamble: str | None = None,
) -> None:
    """Set the document's file-level trivia and split any opening preamble."""
    doc._trailing = trailing  # noqa: SLF001
    doc._newline = newline  # noqa: SLF001
    doc._section_blank_separated = section_blank_separated  # noqa: SLF001
    head = doc._head  # noqa: SLF001
    if preamble is not None:
        doc._preamble = preamble  # noqa: SLF001
    elif head is not None:
        preamble_text, rest = _split_preamble(head.leading)
        if preamble_text:
            doc._preamble = preamble_text  # noqa: SLF001
            head.leading = rest
    else:
        doc._preamble = trailing  # noqa: SLF001
        doc._trailing = ""  # noqa: SLF001


__all__ = [
    "populate_cloned_document",
    "populate_extracted_document",
]
