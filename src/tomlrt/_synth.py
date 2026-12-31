"""Synthesize section bodies in document order from Python mappings.

Reserve a body's position before visiting its keys. Descendant blocks
then follow it even when a later key adds another line to the body.
Read inputs in mapping order, deferring layout copies until validation
is complete. Only Document construction needs to recover mapping order.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from tomlrt._array import AoT, Array
from tomlrt._build import _assemble_document
from tomlrt._container import (
    DEFAULT_NEWLINE,
    Container,
    Document,
    _is_inline_table,
    _reorder_dict_storage,
)
from tomlrt._inline_synth import build_value
from tomlrt._kind import _Kind
from tomlrt._layout import (
    clone_aot_entry_layout,
    clone_graft_slots,
    extract_subtree_slots,
    has_dotted_kvs,
    has_extractable_layout,
    split_subtree_slots,
)
from tomlrt._scalar import SCALAR_TYPES, scalar_node
from tomlrt._slots import (
    KVSlot,
    ensure_terminator,
    retarget_separator,
    stitch_run,
    synthetic_header,
)
from tomlrt._typecheck import _mapping_items, _require_mapping, _validate_key
from tomlrt._values import EmptyAoTValue, make_keyparts
from tomlrt._view import is_section

if TYPE_CHECKING:
    from tomlrt._slots import Slot, StructuralHeaderSlot
    from tomlrt._values import Value


def _wants_section(v: object) -> bool:
    """Plain mappings become sections unless explicitly inline or scalar."""
    if not isinstance(v, dict):
        return isinstance(v, Mapping) and not isinstance(v, SCALAR_TYPES)
    return not _is_inline_table(v)


def _aot_entries(v: list[object]) -> list[Mapping[Any, object]] | None:
    """An explicit AoT or a nonempty plain list of section-shaped mappings."""
    if isinstance(v, AoT):
        return list(v)
    if isinstance(v, Array) or not v:
        return None
    entries: list[Mapping[Any, object]] = []
    for item in v:
        if not _wants_section(item):
            return None
        assert isinstance(item, Mapping)
        entries.append(item)
    return entries


class _Body:
    """One position in the output, including any header it turns out to need."""

    __slots__ = ("header", "values")

    def __init__(self) -> None:
        self.header: StructuralHeaderSlot | None = None
        self.values: list[KVSlot | _Graft] = []


class _Graft:
    """A deferred copy may contribute both dotted lines and later blocks."""

    __slots__ = ("blocks", "path", "source")

    def __init__(self, source: Container | AoT, path: tuple[str, ...]) -> None:
        self.source = source
        self.path = path
        self.blocks: list[Slot] | None = None

    def clone(self, nl: str, *, dotted: bool) -> list[KVSlot]:
        slots = clone_graft_slots(
            self.source, target_path=self.path, host_depth=len(self.path) - 1, nl=nl
        )
        body, self.blocks = split_subtree_slots(slots, len(self.path))
        if isinstance(self.source, Document):
            self.blocks.insert(0, synthetic_header(self.path, "", nl))
        if bool(body) != dotted or not (body or self.blocks):
            msg = "source layout changed during synthesis"
            raise ValueError(msg)
        return body


class _Builder:
    __slots__ = ("chunks", "nl", "repairs")

    def __init__(self, data: Mapping[str, object], nl: str, *, building: bool) -> None:
        _require_mapping(data, label="Document data argument")
        self.nl = nl
        self.chunks: list[_Body | _Graft | tuple[Container, tuple[str, ...]]] = []
        self.repairs: list[tuple[StructuralHeaderSlot | None, list[str]]] | None = (
            [] if building else None
        )
        self.section(data, ())

    def section(
        self, data: Mapping[Any, object], path: tuple[str, ...], *, entry: bool = False
    ) -> None:
        body = _Body()
        self.chunks.append(body)
        start = len(self.chunks)
        keys: list[str] | None = [] if self.repairs is not None else None
        reorder = False
        nl = self.nl
        for raw_key, raw in _mapping_items(data):
            key = _validate_key(raw_key)
            if keys is not None:
                keys.append(key)
            before = len(self.chunks)
            value: Value | _Graft | None = scalar_node(raw)
            if value is None:
                value = self.compound((*path, key), raw)
                if value is None:
                    continue
            if before != start:
                reorder = True
            if isinstance(value, _Graft):
                body.values.append(value)
                continue
            key_path = (key,)
            body.values.append(
                KVSlot(
                    "",
                    nl,
                    len(path),
                    make_keyparts(key_path),
                    (),
                    key_path,
                    " ",
                    " ",
                    value,
                )
            )
        if entry or (path and (body.values or len(self.chunks) == start)):
            body.header = synthetic_header(path, "", nl, opens_entry=entry)
        # A displaced key implies a body, hence a header (except at root).
        if reorder and keys is not None:
            assert self.repairs is not None
            self.repairs.append((body.header, keys))

    def compound(self, path: tuple[str, ...], raw: object) -> Value | _Graft | None:
        """Reserve child blocks, or return a value for the enclosing body."""
        if isinstance(raw, list):
            entries = _aot_entries(raw)
            if entries is None:
                return build_value(raw, self.nl, path[-1])
            if not entries:
                return EmptyAoTValue()
            if isinstance(raw, AoT) and raw._layout_root is not None:  # noqa: SLF001
                self.chunks.append(_Graft(raw, path))
            else:
                for item in entries:
                    if is_section(item) and item._layout_root is not None:  # noqa: SLF001
                        self.chunks.append((item, path))
                    else:
                        self.section(item, path, entry=True)
        elif not _wants_section(raw):
            return build_value(raw, self.nl, path[-1])
        elif isinstance(raw, Container) and raw._layout_root is not None:  # noqa: SLF001
            graft = _Graft(raw, path)
            self.chunks.append(graft)
            if raw._kind is _Kind.IMPLICIT_SECTION and has_dotted_kvs(raw):  # noqa: SLF001
                return graft
        else:
            assert isinstance(raw, Mapping)
            self.section(raw, path)
        return None

    def slots(self) -> list[Slot]:
        out: list[Slot] = []
        ends: list[Slot] = []
        nl = self.nl
        for chunk in self.chunks:
            if isinstance(chunk, _Body):
                if chunk.header is not None:
                    chunk.header.leading = nl if out else ""
                    out.append(chunk.header)
                for item in chunk.values:
                    if isinstance(item, KVSlot):
                        out.append(item)
                    else:
                        out.extend(item.clone(nl, dotted=True))
                        ends.append(out[-1])
            elif isinstance(chunk, _Graft):
                if chunk.blocks is None:
                    chunk.clone(nl, dotted=False)
                if chunk.blocks:
                    retarget_separator(chunk.blocks[0], nl if out else "")
                    out.extend(chunk.blocks)
                    ends.append(out[-1])
            else:
                source, path = chunk
                header, body, blocks = clone_aot_entry_layout(source, path=path, nl=nl)
                if header is None:
                    header = synthetic_header(path, "", nl, opens_entry=True)
                if self.repairs is not None:
                    self.repairs.append((header, list(source)))
                retarget_separator(header, nl if out else "")
                out.append(header)
                out.extend(body)
                out.extend(blocks)
                ends.append(header)
                if body:
                    ends.append(body[-1])
                if blocks:
                    ends.append(blocks[-1])
        # Only a source's final line can lack a newline. Splitting a
        # graft can leave that line at the end of any of its regions.
        for end in ends:
            if end is not out[-1]:
                ensure_terminator(end, nl)
        return out


def populate(doc: Document, data: Mapping[str, object]) -> None:
    """Populate ``doc`` from ``data``."""
    nl = doc._newline  # noqa: SLF001
    builder = _Builder(data, nl, building=True)
    slots = builder.slots()
    stitch_run(None, slots, None)
    _assemble_document(
        doc,
        slots,
        trailing="",
        newline=nl,
        section_blank_separated=doc._section_blank_separated,  # noqa: SLF001
    )
    assert builder.repairs is not None
    for header, keys in builder.repairs:
        container = doc if header is None else header.container
        assert container is not None
        _reorder_dict_storage(container, keys)


def render_mapping(data: Mapping[str, object]) -> str:
    """Render synthesized or extracted slots without building document views."""
    if has_extractable_layout(data):
        slots, preamble = extract_subtree_slots(data)
    else:
        slots = _Builder(data, DEFAULT_NEWLINE, building=False).slots()
        preamble = ""
    out = [preamble]
    for slot in slots:
        slot.render_into(out)
    return "".join(out)


__all__ = ["populate", "render_mapping"]
