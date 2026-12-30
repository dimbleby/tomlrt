"""Build inline syntax from Python input.

Document planning validates as it goes and copies syntax alone. Editing
starts with validated input and builds live views alongside the syntax,
adopting free views rather than copying them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from tomlrt import _array, _container
from tomlrt._errors import TOMLError
from tomlrt._inline_ops import detached_inline_value
from tomlrt._input import unrepresentable_message
from tomlrt._kind import _Kind
from tomlrt._scalar import scalar_node
from tomlrt._typecheck import _mapping_items, _validate_key
from tomlrt._values import (
    ArrayItem,
    ArrayValue,
    InlineTableEntry,
    InlineTableValue,
    make_keyparts,
    retarget_value_newlines,
)
from tomlrt._view import is_inline_value, is_section, retarget_views

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tomlrt._container import DecodedValue, Document, TomlInput
    from tomlrt._values import Value


def build_value(v: object, nl: str, key: str | None = None) -> Value:
    """Validate and build syntax alone, preserving any existing inline layout."""
    node = scalar_node(v)
    if node is not None:
        return node
    if isinstance(v, _array.AoT):
        msg = "cannot store an array-of-tables inside an inline table"
        raise TOMLError(msg)
    if is_section(v):
        msg = "cannot store a section-style table inside an inline-style table"
        raise TOMLError(msg)
    own = (
        detached_inline_value(v)
        if isinstance(v, (_array.Array, _container.Table))
        else None
    )
    if own is not None:
        retarget_value_newlines(own, nl)
        return own
    if isinstance(v, list):
        value: ArrayValue | InlineTableValue = ArrayValue(
            [ArrayItem(build_value(sub, nl), ", ") for sub in v]
        )
    elif isinstance(v, Mapping):
        items = [(_validate_key(raw_key), sub) for raw_key, sub in _mapping_items(v)]
        entries: list[InlineTableEntry] = []
        for child_key, sub in items:
            key_path = (child_key,)
            entries.append(
                InlineTableEntry(
                    build_value(sub, nl, child_key),
                    make_keyparts(key_path),
                    (),
                    key_path,
                    " ",
                    " ",
                    ", ",
                )
            )
        value = InlineTableValue(entries)
    else:
        raise TypeError(unrepresentable_message(v, key))
    value.end_single_line()
    return value


def build_live_value(
    v: TomlInput,
    layout_root: Document | None,
    host: _container.Container | _array.Array | None,
    name: str | None = None,
) -> tuple[Value, DecodedValue]:
    """Synthesise validated input at a binding in the captured destination document.

    Retain ``layout_root`` across child conversions: user mapping and time
    zone hooks can reattach the host while an unpublished subtree is being built.
    """
    node = scalar_node(v)
    if node is not None:
        return node, node.value
    parent = host if isinstance(host, _container.Container) else None
    cst: Value
    view: _array.Array | _container.Container
    if is_inline_value(v) and not (
        isinstance(v, _container.Container) and v._kind is _Kind.INLINE_FACTORY  # noqa: SLF001
    ):
        adoptable = v._layout_root is None and v._host is None  # noqa: SLF001
        value = v._value if adoptable else detached_inline_value(v)  # noqa: SLF001
        assert value is not None
        _retarget_to_doc(value, layout_root)
        if not adoptable:
            from tomlrt._build import _decode_value  # noqa: PLC0415

            return value, _decode_value(value, layout_root, host, name)
        v._name = name or ""  # noqa: SLF001
        retarget_views(v, layout_root)
        cst, view = value, v
    elif isinstance(v, (dict, Mapping)):
        cst, view = _populate_inline_table(
            v if isinstance(v, _container.Container) else _container.Table(),
            list(_mapping_items(v)),
            layout_root=layout_root,
            parent=parent,
            name=name,
        )
    else:
        assert isinstance(v, list), "validated inline value expected"
        val = ArrayValue()
        arr = _array.Array._view(val, layout_root, name)  # noqa: SLF001
        fill_inline_array(arr, v, layout_root)
        cst, view = val, arr
    # An array occurrence is claimed only once its contents have been built.
    view._host = host  # noqa: SLF001
    return cst, view


def _retarget_to_doc(val: Value, layout_root: Document | None) -> None:
    r"""Retarget ``val``'s baked-in newlines to ``layout_root``'s line ending.

    Called whenever pre-existing inline CST is dragged into a
    destination doc. Without this, cross-document grafts and unattached
    ``Array(multiline=True)`` factories can dump mixed ``\n`` /
    ``\r\n`` newlines.
    """
    if layout_root is not None:
        retarget_value_newlines(val, layout_root._newline)  # noqa: SLF001


def _populate_inline_table(
    table: _container.Container,
    items: Sequence[tuple[str, TomlInput]],
    *,
    layout_root: Document | None,
    parent: _container.Container | None,
    name: str | None,
) -> tuple[InlineTableValue, _container.Container]:
    """Wire ``table`` as an inline view and populate its entries.

    The live-attach path passes a user-supplied ``Table.inline()`` so
    identity is preserved; the plain-Mapping synth path passes a fresh
    ``Table()``. Entries use canonical single-line spacing.
    """
    val = InlineTableValue()
    # Pending inputs are held by ``items``; publish only synthesized children.
    dict.clear(table)
    table._wire(  # noqa: SLF001
        layout_root=layout_root, parent=parent, name=name
    )
    table._inline = True  # noqa: SLF001
    table._value = val  # noqa: SLF001

    for k, sub in items:
        sub_cst, sub_dec = build_live_value(sub, layout_root, table, k)
        key_path = (k,)
        entry = InlineTableEntry(
            sub_cst,
            make_keyparts(key_path),
            (),
            key_path,
            " ",
            " ",
            ", ",
        )
        val.items.append(entry)
        val.record_entry(entry)
        dict.__setitem__(table, k, sub_dec)
    val.end_single_line()
    return val, table


def fill_inline_array(
    arr: _array.Array,
    items: Sequence[TomlInput],
    layout_root: Document | None,
) -> None:
    """Append ``items`` to ``arr`` and to the `ArrayValue` behind it.

    ``arr`` is already a view over the value to fill; the items are laid
    out with canonical single-line spacing.
    """
    val = arr._value  # noqa: SLF001
    for sub in items:
        sub_cst, sub_dec = build_live_value(sub, layout_root, arr)
        val.items.append(ArrayItem(sub_cst, ", "))
        list.append(arr, sub_dec)
    val.end_single_line()
