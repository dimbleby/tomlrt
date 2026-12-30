"""Copy views, isolate edit inputs and export independent Python data.

Materialized views own their descendants. Factory storage, like plain
Python input, can also refer to views owned elsewhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from tomlrt import _array, _container, _layout_ops
from tomlrt._inline_ops import detached_inline_value
from tomlrt._scalar import (
    ATOMIC_TYPES,
    SCALAR_TYPES,
    deepcopy_payload,
    is_scalar,
)
from tomlrt._typecheck import _mapping_items
from tomlrt._values import ScalarValue
from tomlrt._view import View, contains, is_inline_value, is_structural

if TYPE_CHECKING:
    from tomlrt._container import TomlInput
    from tomlrt._slots import KVSlot
    from tomlrt._values import CommaItem, Scalar


def independent_of(value: TomlInput, site: View) -> TomlInput:
    """``value``, or a copy if it holds ``site`` and ``site`` is detached.

    A table has one place, so storing the original would take the table being
    written to out of ``value``.
    """
    doc = site._layout_root  # noqa: SLF001
    detached = doc is None or doc._detached_root is not None  # noqa: SLF001
    return copy_input(value) if detached and _holds(value, site) else value


def _holds(value: TomlInput, site: View) -> bool:
    """Whether validated ``value`` contains ``site``."""
    if value is site:
        return True
    if isinstance(value, SCALAR_TYPES):
        return False
    if isinstance(value, View) and value._layout_root is not None:  # noqa: SLF001
        return contains(value, site)
    if isinstance(value, list):
        for child in value:
            if _holds(child, site):
                return True
    else:
        for _, child in _mapping_items(value):
            if _holds(child, site):
                return True
    return False


def snapshot(value: TomlInput, site: _container.Container | _array.AoT) -> TomlInput:
    """``value``, but with a copy of each table in it that contains ``site``.

    An edit at ``site`` changes only those: it can detach other tables,
    but leaves them whole. A factory is updated in place, to stay live.
    Plain mappings and lists are read here too, before the edit begins.
    """
    if isinstance(value, SCALAR_TYPES):
        return value
    factory = value if isinstance(value, View) else None
    if factory is not None and not factory._needs_layout:  # noqa: SLF001
        return copy_input(value) if contains(factory, site) else value
    if isinstance(value, list):
        items: list[Any] = [snapshot(child, site) for child in value]
        if factory is None:
            return items
        list.__setitem__(value, slice(None), items)
        return value
    entries = {key: snapshot(child, site) for key, child in _mapping_items(value)}
    if factory is None:
        return entries
    assert isinstance(value, _container.Container)
    dict.update(value, entries)
    return value


def copy_input(value: TomlInput) -> TomlInput:
    """Copy validated input but not its scalars, creating no new layout."""
    if is_scalar(value):
        return value
    if is_inline_value(value):
        cst = detached_inline_value(value)
        if cst is not None:
            from tomlrt._build import _decode_value  # noqa: PLC0415

            cloned = _decode_value(cst, None, None)
            assert isinstance(cloned, (_container.Table, _array.Array))
            return cloned
    if is_structural(value) and value._layout_root is not None:  # noqa: SLF001
        return clone_private_layout(value)
    if isinstance(value, _container.Container):
        table = (
            _container.Table.inline() if value._inline else _container.Table.section()  # noqa: SLF001
        )
        for key, child in _mapping_items(value):
            dict.__setitem__(table, key, copy_input(child))
        return table
    if isinstance(value, _array.AoT):
        aot = _array.AoT()
        for original in value:
            entry = copy_input(original)
            assert isinstance(entry, _container.Table)
            list.append(aot, entry)
        return aot
    if isinstance(value, Mapping):
        return {key: copy_input(child) for key, child in _mapping_items(value)}
    assert isinstance(value, list), "validated compound input expected"
    return [copy_input(child) for child in value]


def clone_private_layout(
    value: _container.Container | _array.AoT,
) -> _container.Table | _array.AoT:
    """Copy structural layout into a private holder without taking its source."""
    holder = _layout_ops.private_holder(value._attached_doc)  # noqa: SLF001
    _layout_ops.install_layout(holder, "", value, move=False)
    result = dict.__getitem__(holder, "")
    assert isinstance(result, (_container.Table, _array.AoT))
    holder._detached_root = result  # noqa: SLF001
    return result


def to_python(v: object, memo: dict[int, object]) -> object:
    """Export independent plain data from views and unmaterialized payloads."""
    if isinstance(v, (dict, Mapping)):
        return {
            key: value if type(value) in ATOMIC_TYPES else to_python(value, memo)
            for key, value in _mapping_items(v)
        }
    if isinstance(v, list):
        return [x if type(x) in ATOMIC_TYPES else to_python(x, memo) for x in v]
    return deepcopy_payload(v, memo) if is_scalar(v) else v


def replace_payload(holder: KVSlot | CommaItem, payload: Scalar) -> None:
    """Give ``holder`` its own scalar node, spelled as before."""
    assert isinstance(holder.value, ScalarValue)
    holder.value = ScalarValue(holder.value.lexeme, payload)
