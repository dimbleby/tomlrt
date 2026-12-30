"""Validate, isolate and copy inputs shared by mapping and sequence views.

Materialized views own their descendants. Factory storage, like plain
Python input, can also refer to views owned elsewhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from tomlrt import _array, _container, _inline_ops, _layout_ops
from tomlrt._errors import TOMLError
from tomlrt._kind import _Kind
from tomlrt._scalar import (
    ATOMIC_TYPES,
    CHECKED_SCALARS,
    PLAIN_SCALARS,
    SCALAR_TYPES,
    deepcopy_payload,
    is_scalar,
    validate_scalar,
)
from tomlrt._typecheck import _mapping_items, _require_mapping, _validate_key
from tomlrt._values import ScalarValue
from tomlrt._view import View, contains, is_inline_value

if TYPE_CHECKING:
    from tomlrt._container import TomlInput
    from tomlrt._slots import KVSlot
    from tomlrt._values import CommaItem, Scalar, Value


def validate_input(
    v: object,
    *,
    inline_only: bool,
    key: str | None = None,
    inline_kind: Literal["array", "table"] = "table",
) -> None:
    """Validate a value recursively for an inline or section context.

    ``key`` names the entry ``v`` is bound to, if it has one. The
    recursion passes each child's own key, so a rejection deep inside a
    nested mapping still reports where it came from. Types TOML cannot
    represent are named in the terminal branch rather than tested for up
    front, so the accepting paths never pay for them.

    A view that owns slots or an inline value was validated when it was
    built, so only a factory's contents are walked.

    The scalar arms are spelled out rather than delegated to
    `is_scalar` + `validate_scalar`: splitting the ladder where
    behaviour actually differs classifies and checks in one pass.
    """
    if isinstance(v, PLAIN_SCALARS):
        return
    if isinstance(v, CHECKED_SCALARS):
        validate_scalar(v)
        return
    if isinstance(v, _array.AoT):
        if inline_only:
            msg = f"cannot store an array-of-tables inside an inline {inline_kind}"
            raise TOMLError(msg)
        if not v._needs_layout:  # noqa: SLF001
            return
        for entry in v:
            mapping = _require_mapping(entry, label="AoT entry")
            validate_mapping_items(mapping, inline_only=False)
        return
    # Before the mapping arms: a list is never a mapping, and asking a
    # concrete type is far cheaper than asking the `Mapping` ABC.
    if isinstance(v, _array.Array):
        return
    if isinstance(v, list):
        for child in v:
            validate_input(child, inline_only=True, inline_kind="array")
        return
    if isinstance(v, _container.Container):
        if inline_only and not v._inline:  # noqa: SLF001
            msg = "cannot store a section-style table inside an inline-style table"
            raise TOMLError(msg)
        if v._needs_layout:  # noqa: SLF001
            validate_mapping_items(v, inline_only=v._inline)  # noqa: SLF001
        return
    if isinstance(v, Mapping):
        validate_mapping_items(v, inline_only=True)
        return
    raise TypeError(unrepresentable_message(v, key))


def validate_mapping_items(mapping: Mapping[Any, object], *, inline_only: bool) -> None:
    """Validate each mapping key and its value in one pass."""
    for raw_key, value in _mapping_items(mapping):
        key = _validate_key(raw_key)
        validate_input(value, inline_only=inline_only, key=key)


def unrepresentable_message(v: object, key: str | None) -> str:
    """Explain why ``v`` cannot be stored, naming ``key`` when known."""
    at = f" to TOML key {key!r}" if key is not None else ""
    if isinstance(v, tuple):
        return f"cannot assign tuple{at}; use a list"
    if isinstance(v, (bytes, bytearray)):
        return f"cannot assign bytes{at}; use a string"
    return f"cannot convert {type(v).__name__} to a TOML value"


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
    factory = isinstance(value, View)
    if isinstance(value, View) and not value._needs_layout:  # noqa: SLF001
        return copy_input(value) if contains(value, site) else value
    if isinstance(value, list):
        items: list[Any] = [snapshot(child, site) for child in value]
        if not factory:
            return items
        list.__setitem__(value, slice(None), items)
        return value
    entries = {key: snapshot(child, site) for key, child in _mapping_items(value)}
    if not factory:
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
    if (
        isinstance(value, (_container.Container, _array.AoT))
        and value._layout_root is not None  # noqa: SLF001
        and not value._inline  # noqa: SLF001
    ):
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


def detached_inline_value(v: _container.Container | _array.Array) -> Value | None:
    """An independent copy of ``v``'s backing inline value, if it has one.

    An inline root or an `Array` owns its value outright. A dotted
    navigator — the ``a`` in ``{a.b = 1}`` — owns a slice of its
    outermost table's value, and that slice is extracted here. A factory
    has no value yet, so callers build one from its items instead.
    """
    if v._value is not None:  # noqa: SLF001
        return v._value.clone()  # noqa: SLF001
    # Arrays always own a value, so only a Table reaches here.
    if v._kind is _Kind.INLINE_DOTTED_INNER:  # noqa: SLF001
        return _inline_ops.copy_dotted_table(v)
    return None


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
