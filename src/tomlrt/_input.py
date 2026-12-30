"""Check whether Python inputs can be stored in a given TOML context."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from tomlrt._errors import TOMLError
from tomlrt._scalar import (
    CHECKED_SCALARS,
    PLAIN_SCALARS,
    validate_scalar,
)
from tomlrt._typecheck import _mapping_items, _require_mapping, _validate_key
from tomlrt._view import View, is_aot, is_container

if TYPE_CHECKING:
    from tomlrt._array import AoT
    from tomlrt._container import Container


def inline_error(value: Container | AoT, key: str | None) -> TOMLError:
    """A rejected structural child is keyed in a table, unkeyed in an array."""
    if isinstance(value, list):
        child = "an array-of-tables"
        host = "inline array" if key is None else "inline table"
    else:
        child = "a section-style table"
        host = "inline array" if key is None else "inline-style table"
    return TOMLError(f"cannot store {child} inside an {host}")


def validate_input(
    v: object,
    *,
    inline_only: bool,
    key: str | None = None,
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
    if isinstance(v, list):
        if is_aot(v):
            if inline_only:
                raise inline_error(v, key)
            if v._needs_layout:  # noqa: SLF001
                for entry in v:
                    mapping = _require_mapping(entry, label="AoT entry")
                    validate_mapping_items(mapping, inline_only=False)
            return
        if not isinstance(v, View):
            for child in v:
                validate_input(child, inline_only=True)
        return
    if is_container(v):
        if inline_only and not v._inline:  # noqa: SLF001
            raise inline_error(v, key)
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
