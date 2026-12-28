"""Replace selected items in arrays and arrays of tables."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Sequence

_T = TypeVar("_T")


def replacement_indices(
    items: Sequence[_T], indices: range, values: Sequence[_T]
) -> list[tuple[int, int]]:
    """Source offsets and destination indices of non-self replacement pairs."""
    return [
        (offset, index)
        for offset, (index, value) in enumerate(zip(indices, values, strict=False))
        if items[index] is not value
    ]


def replace_range(items: list[_T], indices: range, values: Sequence[_T]) -> None:
    """Write ``values`` into ``items`` at already-normalised ``indices``."""
    if indices.step == 1:
        list.__setitem__(items, slice(indices.start, indices.stop), values)
    else:
        for idx, value in zip(indices, values, strict=True):
            list.__setitem__(items, idx, value)
