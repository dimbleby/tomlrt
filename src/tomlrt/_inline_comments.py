"""Comment side-channel views for inline tables, keyed by direct leaf key.

All read / write plumbing lives in `_comma_comments`; this module supplies
only leaf-key resolution and the multi-line promotion policy.

A leaf is exposed only when it names exactly one physical entry. A
dotted-prefix leaf (``a`` in ``{a.b = 1, a.c = 2}``) names no single
entry and is absent here — descend with ``t["a"].comments["b"]``,
mirroring how ``doc.comments`` skips ``a`` for a top-level ``a.b = 1``.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if sys.version_info >= (3, 12):
    from typing import override  # pragma: no cover -- Python >= 3.12
else:  # pragma: no cover -- backport for Python < 3.12
    from typing_extensions import override

from tomlrt._comma_comments import (
    CommaCommentAdapter,
)
from tomlrt._inline_ops import (
    _inline_location,
    ensure_inline_multiline,
)
from tomlrt._values import InlineTableEntry

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tomlrt._container import Container
    from tomlrt._values import InlineTableValue


class _InlineAdapter(CommaCommentAdapter[str, InlineTableEntry]):
    __slots__ = ("_c",)

    def __init__(self, container: Container) -> None:
        self._c = container

    @override
    def value(self) -> InlineTableValue:
        _, iv, _ = _inline_location(self._c)
        return iv

    @override
    def resolve(self, key: object) -> int | None:
        if not isinstance(key, str) or self._c._needs_layout:  # noqa: SLF001
            return None
        _, iv, prefix = _inline_location(self._c)
        found = iv.find_entry((*prefix, key))
        return None if found is None else found[0]

    @override
    def ensure_value(self, key: str, *, materialize: bool) -> bool:
        return self._c._prepare_comment_write(key, materialize=materialize)  # noqa: SLF001

    @override
    def promote(self) -> None:
        ensure_inline_multiline(self._c)

    @override
    def newline(self) -> str:
        return self._c._doc_newline  # noqa: SLF001

    @override
    def indexed_candidates(self) -> Iterator[tuple[str, int]]:
        if self._c._needs_layout:  # noqa: SLF001
            return
        _, iv, prefix = _inline_location(self._c)
        plen = len(prefix)
        for i, e in enumerate(iv.items):
            kp = e.key_path
            if len(kp) != plen + 1 or kp[:plen] != prefix:
                continue
            yield kp[plen], i


__all__ = ["_InlineAdapter"]
