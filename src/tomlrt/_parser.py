"""Hand-written recursive-descent parser.

Walks source via `_Scanner`, streaming slots into the document and
validating declarations against the logical views as they are opened.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tomlrt._array import Array
from tomlrt._build import (
    _apply_header,
    _apply_kv,
    _finish_document,
    _inline_target,
    _inline_view,
)
from tomlrt._container import Document
from tomlrt._scanner import _Scanner
from tomlrt._slots import _ORDER_GAP, KVSlot, StructuralHeaderSlot
from tomlrt._trivia import leading_has_blank_line, split_eol_section
from tomlrt._values import (
    ArrayItem,
    ArrayValue,
    InlineTableEntry,
    InlineTableValue,
)

if TYPE_CHECKING:
    from tomlrt._container import Container, DecodedValue
    from tomlrt._slots import Slot
    from tomlrt._values import CommaItem, Value


class _Parser:
    __slots__ = ("_doc", "_error", "_host", "_next_order", "_sc")

    _MAX_VALUE_DEPTH = 100

    def __init__(self, src: str) -> None:
        self._sc = _Scanner(src)
        self._error = self._sc.error
        self._doc = Document()
        self._host: Container = self._doc
        self._next_order = _ORDER_GAP

    def parse(self) -> Document:
        trailing = ""
        sc = self._sc
        src = sc.src
        end = sc.end
        doc = self._doc
        # The document's most recent inter-section gap is the one that
        # decides ``section_blank_separated``, so keep the gap itself
        # and classify it once at the end rather than at every header.
        latest_section_gap: str | None = None
        seen_header = False
        prev: Slot | None = None

        while sc.pos < end:
            leading = sc.scan_trivia()
            pos = sc.pos
            if pos >= end:
                trailing = leading
                break

            ch = src[pos]
            slot: Slot
            if ch == "[":
                slot = self._parse_header(leading)
                if seen_header:
                    latest_section_gap = leading
                seen_header = True
            elif ch == "\r":
                msg = "stray carriage return"
                raise sc.error(msg)
            else:
                slot = self._parse_key_value(leading)
            slot._prev = prev  # noqa: SLF001
            if prev is not None:
                prev._next = slot  # noqa: SLF001
            else:
                doc._head = slot  # noqa: SLF001
            prev = slot

        doc._tail = prev  # noqa: SLF001
        _finish_document(
            doc,
            trailing=trailing,
            newline=sc.detected_newline(),
            section_blank_separated=(
                latest_section_gap is None or leading_has_blank_line(latest_section_gap)
            ),
        )
        return doc

    def _parse_header(self, leading: str) -> StructuralHeaderSlot:
        """Parse a ``[a.b]`` / ``[[a.b]]`` header.

        Precondition: cursor is at ``[``.
        """
        sc = self._sc
        src = sc.src
        header_at = sc.pos
        if src.startswith("[[", sc.pos):
            sc.pos += 2
            is_aot = True
            closer, what = "]]", "array-of-tables"
        else:
            sc.pos += 1
            is_aot = False
            closer, what = "]", "table"

        inner_pre = sc.scan_inline_ws_text()
        key_parts, key_seps, inner_post, path = sc.scan_key()

        if not src.startswith(closer, sc.pos):
            msg = f"expected {closer!r} to close {what} header"
            raise sc.error(msg)
        sc.pos += len(closer)

        eol = sc.scan_eol()
        slot = StructuralHeaderSlot(
            leading,
            eol,
            key_parts,
            key_seps,
            path,
            inner_pre,
            inner_post,
            is_aot,
            False,  # noqa: FBT003
        )
        slot._order = self._next_order  # noqa: SLF001
        self._next_order += _ORDER_GAP
        self._host = _apply_header(self._doc, slot, self._error, header_at)
        return slot

    def _parse_key_value(self, leading: str) -> KVSlot:
        """Parse a ``key = value`` line.

        Precondition: cursor is at the start of the key.
        """
        sc = self._sc
        key_at = sc.pos
        key_parts, key_seps, pre_eq, key_path = sc.scan_key()
        src = sc.src
        pos = sc.pos
        if pos >= sc.end or src[pos] != "=":
            ch = src[pos] if pos < sc.end else ""
            msg = f"expected '=' after key, got {ch!r}"
            raise sc.error(msg)
        sc.pos = pos + 1
        post_eq = sc.scan_inline_ws_text()
        host = self._host
        value, decoded = self._parse_value(host, key_path, 0)
        eol = sc.scan_eol()

        slot = KVSlot(
            leading,
            eol,
            host._path,  # noqa: SLF001
            key_parts,
            key_seps,
            key_path,
            pre_eq,
            post_eq,
            value,
        )
        slot._order = self._next_order  # noqa: SLF001
        self._next_order += _ORDER_GAP
        _apply_kv(slot, host, self._error, key_at, decoded)
        return slot

    def _parse_value(
        self, host: Container | Array, path: tuple[str, ...], depth: int
    ) -> tuple[Value, DecodedValue]:
        """Build the physical value and its logical view together."""
        sc = self._sc
        pos = sc.pos
        src, end = sc.src, sc.end
        ch = src[pos] if pos < end else ""
        if ch not in ("[", "{"):
            scalar = sc.scan_string() if ch in {'"', "'"} else sc.scan_value_atom()
            return scalar, scalar.value
        if depth >= self._MAX_VALUE_DEPTH:
            msg = f"value nesting exceeds maximum depth ({self._MAX_VALUE_DEPTH})"
            raise sc.error(msg)

        sc.pos = pos + 1
        opening = sc.scan_trivia()
        depth += 1
        if ch == "[":
            array_node = ArrayValue(None, opening)
            name = path[-1] if path else None
            array = Array._view(array_node, self._doc, name, host)  # noqa: SLF001
            while sc.pos >= end or src[sc.pos] != "]":
                value, decoded = self._parse_value(array, (), depth)
                item = ArrayItem(value)
                self._finish_gap(item, "]")
                array_node.items.append(item)
                list.append(array, decoded)
            sc.pos += 1
            return array_node, array

        table_node = InlineTableValue(None, opening)
        table = _inline_view(table_node, self._doc, host, path)
        while sc.pos >= end or src[sc.pos] != "}":
            key_at = sc.pos
            key_parts, key_seps, pre_eq, key_path = sc.scan_key()
            target = _inline_target(table, key_path, self._error, key_at)
            ch = src[sc.pos] if sc.pos < end else ""
            if ch != "=":
                msg = f"expected '=' in inline table, got {ch!r}"
                raise sc.error(msg)
            sc.pos += 1
            post_eq = sc.scan_inline_ws_text()
            value, decoded = self._parse_value(target, key_path[-1:], depth)
            entry = InlineTableEntry(
                value, key_parts, key_seps, key_path, pre_eq, post_eq
            )
            self._finish_gap(entry, "}")
            table_node.items.append(entry)
            table_node.record_entry(entry)
            dict.__setitem__(target, key_path[-1], decoded)
        sc.pos += 1
        return table_node, table

    def _finish_gap(self, item: CommaItem, closer: str) -> None:
        """Read one outgoing gap, leaving the closing bracket for the caller."""
        sc = self._sc
        src, end = sc.src, sc.end
        ch = src[sc.pos] if sc.pos < end else ""
        if ch != "," and ch != closer:
            item.before = sc.scan_trivia()
            ch = src[sc.pos] if sc.pos < end else ""
        if ch == ",":
            sc.pos += 1
            item.has_comma = True
            item.after, item.following = split_eol_section(sc.scan_trivia())
        elif ch == closer:
            item.before, item.following = split_eol_section(item.before)
        else:
            kind = "array" if closer == "]" else "inline table"
            msg = f"expected ',' or {closer!r} in {kind}, got {ch!r}"
            raise sc.error(msg)


__all__ = ["_Parser"]
