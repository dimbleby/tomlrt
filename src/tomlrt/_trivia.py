"""Source-preserving whitespace, newlines, and comments.

Trivia is verbatim source text -- inline whitespace, line terminators
and ``#`` comments -- hanging off slots and value nodes. With value
lexemes it captures every byte needed for exact round-trips, so it is
stored as a plain ``str`` and the helpers here are ordinary string
operations.
"""

from __future__ import annotations

from typing import Final

_WS: Final = " \t"


def split_line(line: str) -> tuple[str, str, str]:
    """Split one trivia line into ``(pre, comment, terminator)``.

    ``comment`` is the ``#``-to-end-of-line lexeme, empty when the line
    carries none; ``pre`` is whatever precedes it.
    """
    content = line.rstrip("\r\n")
    term = line[len(content) :]
    start = content.find("#")
    if start == -1:
        return content, "", term
    return content[:start], content[start:], term


def leading_has_blank_line(leading: str) -> bool:
    r"""Whether ``leading`` contains at least one blank complete line.

    A comment line does not count as blank: its terminating newline
    belongs to the comment. A trailing run with no terminator is not a
    line at all.
    """
    start = 0
    while (nl := leading.find("\n", start)) != -1:
        if leading.find("#", start, nl) == -1:
            return True
        start = nl + 1
    return False


def split_lines(t: str) -> list[str]:
    r"""Split ``t`` into lines, each keeping its terminator.

    Deliberately not ``str.splitlines``, which also breaks on other
    Unicode separators; trivia only ever breaks on ``\n``.
    """
    lines = [line + "\n" for line in t.split("\n")]
    last = lines.pop()[:-1]
    if last:
        lines.append(last)
    return lines


def retarget_newlines(t: str, target: str) -> str:
    """Rewrite every line terminator in ``t`` to ``target``.

    Grafted slots adopt the destination document's line ending rather
    than preserving the source's.
    """
    flat = t.replace("\r\n", "\n")
    return flat if target == "\n" else flat.replace("\n", target)


def newline_at(t: str, nl: int) -> str:
    r"""The flavour of the line terminator whose ``"\n"`` is ``t[nl]``.

    Sliced, not indexed: a newline at position zero must not wrap round
    and sample the last character of ``t``.
    """
    return "\r\n" if t[nl - 1 : nl] == "\r" else "\n"


def strip_trailing_ws(t: str) -> str:
    """``t`` without its trailing inline-whitespace run."""
    return t.rstrip(_WS)


def trailing_ws(t: str) -> str:
    """The trailing inline-whitespace run of ``t`` (possibly empty)."""
    return t[len(t.rstrip(_WS)) :]


def separator_end(leading: str) -> int:
    """End of the positional blank lines before the first comment or indent."""
    comment = leading.find("#")
    return leading.rfind("\n", 0, None if comment < 0 else comment) + 1


def leading_comment_block(leading: str) -> str:
    return strip_trailing_ws(leading[separator_end(leading) :])


def with_leading_comment_block(leading: str, block: str) -> str:
    separator = separator_end(leading)
    return leading[:separator] + block + trailing_ws(leading)


def leading_ws(t: str) -> str:
    """The leading inline-whitespace run of ``t`` (possibly empty)."""
    return t[: len(t) - len(t.lstrip(_WS))]


def indent_from_trivia(t: str) -> str:
    """Extract a logical indent from a bracket pad.

    Prefers the last comment line's indent, so that a block with varied
    indents aligns the new item with the most recent commented line.
    """
    last_comment_indent: str | None = None
    last_ws: str | None = None
    for line in t.split("\n")[1:]:
        ws = leading_ws(line)
        if ws:
            last_ws = ws
        if line[len(ws) :].startswith("#"):
            last_comment_indent = ws
    if last_comment_indent is not None:
        return last_comment_indent
    return last_ws if last_ws is not None else ""


def restamp_bracket_pad_for_first(ft: str) -> tuple[str, str]:
    r"""Reframe an empty bracket pad ahead of inserting the first item.

    Return the opening and closing pads that it becomes once an item sits
    between them.
    """
    if not ft:
        return "", ""
    last_nl = ft.rfind("\n")
    if last_nl == -1:
        return ft, ft
    head, tail = ft[: last_nl + 1], ft[last_nl + 1 :]
    value_indent = leading_ws(tail) or indent_from_trivia(ft) or "    "
    newline = newline_at(ft, last_nl)
    return head + value_indent, newline


def emptied_bracket_pad(opening: str, closing: str) -> str:
    r"""Normalise an emptied bracket pad to canonical empty form.

    After deleting the last item, the opening pad may still hold the
    removed item's indent or a bracket-EOL comment. Without comments,
    drop the trailing whitespace run so the closing pad supplies the
    canonical empty ``[\n]`` / ``{\n}`` newline. With one, retain the
    surviving block, matching how ``[ # tail\n]`` parses when empty so
    the next append can re-stamp it.
    """
    if "#" not in opening:
        return opening.rstrip(" \t\r\n") + closing
    opening = strip_trailing_ws(opening)
    # Drop the closing pad's leading newline if the comment's terminator
    # newline already produces a line break before `]` / `}`.
    if opening.endswith("\n") and closing.startswith(("\n", "\r\n")):
        closing = closing[2:] if closing[0] == "\r" else closing[1:]
    return opening + closing


__all__ = [
    "emptied_bracket_pad",
    "leading_comment_block",
    "leading_has_blank_line",
    "leading_ws",
    "newline_at",
    "restamp_bracket_pad_for_first",
    "retarget_newlines",
    "separator_end",
    "split_line",
    "split_lines",
    "strip_trailing_ws",
    "trailing_ws",
    "with_leading_comment_block",
]
