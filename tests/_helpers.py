"""Shared test helpers.

* :func:`td` — write TOML fixtures as indented triple-quoted literals
  so tests don't degenerate into walls of ``\\n``-escaped strings.
* :func:`reparses` — re-parse a rendered document with ``tomli`` to
  sanity-check that the output is still valid TOML carrying the
  expected logical values. ``tomli`` is preferred over the stdlib
  ``tomllib`` because as of writing (Python 3.14) ``tomllib`` is TOML
  1.0 only, whereas ``tomli`` 2.4+ accepts TOML 1.1 syntax (multi-line
  inline tables, etc.).
* :func:`deep_equal` — structural equality (dict/list-recursive,
  NaN-as-equal-to-itself, type-exact at the leaves) used by the
  property/fuzz suites to compare a decoded `Document` against a
  `tomli`-parsed oracle or a Python-dict shadow model.
* :func:`dumps_by_assignment` — synthesis oracle using key-by-key assignment.
* :func:`fuzz_context` — attach the seed to whatever a fuzz program
  raises, so a CI failure is reproducible.
* :func:`fuzz_seeds` — the fuzzers' seed source, honouring
  ``TOMLRT_FUZZ_SEED`` so a reported seed can be replayed.
* :func:`check_slot_chain` / :func:`check_view_caches` — structural
  oracles over a document's physical slot stream and the projections
  of it that every container caches. A corrupt projection renders
  perfectly, so the model oracles cannot see one; these can.
"""

from __future__ import annotations

import itertools
import math
import os
import secrets
from contextlib import contextmanager
from datetime import date, time
from textwrap import dedent
from typing import TYPE_CHECKING, Any

import tomli

import tomlrt
from tomlrt import AoT, Array, Table
from tomlrt._container import _is_section
from tomlrt._layout_ops import _STALE_TAIL, _iter_subtree_headers
from tomlrt._slots import KVSlot, StructuralHeaderSlot

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from tomlrt._container import Container, Document, TomlInput
    from tomlrt._slots import Slot


def td(src: str) -> str:
    """Dedent ``src`` and strip a single leading newline.

    Lets tests embed TOML fixtures as indented triple-quoted literals::

        src = td('''
            [a]
            x = 1
            [a.sub]
            y = 2
        ''')

    A single leading newline (the one immediately after the opening
    ``\"\"\"``) is stripped so the first content line starts at column 0,
    then :func:`textwrap.dedent` removes the common leading whitespace.
    The result is byte-identical to ``"[a]\\nx = 1\\n[a.sub]\\ny = 2\\n"``,
    which matters because everything in this project is round-tripped
    byte-for-byte.
    """
    return dedent(src).removeprefix("\n")


def reparses(src: str) -> dict[str, Any]:
    """Parse ``src`` with ``tomli`` and return the result."""
    return tomli.loads(src)


def dumps_by_assignment(data: dict[str, Any]) -> str:
    """Render ``data`` built by assignment, the mutation layer's own path.

    Each value is given the shape `Document(mapping)` would choose, so
    the two should agree; the route there shares nothing but `_build`.
    """
    doc = tomlrt.Document()
    for key, value in data.items():
        doc[key] = _shaped(value)
    return tomlrt.dumps(doc)


def _shaped(value: object) -> TomlInput:
    """``value`` with its structural shape spelled out explicitly."""
    if isinstance(value, (Table, Array, AoT)):
        return value
    if isinstance(value, dict):
        return Table.section({k: _shaped(v) for k, v in value.items()})
    if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
        return AoT([{k: _shaped(v) for k, v in entry.items()} for entry in value])
    if isinstance(value, (str, int, float, date, time, list)):
        return value
    msg = f"unexpected test value: {value!r}"
    raise AssertionError(msg)


def deep_equal(a: object, b: object) -> bool:
    """Structural equality treating NaN as equal to itself.

    Recurses through ``dict`` and ``list`` values; leaves compare with
    ``==`` gated on exact type match (so e.g. ``1`` and ``True`` are
    not conflated). Used across the property/fuzz suites to compare a
    decoded `Document` against a `tomli`-parsed oracle or a plain
    Python-dict shadow model.
    """
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(deep_equal(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            deep_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    return type(a) is type(b) and a == b


@contextmanager
def fuzz_context(ctx: str) -> Generator[None]:
    """Re-raise whatever the block raises with ``ctx`` prefixed to it.

    A seed-driven fuzzer only earns its keep if a failure says which
    seed reproduces it. The oracle assertions could carry that in their
    own messages, but the usual way a fuzzer finds a bug is a raise from
    inside the library itself, which would otherwise report a traceback
    with the seed nowhere in it. Wrapping the whole program covers both.
    """
    try:
        yield
    except Exception as exc:
        msg = f"{ctx}: {type(exc).__name__}: {exc}"
        raise AssertionError(msg) from exc


def fuzz_seeds(count: int) -> Iterator[int]:
    """Yield ``count`` fresh 64-bit seeds, or the one pinned by the environment.

    Fresh seeds every run keep the fuzzers exploring new programs rather
    than re-checking a frozen grid. Setting ``TOMLRT_FUZZ_SEED=<n>``
    replays exactly one program instead, which is how a seed reported by
    :func:`fuzz_context` is reproduced::

        TOMLRT_FUZZ_SEED=<n> uv run pytest -m slow <the failing test id>
    """
    override = os.environ.get("TOMLRT_FUZZ_SEED")
    if override is not None:
        yield int(override)
        return
    for _ in range(count):
        yield secrets.randbits(64)


def _chain(doc: Document) -> list[Slot]:
    """The document's slots, walked forward from its head."""
    out: list[Slot] = []
    seen: set[int] = set()
    cur = doc._head  # noqa: SLF001
    while cur is not None:
        assert id(cur) not in seen, "cycle in slot chain"
        seen.add(id(cur))
        out.append(cur)
        cur = cur._next  # noqa: SLF001
    return out


def check_slot_chain(doc: Document, ctx: str) -> None:
    """Assert the document's physical slot stream is well formed.

    Cheap enough to run after every fuzz step. These are the checks
    whose violation has been seen to render correctly and only fail
    later, on an unrelated operation:

    * the chain is acyclic and its links are symmetric;
    * ``_head`` / ``_tail`` really are its ends;
    * the order keys that place refs in doc order increase along it.
    """
    slots = _chain(doc)

    if slots:
        assert doc._tail is slots[-1], f"{ctx}: _tail is not the chain end"  # noqa: SLF001
        assert slots[0]._prev is None, f"{ctx}: head has a predecessor"  # noqa: SLF001
    else:
        assert doc._tail is None, f"{ctx}: empty chain with a _tail"  # noqa: SLF001

    for a, b in itertools.pairwise(slots):
        assert b._prev is a, f"{ctx}: broken back-link"  # noqa: SLF001
        assert a._order < b._order, f"{ctx}: order keys are not increasing"  # noqa: SLF001
        assert a.eol.endswith("\n"), f"{ctx}: non-tail slot lacks line terminator"


def _containers(doc: Document) -> list[Container]:
    """Every section-backed container reachable from ``doc``."""
    out: list[Container] = []

    def visit(c: Container) -> None:
        out.append(c)
        for child in c.values():
            if _is_section(child):
                visit(child)
            elif isinstance(child, AoT):
                for entry in child:
                    visit(entry)

    visit(doc)
    return out


def _expected_body_tail(c: Container, doc: Document, slots: list[Slot]) -> Slot | None:
    """Derive a headed container's body tail independently from the slot chain."""
    header = c._header  # noqa: SLF001
    if header is not None:
        cur: Slot = header
        while isinstance(cur._next, KVSlot) and cur._next.host_path == c._path:  # noqa: SLF001
            cur = cur._next  # noqa: SLF001
        return cur
    if c is not doc:
        return None
    tail: Slot | None = None
    for slot in slots:
        if isinstance(slot, StructuralHeaderSlot):
            break
        assert isinstance(slot, KVSlot)
        assert slot.host_path == (), "root KV before first header must have host ()"
        tail = slot
    return tail


def check_view_caches(doc: Document, ctx: str) -> None:
    """Assert every container's header, body tail, bindings, and dotted KVs match."""
    slots = _chain(doc)
    pos = {id(s): i for i, s in enumerate(slots)}
    containers = _containers(doc)
    containers_by_id = {id(c): c for c in containers}

    governing_header: dict[int, StructuralHeaderSlot | None] = {}
    cur_header: StructuralHeaderSlot | None = None
    for slot in slots:
        if isinstance(slot, StructuralHeaderSlot):
            assert slot.container is not None, f"{ctx}: header missing container"
            assert id(slot.container) in containers_by_id, (
                f"{ctx}: header owner {slot.container._path} is unreachable"  # noqa: SLF001
            )
            assert slot.container._header is slot, (  # noqa: SLF001
                f"{ctx}: header.container._header mismatch"
            )
            cur_header = slot
        else:
            governing_header[id(slot)] = cur_header

    expected_dotted: dict[int, list[KVSlot]] = {}
    bound_kvs: set[int] = set()

    for c in containers:
        where = f"{ctx}: {c._path}"  # noqa: SLF001
        own_header = c._header  # noqa: SLF001
        if own_header is not None:
            assert isinstance(own_header, StructuralHeaderSlot)
            assert id(own_header) in pos, f"{where}: _header is off the chain"
            assert own_header.key_path == c._path, f"{where}: _header path mismatch"  # noqa: SLF001
            assert own_header.container is c, f"{where}: _header.container mismatch"
            assert own_header.is_aot == isinstance(c._host, AoT), (  # noqa: SLF001
                f"{where}: _header.is_aot disagrees with _host"
            )
            assert c._dotted_kvs is None, (  # noqa: SLF001
                f"{where}: headed container should not carry _dotted_kvs"
            )

        want_tail = _expected_body_tail(c, doc, slots)
        assert c._body_tail is want_tail, (  # noqa: SLF001
            f"{where}: _body_tail is stale (got {c._body_tail!r}, want {want_tail!r})"  # noqa: SLF001
        )
        if c._tail_header is not _STALE_TAIL:  # noqa: SLF001
            want_th = max(
                _iter_subtree_headers(c),
                key=lambda s: pos[id(s)],
                default=None,
            )
            assert c._tail_header is want_th, (  # noqa: SLF001
                f"{where}: _tail_header is stale "
                f"(got {c._tail_header!r}, want {want_th!r})"  # noqa: SLF001
            )

        if c._dotted_kvs is not None:  # noqa: SLF001
            assert c._dotted_kvs, f"{where}: empty _dotted_kvs list should be None"  # noqa: SLF001
            assert len({id(s) for s in c._dotted_kvs}) == len(c._dotted_kvs), (  # noqa: SLF001
                f"{where}: duplicate slot in _dotted_kvs"
            )
            for kv in c._dotted_kvs:  # noqa: SLF001
                assert id(kv) in pos, f"{where}: _dotted_kvs names a slot off the chain"
            order = [pos[id(kv)] for kv in c._dotted_kvs]  # noqa: SLF001
            assert order == sorted(order), f"{where}: _dotted_kvs is not in doc order"

        expected_leaf_keys = {
            k
            for k, v in dict.items(c)
            if not _is_section(v) and not (isinstance(v, AoT) and v)
        }
        assert set(c._bindings) == expected_leaf_keys, (  # noqa: SLF001
            f"{where}: _bindings keys disagree with dict storage"
        )

        for k, kv in c._bindings.items():  # noqa: SLF001
            assert id(kv) in pos, f"{where}: _bindings[{k!r}] is off the chain"
            assert id(kv) not in bound_kvs, (
                f"{where}: _bindings[{k!r}] bound by multiple containers"
            )
            assert kv.key_path[-1] == k, f"{where}: _bindings[{k!r}] key mismatch"
            assert kv.host_path + kv.key_path[:-1] == c._path, (  # noqa: SLF001
                f"{where}: _bindings[{k!r}] host/path mismatch"
            )
            bound_kvs.add(id(kv))
            cur: Container | None = c
            while cur is not None and cur._path != kv.host_path:  # noqa: SLF001
                expected_dotted.setdefault(id(cur), []).append(kv)
                cur = cur._parent  # noqa: SLF001
            assert cur is not None, f"{where}: kv.host_path not an ancestor"
            assert governing_header[id(kv)] is cur._header, (  # noqa: SLF001
                f"{where}: KV governing header disagrees with host container"
            )

    for slot in slots:
        if isinstance(slot, KVSlot):
            assert id(slot) in bound_kvs, (
                f"{ctx}: KVSlot {slot.host_path + slot.key_path} missing from _bindings"
            )

    for c in containers:
        want = sorted(expected_dotted.get(id(c), []), key=lambda s: pos[id(s)])
        got = c._dotted_kvs or []  # noqa: SLF001
        assert got == want, f"{ctx}: {c._path}: _dotted_kvs mismatch"  # noqa: SLF001
