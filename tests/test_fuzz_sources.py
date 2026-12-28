"""Fuzzer for what an edit may be given to store.

A stored value can mix new tables with tables borrowed from a document,
detached from one, or used twice, and can contain the very place it is
stored in. Installing it reads those sources while changing the document
they may belong to.

Every step is mirrored on plain dicts and lists, which have none of those
hazards: the value is flattened first, then stored. Afterwards each document
and each detached table must equal its mirror and survive a re-parse. A table
that was free to attach must be the one attached, if it was stored directly
rather than inside another value. Comments and layout are not checked.

Marked slow, like the other fuzzers. Each run draws fresh seeds and
reports the failing one, which ``TOMLRT_FUZZ_SEED=<seed>`` replays.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

import pytest

import tomlrt
from _helpers import (
    check_slot_chain,
    check_view_caches,
    fuzz_context,
    fuzz_seeds,
    reparses,
    td,
)
from tomlrt import AoT, Table

if TYPE_CHECKING:
    from collections.abc import Callable

    from tomlrt import Document


pytestmark = pytest.mark.slow

_PROGRAMS = 2000
_MAX_STEPS = 6

_SHAPES = (
    "",
    "# preamble\n\nx = 1\n",
    # The last line has no newline.
    td("""
        a = 1

        [p]
        m = 1 # keep

          # above
          [p.q]
          z = 2

        [[r]]
        n = 1

        [[r]]
          n = 2

        [r.s]
        w = 1""").rstrip("\n"),
    td("""
        i.j.k = 1
        i.l = 2
        t = { a = 1, b.c = 2 }

        [s]
        d.e = 1
        xs = [1, { y = 2 }]

        [s.u.v]
        q = 1

        [m]
        """),
    # Tight, with a table declared after its child.
    td("""
        [a.b]
        x=1
        [s]
        y=1
        [a]
        q.w=2
        [["r"]] # c
        f=1
        [[r.t]]
        g=1
        [['r']]
        """),
    "[m]\r\nx = 1\r\n\r\n[[m.r]]\r\n  y = 1\r\n\r\n  [[m.r]]\r\n    y = 2\r\n",
)
_KEYS = ("a", "p", "r", "s", "t", "i", "m", "n 1")

_Path = tuple[str | int, ...]


def _plain(value: object) -> Any:
    """``value`` as independent dicts and lists."""
    if isinstance(value, dict):
        return {key: _plain(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_plain(child) for child in value]
    return value


def _is_structural(value: object) -> bool:
    return isinstance(value, AoT) or (isinstance(value, Table) and not value.is_inline)


def _structural(view: Table | Document | AoT, path: _Path = ()) -> list[Any]:
    """``(path, view)`` for each section and array of tables in ``view``."""
    found: list[Any] = [(path, view)]
    pairs = view.items() if isinstance(view, dict) else enumerate(view)
    for key, child in pairs:
        if _is_structural(child):
            found += _structural(child, (*path, key))
    return found


class _Program:
    """One random edit program over two documents and what leaves them."""

    def __init__(self, seed: int) -> None:
        self.random = random.Random(seed)  # noqa: S311
        self.documents = [tomlrt.loads(self.random.choice(_SHAPES)) for _ in range(2)]
        self.detached: list[Table | AoT] = []

    def owned(self) -> set[int]:
        """The ids of views that are part of a document or of a detached table."""
        return {
            id(view)
            for root in [*self.documents, *self.detached]
            for path, view in _structural(root)
            if path
        }

    def value(self, depth: int = 0) -> Any:
        """Something to store under a key."""
        choice = self.random.random()
        if choice < 0.2 or depth > 3:
            return self.random.choice([1, "s", [1, [2]], Table.inline({"v": 1})])
        if choice < 0.42:
            keys = self.random.sample(_KEYS, self.random.randrange(4))
            return Table.section({key: self.value(depth + 1) for key in keys})
        if choice < 0.57:
            return AoT(self.entry(depth + 1) for _ in range(self.random.randrange(4)))
        if choice < 0.72 or not self.detached:
            root = self.random.choice([*self.documents, *self.detached])
            return self.random.choice(_structural(root))[1]
        return self.random.choice(self.detached)

    def entry(self, depth: int = 0) -> Any:
        """Something to store in an array of tables."""
        value = self.value(depth)
        if isinstance(value, dict):
            return value
        return {"e": 1, "n": self.value(depth + 1)}

    def step(self) -> None:
        roots: list[Any] = [*self.documents, *self.detached]
        before = [_plain(root) for root in roots]
        at = self.random.randrange(len(roots))
        path, site = self.random.choice(_structural(roots[at]))
        mirror = before[at]
        for key in path:
            mirror = mirror[key]
        edit = self.edit_aot if isinstance(site, AoT) else self.edit_table
        edit(site, mirror)

        # A table that was attached is now checked as part of its new root.
        owned = self.owned()
        # One emptied of dotted keys has become an inline table.
        self.detached = [
            root
            for root in self.detached
            if id(root) not in owned and _is_structural(root)
        ]
        for root, expected in zip(roots, before, strict=True):
            if id(root) not in owned:
                assert _plain(root) == expected
        for doc in self.documents:
            out = tomlrt.dumps(doc)
            assert reparses(out) == _plain(doc), out
            check_slot_chain(doc, "after step")
            check_view_caches(doc, "after step")
        for root in self.detached:
            if isinstance(root, Table) and root._layout_root is not None:  # noqa: SLF001
                assert reparses(tomlrt.dumps(root)) == _plain(root)

    def is_free(self, value: Any, site: object) -> bool:
        """Whether storing ``value`` at ``site`` should attach it."""
        return (
            _is_structural(value)
            and id(value) not in self.owned()
            # A table cannot move to a place inside itself.
            and not any(view is site for _, view in _structural(value))
        )

    def store(
        self, site: Any, value: Any, mirror: Any, key: Any, put: Callable[[], object]
    ) -> None:
        """Store ``value`` at ``site``, then check which object now holds it."""
        free = self.is_free(value, site)
        plain = _plain(value)
        stored = put()
        mirror[key] = plain
        assert stored is value or not free
        if stored is value and isinstance(value, Table):
            value["live"] = 7
            plain["live"] = 7

    def edit_table(self, site: Table, mirror: dict[str, Any]) -> None:
        rng = self.random
        key = rng.choice([*site, *_KEYS])
        choice = rng.random()
        if choice < 0.2 and key in site:
            self.detach(site.pop(key), mirror.pop(key))
        elif choice < 0.35 and key not in site:
            leaf = rng.choice(_KEYS)
            value = self.value()
            mirror[key] = {}
            self.store(
                site, value, mirror[key], leaf, lambda: site.install([key, leaf], value)
            )
        elif choice < 0.45:
            value = self.value()

            def update() -> object:
                site.update({key: value})
                return site[key]

            self.store(site, value, mirror, key, update)
        else:
            value = self.value()
            displaced, expected = site.get(key), mirror.get(key)

            def put() -> object:
                site[key] = value
                return site[key]

            self.store(site, value, mirror, key, put)
            if displaced is not site.get(key) and id(displaced) not in self.owned():
                self.detach(displaced, expected)

    def edit_aot(self, site: AoT, mirror: list[Any]) -> None:
        rng = self.random
        choice = rng.random()
        size = len(site)
        if choice < 0.2 and size:
            index = rng.randrange(size)
            self.detach(site.pop(index), mirror.pop(index))
        elif choice < 0.45:
            index = rng.randrange(size + 1)
            value = self.entry()
            mirror.insert(index, None)

            def put() -> object:
                site.insert(index, value)
                return site[index]

            self.store(site, value, mirror, index, put)
        elif choice < 0.6 and size:
            index = rng.randrange(size)
            value = self.entry()

            def replace() -> object:
                site[index] = value
                return site[index]

            self.store(site, value, mirror, index, replace)
        else:
            reorder = choice < 0.75
            if reorder:
                bodies = rng.sample(list(site), size)
                stored_at = where = slice(None, None, rng.choice([1, -1]))
            else:
                start = rng.randrange(size + 1)
                where = slice(start, rng.randrange(start, size + 1))
                bodies = [self.entry() for _ in range(rng.randrange(4))]
                bodies += rng.sample(list(site), rng.randrange(size + 1))
                if len(bodies) > 1:
                    bodies.append(bodies[0])
                stored_at = slice(start, start + len(bodies))
            plain = [_plain(body) for body in bodies]
            nested = {
                id(view) for body in bodies for path, view in _structural(body) if path
            }
            free = [
                self.is_free(body, site)
                and id(body) not in nested
                and not any(body is other for other in bodies[:i])
                for i, body in enumerate(bodies)
            ]
            if where == slice(size, size):
                site.extend(bodies)
            else:
                site[where] = bodies
            mirror[where] = plain
            for stored, body, expected in zip(
                site[stored_at], bodies, free, strict=True
            ):
                assert stored is body or not (expected or reorder)

    def detach(self, value: Any, expected: object) -> None:
        """Keep track of a table that has left its place, whole."""
        assert _plain(value) == expected
        if _is_structural(value):
            self.detached.append(value)


def test_stored_values_match_their_plain_mirror() -> None:
    for seed in fuzz_seeds(_PROGRAMS):
        with fuzz_context(f"seed {seed}"):
            program = _Program(seed)
            for _ in range(program.random.randrange(1, _MAX_STEPS + 1)):
                program.step()
