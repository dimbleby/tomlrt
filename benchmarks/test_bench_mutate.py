"""Manipulation-throughput benchmarks.

Times common edits over freshly parsed documents. Parse/render workflows
are labelled explicitly. The aim is to surface regressions in the
mutation path, which the parse-only benchmarks do not exercise.

Most cases are not idempotent -- appending grows the document, deleting
twice raises -- so each round needs its own parse, and `setup` is
pedantic-only. Cases that only read, or whose edit is a plain overwrite,
use the plain fixture and get calibrated iteration counts.

Usage:

    make bench
"""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

import pytest

import tomlrt

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_benchmark.fixture import BenchmarkFixture

    from tomlrt import Document


def _aot_doc(rows: int) -> str:
    return "".join(
        f'[[items]]\nname = "item-{i}"\nvalue = {i}\n\n' for i in range(rows)
    )


def _aot_with_trailing(rows: int, trailing_kvs: int) -> str:
    """AoT followed by an unrelated section with ``trailing_kvs`` keys.

    Mutating a non-tail AoT should cost independently of how much
    unrelated content follows it in the document.
    """
    return (
        _aot_doc(rows)
        + "[other]\n"
        + "".join(f"k{i} = {i}\n" for i in range(trailing_kvs))
    )


def _section_doc(sections: int, kvs: int) -> str:
    parts: list[str] = []
    for s in range(sections):
        parts.append(f"[s{s}]\n")
        parts.extend(f"k{k} = {k}\n" for k in range(kvs))
        parts.append("\n")
    return "".join(parts)


def _large_aot_entry(kvs: int) -> str:
    return "[[a]]\n" + "".join(f"k{i} = {i}\n" for i in range(kvs))


def _parsed(src: str) -> Callable[[], tuple[tuple[Document], dict[str, object]]]:
    """A ``pedantic`` setup that hands each round its own parse of ``src``."""

    def setup() -> tuple[tuple[Document], dict[str, object]]:
        return (tomlrt.loads(src),), {}

    return setup


# --- document workflows and views (no per-round state) ---------------------


@pytest.mark.parametrize("operation", ["copy", "export"])
def test_copy_or_export_formatted_table(
    benchmark: BenchmarkFixture, operation: str
) -> None:
    values = ",".join(str(i) for i in range(1000))
    table = tomlrt.loads(f"t = {{\n  values = [ {values} ] # values\n}}\n").table("t")
    if operation == "copy":
        benchmark(copy, table)
    else:
        benchmark(table.to_dict)


def test_iterate_root_comments_over_nested_sections(
    benchmark: BenchmarkFixture,
) -> None:
    src = "".join(
        f"[packages.package_{i:04d}]\n"
        f'z_name = "package-{i}"\n'
        "enabled = true\n"
        f"versions = [{i + 2}, {i}, {i + 1}]\n"
        f'a_description = "Synthetic package number {i}"\n'
        for i in reversed(range(1_000))
    )
    comments = tomlrt.loads(src).comments

    def work() -> None:
        for key in comments:
            raise AssertionError(key)

    benchmark.pedantic(work, rounds=100, iterations=1_000)


def test_parse_update_render_pyproject(
    benchmark: BenchmarkFixture, pyproject_src: str
) -> None:
    def work() -> None:
        doc = tomlrt.loads(pyproject_src)
        doc["project"]["version"] = "9.9.9"
        tomlrt.dumps(doc)

    benchmark(work)


# --- array-of-tables -------------------------------------------------------


def test_append_non_tail_aot_entries(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        aot = doc.aot("items")
        for i in range(20):
            aot.append({"name": f"new-{i}", "value": 1000 + i})

    benchmark.pedantic(work, setup=_parsed(_aot_with_trailing(50, 10_000)), rounds=50)


def test_clone_large_aot_entry(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        aot = doc.aot("a")
        aot.append(aot[0])

    benchmark.pedantic(work, setup=_parsed(_large_aot_entry(500)), rounds=50)


def test_clone_whole_aot(benchmark: BenchmarkFixture) -> None:
    source = tomlrt.loads(_aot_doc(4_000)).aot("items")

    def work(doc: Document) -> None:
        doc["copy"] = source

    benchmark.pedantic(work, setup=_parsed(""), rounds=20)


@pytest.mark.parametrize("trailing_kvs", [0, 10_000])
def test_clone_forward_declared_table(
    benchmark: BenchmarkFixture, trailing_kvs: int
) -> None:
    source = tomlrt.loads(
        "[target.child]\nx = 1\n[target]\ny = 2\n[other]\n"
        + "".join(f"k{i} = {i}\n" for i in range(trailing_kvs))
    ).table("target")

    def work(doc: Document) -> None:
        doc["copy"] = source

    benchmark.pedantic(work, setup=_parsed(""), rounds=200)


@pytest.mark.parametrize("size", [1_000, 16_000])
def test_clear_aot_before_sections(benchmark: BenchmarkFixture, size: int) -> None:
    def work(doc: Document) -> None:
        doc.aot("items").clear()

    src = _aot_doc(size) + _section_doc(size, 1)
    benchmark.pedantic(work, setup=_parsed(src), rounds=10)


@pytest.mark.parametrize("reverse", [False, True])
def test_populate_empty_aot_entries(
    benchmark: BenchmarkFixture, *, reverse: bool
) -> None:
    def work(doc: Document) -> None:
        entries = doc.aot("items")
        for entry in reversed(entries) if reverse else entries:
            entry["x"] = 1

    benchmark.pedantic(work, setup=_parsed("[[items]]\n" * 4000), rounds=15)


def test_replace_aot_slice(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        doc.aot("items")[150:350] = (
            {"name": f"new-{i}", "value": 1000 + i} for i in range(200)
        )

    benchmark.pedantic(work, setup=_parsed(_aot_doc(500)), rounds=100)


def test_replace_aot_extended_slice(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        items = doc.aot("items")
        items[98::-2] = list(items[::2])

    benchmark.pedantic(work, setup=_parsed(_aot_doc(100)), rounds=100)


def test_replace_aot_entry(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        doc.aot("items")[0] = {"x": 1}

    benchmark.pedantic(work, setup=_parsed(_aot_doc(50)), rounds=200)


@pytest.mark.parametrize(
    ("entries", "depth"),
    [(500, 0), (1, 25)],
)
def test_attach_aot_factory(
    benchmark: BenchmarkFixture, entries: int, depth: int
) -> None:
    def setup() -> tuple[tuple[Document, tomlrt.AoT], dict[str, object]]:
        factory = tomlrt.AoT([{"values": list(range(5))} for _ in range(entries)])
        for _ in range(depth):
            factory = tomlrt.AoT([{"child": factory}])
        return (tomlrt.Document(), factory), {}

    def work(doc: Document, factory: tomlrt.AoT) -> None:
        doc["items"] = factory

    benchmark.pedantic(work, setup=setup, rounds=100)


def test_reattach_whole_aot(benchmark: BenchmarkFixture) -> None:
    src = _aot_doc(4000)

    def setup() -> tuple[tuple[Document, tomlrt.AoT], dict[str, object]]:
        source = tomlrt.loads(src)
        rows = source.aot("items")
        del source["items"]
        return (tomlrt.Document(), rows), {}

    def work(doc: Document, rows: tomlrt.AoT) -> None:
        doc["rows"] = rows

    benchmark.pedantic(work, setup=setup, rounds=20)


def test_clone_implicit_with_empty_aot_entries(benchmark: BenchmarkFixture) -> None:
    source = tomlrt.loads(
        "source.marker = 0\n" + _aot_doc(1000).replace("[[items]]", "[[source.rows]]")
    )
    for entry in source.aot("source.rows"):
        entry["pending"] = tomlrt.AoT()
    table = source.table("source")

    def work(doc: Document) -> None:
        doc["copy"] = table

    benchmark.pedantic(work, setup=_parsed(""), rounds=20)


def test_replace_aot_from_ancestor(benchmark: BenchmarkFixture) -> None:
    src = "[parent]\nroot = 1\n\n" + _aot_doc(1000).replace(
        "[[items]]", "[[parent.items]]"
    )

    def work(doc: Document) -> None:
        parent = doc.table("parent")
        items = parent.aot("items")
        items[0] = {"nested": parent}

    benchmark.pedantic(work, setup=_parsed(src), rounds=100)


# --- sections --------------------------------------------------------------


def test_install_new_sections(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        for i in range(20):
            doc.install(("new", f"s{i}"), tomlrt.Table.section({"x": i}))

    benchmark.pedantic(work, setup=_parsed(_section_doc(50, 20)), rounds=200)


@pytest.mark.parametrize("unrelated_kvs", [0, 10_000])
def test_add_remove_implicit_child(
    benchmark: BenchmarkFixture, unrelated_kvs: int
) -> None:
    # Finding the last section may scan the parent's scalar children, but
    # should not scan the unrelated document tail.
    siblings = unrelated_kvs // 10
    src = (
        "scope.first.x = 0\n"
        + "".join(f"scope.k{i} = {i}\n" for i in range(siblings))
        + "[scope.first.child]\nx = 0\n[other]\n"
        + "".join(f"k{i} = {i}\n" for i in range(unrelated_kvs - siblings))
    )

    def work(doc: Document) -> None:
        parent = doc.table("scope")
        for i in range(20):
            parent["last"] = tomlrt.Table.section({"x": i})
            del parent["last"]

    benchmark.pedantic(work, setup=_parsed(src), rounds=20)


def test_promote_large_inline_array(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        doc.promote_array("items")

    src = "items = [{" + ", ".join(f"k{i} = {i}" for i in range(1_000)) + "}] # tail\n"
    benchmark.pedantic(work, setup=_parsed(src), rounds=100)


# --- inline tables ---------------------------------------------------------


@pytest.mark.parametrize("size", [1_000, 4_000])
def test_delete_inline_dotted_groups_tail_first(
    benchmark: BenchmarkFixture, size: int
) -> None:
    src = "items = {" + ", ".join(f"g{i}.x = {i}" for i in range(size)) + "}\n"

    def work(doc: Document) -> None:
        table = doc.table("items")
        for i in reversed(range(size)):
            del table[f"g{i}"]

    benchmark.pedantic(work, setup=_parsed(src), rounds=10)


def test_delete_wide_inline_dotted_group(benchmark: BenchmarkFixture) -> None:
    src = "items = {" + ", ".join(f"group.x{i} = {i}" for i in range(16_000)) + "}\n"

    def work(doc: Document) -> None:
        del doc.table("items")["group"]

    benchmark.pedantic(work, setup=_parsed(src), rounds=20)


# --- inline arrays ---------------------------------------------------------


def _inline_array(rows: int) -> str:
    """A multi-line inline array carrying a comment on every row.

    Every insert or delete has to split and rejoin the gaps either side,
    and give each comment to the right item.
    """
    return (
        "items = [\n" + "".join(f"    {i},  # item {i}\n" for i in range(rows)) + "]\n"
    )


def test_clone_section_with_inline_value(benchmark: BenchmarkFixture) -> None:
    src = (
        "items = {\n"
        + "".join(f"    k{i} = {i}, # item {i}\n" for i in range(1_000))
        + "}\n"
    )
    source = tomlrt.loads("[source]\n" + src).table("source")

    def work(doc: Document) -> None:
        doc["copy"] = source

    benchmark.pedantic(work, setup=_parsed(""), rounds=100)


def test_insert_into_inline_array(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        arr = doc.array("items")
        for i in range(100):
            arr.insert(0, i)

    benchmark.pedantic(work, setup=_parsed(_inline_array(500)), rounds=100)


def test_append_to_flush_left_array(benchmark: BenchmarkFixture) -> None:
    """Rows with no indent must not be scanned for one on every append."""
    src = "items = [\n" + "".join(f"{i},\n" for i in range(2_000)) + "]\n"

    def work(doc: Document) -> None:
        arr = doc.array("items")
        for i in range(200):
            arr.append(i)

    benchmark.pedantic(work, setup=_parsed(src), rounds=50)


def test_append_nested_list_to_inline_array(benchmark: BenchmarkFixture) -> None:
    value = list(range(1000))

    def work(doc: Document) -> None:
        doc.array("items").append(value)

    benchmark.pedantic(work, setup=_parsed("items = []\n"), rounds=2_000)


@pytest.mark.parametrize("layout", ["single", "multiline"])
def test_delete_from_inline_array(benchmark: BenchmarkFixture, layout: str) -> None:
    def work(doc: Document) -> None:
        arr = doc.array("items")
        for _ in range(150):
            del arr[0]

    src = (
        _inline_array(500)
        if layout == "multiline"
        else "items = [" + ", ".join(str(i) for i in range(500)) + "]\n"
    )
    benchmark.pedantic(work, setup=_parsed(src), rounds=100)


@pytest.mark.parametrize(("layout", "step"), [("single", 1), ("multiline", 2)])
def test_delete_inline_array_slice(
    benchmark: BenchmarkFixture, layout: str, step: int
) -> None:
    size = 16_000

    def work(doc: Document) -> None:
        del doc.array("items")[: size // 2 : step]

    src = (
        _inline_array(size)
        if layout == "multiline"
        else "items = [" + ", ".join(str(i) for i in range(size)) + "]\n"
    )
    benchmark.pedantic(work, setup=_parsed(src), rounds=20)


def test_insert_inline_array_slice(benchmark: BenchmarkFixture) -> None:
    size = 16_000
    values = list(range(size // 2))

    def work(doc: Document) -> None:
        at = size // 4
        doc.array("items")[at:at] = values

    benchmark.pedantic(work, setup=_parsed(_inline_array(size)), rounds=20)


def test_reverse_sparsely_commented_array(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        doc.array("items").reverse()

    src = (
        "items = [\n  0, # first\n"
        + "".join(f"  {i},\n" for i in range(1, 2000))
        + "]\n"
    )
    benchmark.pedantic(work, setup=_parsed(src), rounds=10)


def test_expand_inline_array_to_multiline(benchmark: BenchmarkFixture) -> None:
    """Expanding is not idempotent to time: the source must start flush."""
    size = 16_000

    def work(doc: Document) -> None:
        doc.array("items").set_multiline(multiline=True)

    src = "items = [" + ", ".join(str(i) for i in range(size)) + "]\n"
    benchmark.pedantic(work, setup=_parsed(src), rounds=20)


# --- key-level edits -------------------------------------------------------


def test_bulk_update_1000_kvs(benchmark: BenchmarkFixture) -> None:
    """Overwriting existing keys is idempotent, so one document will do."""
    doc = tomlrt.loads(_section_doc(50, 20))

    def work() -> None:
        for s in range(50):
            section = doc.table(f"s{s}")
            for k in range(20):
                section[f"k{k}"] = k * 10

    benchmark(work)


def test_build_section_1000_new_keys(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        section = doc["t"]
        for i in range(1_000):
            section[f"k{i}"] = i

    benchmark.pedantic(work, setup=_parsed("[t]\n"), rounds=100)


@pytest.mark.parametrize("size", [2_000, 32_000])
@pytest.mark.parametrize("reverse", [False, True])
def test_delete_section_keys(
    benchmark: BenchmarkFixture, size: int, *, reverse: bool
) -> None:
    def work(doc: Document) -> None:
        section = doc.table("t")
        indices = range(size)
        for i in reversed(indices) if reverse else indices:
            del section[f"k{i}"]

    src = "[t]\n" + "".join(f"k{i} = {i}\n" for i in range(size))
    benchmark.pedantic(work, setup=_parsed(src), rounds=10)


def test_delete_root_kvs_tail_first(benchmark: BenchmarkFixture) -> None:
    """Repair the body's tail without walking the later sections."""

    def work(doc: Document) -> None:
        for i in reversed(range(1_000)):
            del doc[f"r{i}"]

    src = "".join(f"r{i} = {i}\n" for i in range(1_000)) + _section_doc(1_000, 1)
    benchmark.pedantic(work, setup=_parsed(src), rounds=20)


# --- sorting ---------------------------------------------------------------


@pytest.mark.parametrize("layout", ["headered", "dotted"])
@pytest.mark.parametrize("size", [500, 2_000])
def test_delete_last_body_key(
    benchmark: BenchmarkFixture, layout: str, size: int
) -> None:
    if layout == "headered":
        src = "".join(f"[s{i}]\nx = 1\n[s{i}.child]\ny = 1\n" for i in range(size))
    else:
        src = (
            "".join(f"foreign{i} = {i}\n" for i in range(size))
            + "".join(f"s{i}.x = 1\n" for i in range(size))
            + "".join(f"[s{i}.child]\ny = 1\n" for i in range(size))
        )

    def work(doc: Document) -> None:
        for i in range(size):
            del doc.table(f"s{i}")["x"]

    benchmark.pedantic(work, setup=_parsed(src), rounds=10)


@pytest.mark.parametrize("size", [100, 400])
def test_sort_nested_sections(benchmark: BenchmarkFixture, size: int) -> None:
    def work(doc: Document) -> None:
        for section in doc.values():
            assert isinstance(section, tomlrt.Table)
            section.sort()

    src = "".join(
        f"[s{s}]\nleaf = 1\n[s{s}.z]\nvalue = 1\n[s{s}.a]\nvalue = 2\n"
        for s in range(size)
    )
    benchmark.pedantic(work, setup=_parsed(src), rounds=20)


@pytest.mark.parametrize("size", [500, 2_000])
@pytest.mark.parametrize("nested", [False, True])
def test_delete_interleaved_tail(
    benchmark: BenchmarkFixture, size: int, *, nested: bool
) -> None:
    prefix = "s." if nested else ""
    src = "".join(f"{prefix}k{i}.first = 1\n" for i in range(size))
    src += "".join(f"foreign{i} = {i}\n{prefix}k{i}.last = 2\n" for i in range(size))

    def work(doc: Document) -> None:
        section = doc.table("s") if nested else doc
        for i in reversed(range(size)):
            del section.table(f"k{i}")["last"]

    benchmark.pedantic(work, setup=_parsed(src), rounds=10)


@pytest.mark.parametrize("size", [500, 2_000])
def test_replace_dotted_tail_across_gap(benchmark: BenchmarkFixture, size: int) -> None:
    src = (
        "scope.first = 1\n"
        + "".join(f"foreign{i} = {i}\n" for i in range(size))
        + "scope.last = 2\n"
    )

    def work(doc: Document) -> None:
        scope = doc.table("scope")
        for i in range(size):
            del scope["last"]
            scope["last"] = i

    benchmark.pedantic(work, setup=_parsed(src), rounds=10)


def test_sort_forward_declared_table(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        doc.table("target.inner").sort()

    src = (
        "root_value = 0\n[target.inner.z]\nvalue = 1\n[target]\ninner.a = 2\n"
        + "".join(f"[trailing_{i}]\nvalue = {i}\n" for i in range(1_000))
    )
    benchmark.pedantic(work, setup=_parsed(src), rounds=50)


def test_sort_wide_section(benchmark: BenchmarkFixture) -> None:
    def work(doc: Document) -> None:
        doc.table("s0").sort(reverse=True)

    benchmark.pedantic(work, setup=_parsed(_section_doc(1, 8_000)), rounds=20)
