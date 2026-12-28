"""Copy/deepcopy semantics, layout preservation, and independent exported data."""

from __future__ import annotations

import sys
from copy import copy, deepcopy
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import TYPE_CHECKING, Any

import pytest

import tomlrt
from _helpers import reparses, td
from tomlrt import AoT, Array, Document, Table

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override


def test_assign_existing_inline_table_deep_copies() -> None:
    src = tomlrt.loads("source = {a = 1}\n")
    dest = tomlrt.loads("dest = {}\n")
    dest["dest"] = src.table("source")
    src.table("source")["a"] = 99
    assert dest.table("dest")["a"] == 1


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_cloned_comma_values_preserve_nested_layout(newline: str) -> None:
    src = td("""
        [source]
        values = [
            # first item
            { "odd key" . 'child' = [0x2A, 'literal'], empty = { }, }, # keep
            [true, 1979-05-27T07:32:00Z],
        ]
        """).replace("\n", newline)
    source = tomlrt.loads(src)
    target = tomlrt.loads(f"[source]{newline}")
    target["source"] = source.table("source")
    assert tomlrt.dumps(target) == src

    values = target.table("source").array("values")
    values.table(0).table("odd key").array("child")[0] = 7
    values.array(1)[0] = False
    expected = td("""
        [source]
        values = [
            # first item
            { "odd key" . 'child' = [7, 'literal'], empty = { }, }, # keep
            [false, 1979-05-27T07:32:00Z],
        ]
        """).replace("\n", newline)
    assert tomlrt.dumps(target) == expected
    assert tomlrt.dumps(source) == src
    assert reparses(expected) == target.to_dict()


@pytest.mark.parametrize(
    ("literal", "replacement", "rendered"),
    [
        ("'literal'", "changed", '"changed"'),
        ('"old\\tvalue"', "changed", '"changed"'),
        ('"""first\nsecond"""', "changed", '"changed"'),
        ("0x2A", 7, "7"),
        ("1_000.0", 3.25, "3.25"),
        ("true", False, "false"),
        (
            "1979-05-27T07:32:00Z",
            datetime(2000, 1, 2, tzinfo=UTC),
            "2000-01-02T00:00:00+00:00",
        ),
        ("1979-05-27", date(2000, 1, 2), "2000-01-02"),
        ("07:32:00", time(1, 2, 3), "01:02:03"),
    ],
)
def test_cloned_scalars_remain_independent_under_mutation(
    literal: str, replacement: tomlrt.TomlInput, rendered: str
) -> None:
    src = td("""
        [source]
        direct = SCALAR # keep
        array = [SCALAR]
        inline = { value = SCALAR }
        """).replace("SCALAR", literal)
    source = tomlrt.loads(src)
    target = Document()
    target["copy"] = source.table("source")
    copied = target.table("copy")
    copied["direct"] = replacement
    copied.array("array")[0] = replacement
    copied.table("inline")["value"] = replacement
    assert tomlrt.dumps(source) == src
    assert tomlrt.dumps(target) == td("""
        [copy]
        direct = SCALAR # keep
        array = [SCALAR]
        inline = { value = SCALAR }
        """).replace("SCALAR", rendered)
    assert reparses(tomlrt.dumps(target)) == target.to_dict()


def test_plain_export_copies_raw_nested_containers_and_views() -> None:
    array = tomlrt.Array([2])
    raw: dict[str, Any] = {"items": [1, {"nested": array}], "pending": None}
    table = tomlrt.Table.section({"raw": raw})
    exported = table.to_dict()
    exported["raw"]["items"].append(3)
    exported["raw"]["items"][1]["nested"].append(4)
    raw["pending"] = "ready"
    assert exported == {"raw": {"items": [1, {"nested": [2, 4]}, 3], "pending": None}}
    doc = tomlrt.Document()
    doc["original"] = table
    assert tomlrt.dumps(doc) == td("""
        [original]
        raw = { items = [1, { nested = [2] }], pending = "ready" }
        """)


@pytest.mark.parametrize("copier", [copy, deepcopy], ids=["copy", "deepcopy"])
def test_copy_yields_independent_document(
    copier: Callable[[Document], Document],
) -> None:
    src = td("""
        [a]
        x = 1

        [[b]]
        y = 2
        [[b]]
        y = 3
        """)
    doc1 = tomlrt.loads(src)
    doc2 = copier(doc1)
    assert tomlrt.dumps(doc2) == src
    doc2["a"]["x"] = 99
    doc2.aot("b")[0]["y"] = 42
    assert doc1["a"]["x"] == 1
    assert doc2["a"]["x"] == 99
    assert tomlrt.dumps(doc1) == src
    assert tomlrt.dumps(doc2) == td("""
        [a]
        x = 99

        [[b]]
        y = 42
        [[b]]
        y = 3
        """)


def test_copy_table_subview_is_independent_and_round_trips() -> None:
    src = td("""
        [t]
        x = 1
        y = [ 1,2 ] # array
        """).replace("\n", "\r\n")
    doc = tomlrt.loads(src)
    t = doc.table("t")
    t2 = copy(t)
    assert tomlrt.dumps(t2) == td("""
        x = 1
        y = [ 1,2 ] # array
        """).replace("\n", "\r\n")
    t2["x"] = 99
    t2["y"].append(3)
    fresh = tomlrt.loads("prefix = 0\r\n")
    fresh["copy"] = t2
    assert tomlrt.dumps(fresh) == td("""
        prefix = 0

        [copy]
        x = 99
        y = [ 1,2,3 ] # array
        """).replace("\n", "\r\n")
    assert tomlrt.dumps(doc) == src


def test_deepcopy_inline_table_preserves_inline_shape() -> None:
    src = "x = { a = 1, b = 2 }\n"
    doc = tomlrt.loads(src)
    t = doc.table("x")
    t2 = deepcopy(t)
    fresh = tomlrt.loads("")
    fresh["y"] = t2
    assert tomlrt.dumps(fresh) == "y = { a = 1, b = 2 }\n"


def test_deepcopy_array_subview_does_not_double_cst() -> None:

    src = "xs = [1, 2, 3]\n"
    doc = tomlrt.loads(src)
    arr = doc.array("xs")
    arr2 = deepcopy(arr)
    assert list(arr2) == [1, 2, 3]
    # The CST must not have doubled items: appending one and rendering
    # the array node in isolation should reflect exactly four entries.
    arr2.append(4)
    assert list(arr2) == [1, 2, 3, 4]
    # Re-attach the detached copy to a fresh document and render through
    # the public API: any doubled CST items would surface here.
    fresh = tomlrt.loads("")
    fresh["ys"] = arr2
    assert tomlrt.dumps(fresh) == "ys = [1, 2, 3, 4]\n"
    # Original is untouched.
    assert tomlrt.dumps(doc) == src


@pytest.mark.parametrize("copier", [copy, deepcopy], ids=["copy", "deepcopy"])
def test_copy_aot_subview_preserves_layout_and_independence(
    copier: Callable[[AoT], AoT],
) -> None:
    src = td("""
        [[t]]
        x = 1 # first

        # second
        [[t]]
        x = 2
        """)
    doc = tomlrt.loads(src)
    aot = doc.aot("t")
    aot2 = copier(aot)
    assert len(aot2) == 2
    assert [dict(e) for e in aot2] == [{"x": 1}, {"x": 2}]
    # Mutations on the copy do not leak.
    aot2[0]["x"] = 99
    assert aot[0]["x"] == 1
    fresh = tomlrt.Document()
    fresh["copy"] = aot2
    assert tomlrt.dumps(fresh) == td("""
        [[copy]]
        x = 99 # first

        # second
        [[copy]]
        x = 2
        """)
    assert tomlrt.dumps(doc) == src


def test_copy_array_preserves_layout_and_independent_nested_values() -> None:
    src = td("""
        xs = [
          0x1, # keep
          [ 2,3 ],
        ]
        """)
    doc = tomlrt.loads(src)
    arr = doc.array("xs")
    arr2 = copy(arr)
    arr2.array(1).append(4)
    fresh = tomlrt.loads("")
    fresh["ys"] = arr2
    assert tomlrt.dumps(fresh) == td("""
        ys = [
          0x1, # keep
          [ 2,3,4 ],
        ]
        """)
    assert tomlrt.dumps(doc) == src


def test_copied_section_keeps_empty_aot_distinct_from_array() -> None:
    source = tomlrt.loads("[section]\narray = [] # ordinary\n")
    source.table("section")["pending"] = AoT()
    doc = Document()
    doc["copy"] = source.table("section")
    assert doc.table("copy").array("array") == []
    doc.table("copy").aot("pending").add({"id": 1})
    expected = td("""
        [copy]
        array = [] # ordinary

        [[copy.pending]]
        id = 1
        """)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()
    assert tomlrt.dumps(source) == td("""
        [section]
        array = [] # ordinary
        pending = []
        """)


def test_copied_aot_keeps_nested_empty_aots_in_their_entries() -> None:
    source = tomlrt.loads(
        td("""
        [[rows]]
        id = 1

        [[rows]]
        id = 2
        """)
    )
    for entry in source.aot("rows"):
        entry["pending"] = AoT()
    doc = Document()
    doc["copied"] = deepcopy(source.aot("rows"))
    rows = doc.aot("copied")
    assert rows[0].aot("pending") == []
    rows[1].aot("pending").add({"v": 3})
    expected = td("""
        [[copied]]
        id = 1
        pending = []

        [[copied]]
        id = 2

        [[copied.pending]]
        v = 3
        """)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()
    assert tomlrt.dumps(source) == td("""
        [[rows]]
        id = 1
        pending = []

        [[rows]]
        id = 2
        pending = []
        """)


def test_aot_factory_retains_a_deep_private_section() -> None:
    path = ("child",) * 1500
    body = f"{'.'.join(path)}.value = 1\n"
    doc = tomlrt.loads(f"root.{body}")
    source = doc.pop("root")
    assert isinstance(source, Table)
    rows = AoT([source])
    assert rows[0] is source
    copied = Document(rows[0])
    copied.table(path)["value"] = 2
    assert tomlrt.dumps(copied) == body.replace(" = 1", " = 2")
    assert tomlrt.dumps(Document(source)) == body
    assert tomlrt.dumps(doc) == ""


def test_whole_document_copy_keeps_bytes_and_empty_aot_kind() -> None:
    text = (
        td("""
        # title

        pending = []
        root = 0x2A # value

        [section]
        plain = []

        # ending
        """)
        .replace("\n", "\r\n", 3)
        .rstrip("\n")
    )
    source = tomlrt.loads(text)
    source["pending"] = AoT()
    assert tomlrt.dumps(source) == text
    copied = copy(source)
    constructed = Document(source)
    assert copied.aot("pending") == []
    assert constructed.aot("pending") == []
    assert copied.table("section").array("plain") == []
    assert tomlrt.dumps(copied) == text
    assert tomlrt.dumps(constructed) == text
    assert tomlrt.dumps(source) == text


def test_document_copy_preserves_root_mapping_order() -> None:
    source = Document({"sub": {"y": 2}, "a": 1})
    constructed = Document(source)
    copied = copy(source)
    assert list(source) == ["sub", "a"]
    assert list(constructed) == ["sub", "a"]
    assert list(copied) == ["sub", "a"]
    expected = td("""
        a = 1

        [sub]
        y = 2
        """)
    assert tomlrt.dumps(source) == expected
    assert tomlrt.dumps(constructed) == expected
    assert tomlrt.dumps(copied) == expected


def test_deepcopy_table_subview_supports_nested_mutation() -> None:

    src = td("""
        [t]
        [t.inner]
        x = 1
        """)
    doc = tomlrt.loads(src)
    t = doc.table("t")
    t2 = deepcopy(t)
    t2.table("inner")["x"] = 42
    assert t.table("inner")["x"] == 1
    assert tomlrt.dumps(doc) == src


def test_deepcopy_table_subview_recurses_into_aot_child() -> None:
    """A section table containing an AoT clones the AoT as typed entries."""
    src = td("""
        [t]
        [[t.items]]
        x = 1
        [[t.items]]
        x = 2
        """)
    doc = tomlrt.loads(src)
    t = doc.table("t")
    t2 = deepcopy(t)
    # The clone still exposes the AoT as a typed list of tables.
    items = t2.aot("items")
    assert [dict(e) for e in items] == [{"x": 1}, {"x": 2}]
    # Mutations on the clone do not leak back to the original.
    items[0]["x"] = 99
    assert t.aot("items")[0]["x"] == 1
    assert tomlrt.dumps(doc) == src


def test_copy_dotted_inline_view_preserves_quoted_keys_and_values() -> None:
    src = "cfg = { scope.'g'.\"x\"=0x0f, other=9, scope.'g'.inner . y = 1_000 }\n"
    doc = tomlrt.loads(src)
    cloned = copy(doc.table(("cfg", "scope", "g")))
    fresh = tomlrt.Document()
    fresh["picked"] = cloned
    out = tomlrt.dumps(fresh)
    assert out == 'picked = { "x"=0x0f, inner . y = 1_000 }\n'
    assert reparses(out) == fresh.to_dict()
    assert tomlrt.dumps(doc) == src


def test_deepcopy_dotted_inline_view_keeps_owned_comments_not_framing() -> None:
    src = td("""
        cfg = { # outer
          # first
          group.x = 0x0f, # x
          other = 0, # foreign
          # older

          # y
          group.'y' = [ 1,2 ], # y-tail
          # closing
        }
        """).replace("\n", "\r\n")
    doc = tomlrt.loads(src)
    cloned = deepcopy(doc.table("cfg.group"))
    fresh = tomlrt.loads("prefix = 0\r\n")
    fresh["picked"] = cloned
    cloned["x"] = 2
    out = tomlrt.dumps(fresh)
    assert out == td("""
        prefix = 0
        picked = {
          # first
          x = 2, # x
          # older

          # y
          'y' = [ 1,2 ], # y-tail
        }
        """).replace("\n", "\r\n")
    assert reparses(out) == fresh.to_dict()
    assert tomlrt.dumps(doc) == src


def test_copy_dotted_inline_view_keeps_blocks_before_leading_commas() -> None:
    src = td("""
        cfg = {
          other = 0
          # keep
          , group.x = 0x0f # x
          , other2 = 2
        }
        """)
    doc = tomlrt.loads(src)
    fresh = tomlrt.Document()
    fresh["picked"] = copy(doc.table("cfg.group"))
    out = tomlrt.dumps(fresh)
    assert out == td("""
        picked = {
          # keep
          x = 0x0f # x
        }
        """)
    assert reparses(out) == fresh.to_dict()
    assert tomlrt.dumps(doc) == src


def test_copy_dotted_inline_view_preserves_multiline_shape() -> None:
    src = "cfg = { group.x = 1,\n other = 2 }\n"
    doc = tomlrt.loads(src)
    fresh = tomlrt.Document()
    fresh["picked"] = copy(doc.table("cfg.group"))
    out = tomlrt.dumps(fresh)
    assert out == "picked = {\n x = 1,\n}\n"
    assert reparses(out) == fresh.to_dict()
    assert tomlrt.dumps(doc) == src


def test_copy_dotted_inline_view_leaves_discarded_tail_comments_untouched() -> None:
    src = td("""
        cfg = {
          group.items = [ 1 ],
          # unrelated tail
          other = [{ x = [2] }],
        }
        """)
    source = tomlrt.loads(src)
    target = tomlrt.Document()
    target["picked"] = copy(source.table("cfg.group"))
    target.table("picked").array("items").append(3)
    expected = td("""
        picked = {
          items = [ 1, 3 ],
        }
        """)
    assert tomlrt.dumps(target) == expected
    assert reparses(expected) == target.to_dict()
    assert tomlrt.dumps(source) == src


@pytest.mark.parametrize("operation", ["copy", "assign", "construct"])
def test_dotted_inline_extraction_keeps_nested_values_independent(
    operation: str,
) -> None:
    text = "cfg = { group.a=[ 1 ], foreign=[ 2 ], group.b={ x=0x03 } }\n"
    source = tomlrt.loads(text)
    group = source.table("cfg.group")
    if operation == "construct":
        doc = tomlrt.Document({"picked": group})
    else:
        doc = tomlrt.Document()
        doc["picked"] = copy(group) if operation == "copy" else group
    doc.table("picked").array("a").append(4)
    doc.table("picked.b")["x"] = 5
    expected = "picked = { a=[ 1, 4 ], b={ x=5 } }\n"
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()
    assert tomlrt.dumps(source) == text


def test_copy_empty_held_inline_navigator() -> None:
    doc = tomlrt.loads("cfg = { group.x = 1 }\n")
    group = doc.table("cfg.group")
    del group["x"]
    before = tomlrt.dumps(doc)
    fresh = tomlrt.Document()
    fresh["picked"] = copy(group)
    assert tomlrt.dumps(fresh) == "picked = {}\n"
    assert tomlrt.dumps(doc) == before


def test_view_copies_independently_copy_unmaterialized_payloads() -> None:
    source = tomlrt.Table.section({"raw": {"values": [1]}})
    shallow = copy(source)
    deep = deepcopy(source)
    shallow["raw"]["values"].append(2)
    deep["raw"]["values"].append(3)
    doc = tomlrt.Document()
    doc["original"] = source
    doc["shallow"] = shallow
    doc["deep"] = deep
    out = tomlrt.dumps(doc)
    assert out == td("""
        [original]
        raw = { values = [1] }

        [shallow]
        raw = { values = [1, 2] }

        [deep]
        raw = { values = [1, 3] }
        """)
    assert reparses(out) == doc.to_dict()


@pytest.mark.parametrize("aot", [False, True])
def test_view_copy_validates_factory_before_adopting_children(*, aot: bool) -> None:
    child = tomlrt.Table.inline({"x": 1})
    bad: Any = object()
    body = {"child": child, "bad": bad}
    value = tomlrt.AoT([body]) if aot else tomlrt.Table.section(body)
    with pytest.raises(TypeError, match="cannot convert object"):
        copy(value)
    with pytest.raises(TypeError, match="cannot convert object"):
        deepcopy(value)
    fresh = tomlrt.Document()
    fresh["child"] = child
    child["x"] = 2
    assert tomlrt.dumps(fresh) == "child = { x = 2 }\n"


def test_typed_container_assign_now_clones_from_other_doc() -> None:
    # Assigning a section table from one document into another
    # deep-clones it; the two views are independent thereafter.
    src = tomlrt.loads("[a]\nx = 1\n")
    dst = tomlrt.loads("")
    dst["a"] = src["a"]
    assert tomlrt.dumps(dst) == "[a]\nx = 1\n"
    assert src["a"] is not dst["a"]
    src["a"]["x"] = 99
    assert dst["a"]["x"] == 1


class _Zone(tzinfo):
    """A time zone that can change after a date-time has used it."""

    def __init__(self) -> None:
        self.hours = 0

    @override
    def utcoffset(self, _dt: datetime | None) -> timedelta:
        return timedelta(hours=self.hours)

    @override
    def dst(self, _dt: datetime | None) -> timedelta:
        return timedelta(0)

    @override
    def tzname(self, _dt: datetime | None) -> str:
        return f"offset-{self.hours}"


class _Labelled(int):
    def __init__(self, _value: int) -> None:
        self.labels = ["original"]


_LABELLED_TOML = td("""
    [s]
    n = 0x2
    xs = [2, [2]] # keep
    t = { a.n = 2, b = [{ n = 2 }] }
    at = 2020-01-01T00:00:00+00:00

    [[s.rows]]
    n = 2
    """)


def _labelled_document(n: _Labelled, at: datetime) -> Document:
    doc = tomlrt.loads(_LABELLED_TOML)
    s = doc.table("s")
    s["n"] = s.array("xs")[0] = s.array("xs").array(1)[0] = n
    s.table("t.a")["n"] = s.table("t").array("b").table(0)["n"] = n
    s.aot("rows")[0]["n"] = n
    s["at"] = at
    return doc


def _labelled_values(s: Any) -> list[_Labelled]:
    return [
        s["n"],
        s["xs"][0],
        s["xs"][1][0],
        s["t"]["a"]["n"],
        s["t"]["b"][0]["n"],
        s["rows"][0]["n"],
    ]


@pytest.mark.parametrize(
    "copier",
    [
        lambda doc: deepcopy(doc)["s"],
        lambda doc: deepcopy(doc["s"]),
        lambda doc: doc.to_dict()["s"],
        lambda doc: doc["s"].to_dict(),
    ],
    ids=["document", "table", "exported-document", "exported-table"],
)
def test_deep_copies_have_their_own_mutable_scalars(
    copier: Callable[[Document], Any],
) -> None:
    n, zone = _Labelled(2), _Zone()
    doc = _labelled_document(n, datetime(2020, 1, 1, tzinfo=zone))
    copied = copier(doc)
    n.labels.append("changed")
    zone.hours = 3

    values = _labelled_values(copied)
    assert all(type(value) is _Labelled for value in values)
    assert values[0].labels == ["original"]
    assert all(value is values[0] for value in values)
    assert copied["at"].tzname() == "offset-0"
    assert all(value is n for value in _labelled_values(doc["s"]))

    # A copy of the copy takes the scalars it shows, not the original's.
    again = Document({"s": copied})
    assert all(value is values[0] for value in _labelled_values(again["s"]))
    expected = _LABELLED_TOML.replace("0x2", "2")
    assert tomlrt.dumps(doc) == expected
    if isinstance(copied, Table):
        assert tomlrt.dumps(again) == expected


def test_deepcopy_of_a_factory_has_its_own_mutable_scalars() -> None:
    n = _Labelled(2)
    array = Array([n])
    source = Table.section({"n": n, "raw": {"n": [n]}, "xs": array})
    copied = deepcopy(source)
    n.labels.append("changed")
    values = [copied["n"], copied["raw"]["n"][0], copied.array("xs")[0]]
    assert values[0].labels == ["original"]
    assert all(value is values[0] for value in values)
    assert source["n"] is array[0] is n


def test_deepcopy_shares_scalars_with_the_rest_of_the_copied_structure() -> None:
    n = _Labelled(2)
    doc = Document({"n": n})
    copied = deepcopy({"doc": doc, "n": n})
    copied_doc, copied_n = copied["doc"], copied["n"]
    assert isinstance(copied_doc, Document)
    assert copied_doc["n"] is copied_n
    assert copied_n is not n


def test_only_deep_copies_separate_a_mutable_scalar() -> None:
    n = _Labelled(2)
    source = Document({"s": {"n": n, "xs": [n]}})
    assigned = Document()
    assigned["s"] = source["s"]
    n.labels.append("changed")
    for doc in (source, assigned, copy(source), Document(source)):
        s = doc.table("s")
        assert s["n"] is s.array("xs")[0] is n
    assert deepcopy(source).table("s")["n"] is not n


def test_assignment_and_dumping_do_not_copy_scalars() -> None:
    class Uncopyable(int):
        def __deepcopy__(self, _memo: dict[int, object]) -> int:
            raise AssertionError

    n = Uncopyable(2)
    doc = Document({"a": {"n": n}})
    doc["b"] = doc["a"]
    assert doc["b"]["n"] is copy(doc)["a"]["n"] is n
    assert tomlrt.dumps(doc) == td("""
        [a]
        n = 2

        [b]
        n = 2
        """)


def test_factory_deepcopy_isolates_mutable_scalar_payloads() -> None:
    zone = _Zone()
    value = datetime(2020, 1, 1, tzinfo=zone)
    source = Table.section({"values": [value, value], "count": _Labelled(2)})
    cloned = deepcopy(source)
    zone.hours = 3
    count = source["count"]
    assert isinstance(count, _Labelled)
    count.labels.append("changed")
    copied_count = cloned["count"]
    assert isinstance(copied_count, _Labelled)
    assert copied_count.labels == ["original"]
    doc = Document()
    doc["copy"] = cloned
    values = doc.table("copy").array("values")
    assert values[0] is values[1]
    expected = td("""
        [copy]
        values = [2020-01-01T00:00:00+00:00, 2020-01-01T00:00:00+00:00]
        count = 2
        """)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()


def test_exports_isolate_mutable_scalar_payloads() -> None:
    zone = _Zone()
    value = datetime(2020, 1, 1, tzinfo=zone)
    count = _Labelled(2)
    doc = Document()
    doc["values"] = Array([value, value])
    doc["count"] = count
    exported = doc.to_dict()
    exported_list = doc.array("values").to_list()
    zone.hours = 3
    count.labels.append("changed")
    assert exported["values"][0] is exported["values"][1]
    assert exported_list[0] is exported_list[1]
    assert exported["values"][0].utcoffset() == timedelta(0)
    assert exported_list[0].utcoffset() == timedelta(0)
    assert exported["count"].labels == ["original"]
    expected = td("""
        values = [2020-01-01T00:00:00+00:00, 2020-01-01T00:00:00+00:00]
        count = 2
        """)
    assert tomlrt.dumps(doc) == expected
    assert tomlrt.dumps(exported) == expected
    assert tomlrt.dumps({"values": exported_list}) == td("""
        values = [2020-01-01T00:00:00+00:00, 2020-01-01T00:00:00+00:00]
        """)


def test_serializing_mapping_does_not_copy_scalar_payloads() -> None:
    class NonCopyableInt(int):
        def __deepcopy__(self, _memo: dict[int, object]) -> Self:
            msg = "serialization must not copy"
            raise AssertionError(msg)

    assert tomlrt.dumps({"value": NonCopyableInt(2)}) == "value = 2\n"


def test_deepcopy_keeps_a_document_connected_to_its_views() -> None:
    doc = tomlrt.loads(
        td("""
        a.x = 1
        [s]
        xs = [{ n = 1 }]
        [[rows]]
        n = 1
        """)
    )
    # Leave the keys in a different order from the file.
    doc["a"] = doc.pop("a")
    s = doc.table("s")
    views = [s, s.array("xs"), s.array("xs")[0], doc["rows"], doc["rows"][0], doc["a"]]
    whole: list[Any] = [doc, *views]
    copied, *held = deepcopy(whole)
    s2 = copied["s"]
    expected = [s2, s2["xs"], s2["xs"][0], copied["rows"], copied["rows"][0]]
    expected.append(copied["a"])
    assert all(x is y for x, y in zip(held, expected, strict=True))
    assert not any(x is y for x, y in zip(held, views, strict=True))


def test_deepcopy_follows_a_scalar_back_to_the_views_that_hold_it() -> None:
    class Linked(int):
        owners: list[object]

    n = Linked(1)
    doc = tomlrt.loads(
        td("""
        [s]
        xs = [0]
        """)
    )
    s, xs = doc.table("s"), doc.table("s").array("xs")
    xs[0] = n
    n.owners = [doc, s, xs]
    copied = deepcopy(doc)
    s2 = copied.table("s")
    owners = s2.array("xs")[0].owners
    assert owners[0] is copied
    assert owners[1] is s2
    assert owners[2] is s2.array("xs")
