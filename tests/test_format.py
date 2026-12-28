"""Tests for `Container.format()` and `Array.format()`."""

from __future__ import annotations

from copy import copy
from inspect import Parameter, signature
from typing import TYPE_CHECKING, TypedDict

import pytest
import tomli

import tomlrt
from _helpers import reparses, td
from tomlrt import TOMLError, _format
from tomlrt._container import _host_kv_slot
from tomlrt._slots import KVSlot

if TYPE_CHECKING:
    from tomlrt._values import ArrayValue, InlineTableValue


class _InvalidFormatOptions(TypedDict, total=False):
    indent: int
    eol_comment_spaces: int


def _roundtrip(src: str, *, comments: bool = True) -> str:
    doc = tomlrt.loads(src)
    doc.format(options=tomlrt.FormatOptions(normalize_comments=comments))
    return tomlrt.dumps(doc)


def test_idempotent() -> None:
    src = td("""
        [foo]
        a    =   1
        b=2
        arr = [1,2 ,3]
    """)
    once = _roundtrip(src)
    doc = tomlrt.loads(once)
    doc.format()
    twice = tomlrt.dumps(doc)
    assert once == twice


def test_format_keeps_comment_after_last_array_item() -> None:
    src = td("""
        a = [
          1,
          2, # eol
          # trailing
        ]
    """)
    once = _roundtrip(src)
    assert once == src
    doc = tomlrt.loads(once)
    doc.format()
    assert tomlrt.dumps(doc) == once


def test_kv_spacing() -> None:
    src = td("""
        a   =1
        b=2
    """)
    assert _roundtrip(src) == td("""
        a = 1
        b = 2
    """)


def test_top_level_key_indent_is_removed() -> None:
    assert _roundtrip("  a=1\n") == "a = 1\n"


def test_dotted_key_normalised() -> None:
    src = "a . b   .  c = 1\n"
    assert _roundtrip(src) == "a.b.c = 1\n"


def test_header_brackets() -> None:
    src = td("""
        [  a . b  ]
        x = 1
    """)
    assert _roundtrip(src) == td("""
        [a.b]
        x = 1
    """)


def test_inter_kv_blank_collapses() -> None:
    src = td("""
        a = 1


        b = 2
    """)
    assert _roundtrip(src) == td("""
        a = 1
        b = 2
    """)


def test_inter_section_blank_canonical() -> None:
    src = td("""
        [a]
        x = 1



        [b]
        y = 2
    """)
    assert _roundtrip(src) == td("""
        [a]
        x = 1

        [b]
        y = 2
    """)


def test_two_sections_touching_get_blank() -> None:
    src = td("""
        [a]
        x = 1
        [b]
        y = 2
    """)
    assert _roundtrip(src) == td("""
        [a]
        x = 1

        [b]
        y = 2
    """)


def test_orphan_comment_block_preserved() -> None:
    src = td("""
        a = 1

        # orphan one
        # orphan two

        # attached
        b = 2
    """)
    assert _roundtrip(src) == td("""
        a = 1

        # orphan one
        # orphan two

        # attached
        b = 2
    """)


def test_blank_runs_between_comment_blocks_collapse() -> None:
    src = td("""
        a = 1


        # orphan



        # attached
        b = 2
    """)
    assert _roundtrip(src) == td("""
        a = 1

        # orphan

        # attached
        b = 2
    """)


def test_blank_above_orphan_preserved_when_collapsing() -> None:
    # The structural blank between sibling KVs normally collapses to
    # zero, but if there's an orphan / attached comment block above
    # the next slot the blank stays so the block is visually
    # separated from the previous slot.
    src = td("""
        a = 1


        # orphan
        b = 2
    """)
    assert _roundtrip(src) == td("""
        a = 1

        # orphan
        b = 2
    """)


def test_single_line_inline_array() -> None:
    src = "arr = [1,2 ,3 ]\n"
    assert _roundtrip(src) == "arr = [1, 2, 3]\n"


def test_inline_table_single_line() -> None:
    src = "t = {a=1,b=2}\n"
    assert _roundtrip(src) == "t = { a = 1, b = 2 }\n"


def test_empty_inline_values_lose_padding_on_one_line() -> None:
    doc = tomlrt.loads(
        td("""
        a = [  ]
        t = {  }
        b = [
        ]
        u = {
        }
    """)
    )
    doc.format()
    doc.array("b").set_multiline(multiline=False)
    doc.table("u").set_multiline(multiline=False)
    assert tomlrt.dumps(doc) == td("""
        a = []
        t = {}
        b = []
        u = {}
    """)


def test_multiline_array_preserved_shape() -> None:
    src = td("""
        arr = [
          1,
          2,
          3,
        ]
    """)
    assert _roundtrip(src) == td("""
        arr = [
          1,
          2,
          3,
        ]
    """)


def test_multiline_array_drops_blank_only_line_before_closing_bracket() -> None:
    doc = tomlrt.loads(
        td("""
        a = [
          1,

        ]
        """)
    )

    doc.array("a").format()

    assert tomlrt.dumps(doc) == td("""
        a = [
          1,
        ]
    """)


def test_multiline_inline_table_drops_blank_only_line_before_closing_brace() -> None:
    doc = tomlrt.loads(
        td("""
        a = {
          x = 1,

        }
        """)
    )

    doc.table("a").format()

    assert tomlrt.dumps(doc) == td("""
        a = {
          x = 1,
        }
    """)


def test_format_options_omit_multiline_trailing_comma() -> None:
    src = td("""
        items = [
          1,
          2,
        ]
    """)
    doc = tomlrt.loads(src)
    options = tomlrt.FormatOptions(multiline_trailing_comma=False)
    doc.format(options=options)
    expected = td("""
        items = [
          1,
          2
        ]
    """)
    assert tomlrt.dumps(doc) == expected
    assert tomli.loads(expected) == {"items": [1, 2]}
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected


def test_no_trailing_comma_preserves_final_item_eol_comment() -> None:
    src = td("""
        items = [
          1,
          2, # final
        ]
    """)
    doc = tomlrt.loads(src)
    doc.array("items").format(
        options=tomlrt.FormatOptions(multiline_trailing_comma=False)
    )
    assert tomlrt.dumps(doc) == td("""
        items = [
          1,
          2 # final
        ]
    """)


def test_no_trailing_comma_recurses_through_arrays_and_inline_tables() -> None:
    src = td("""
        outer = [
          {
            values = [
              1,
            ],
            table = {
              value = 2,
            },
          },
        ]
    """)
    doc = tomlrt.loads(src)
    doc.format(options=tomlrt.FormatOptions(multiline_trailing_comma=False))
    assert tomlrt.dumps(doc) == td("""
        outer = [
          {
            values = [
              1
            ],
            table = {
              value = 2
            }
          }
        ]
    """)


def test_no_trailing_comma_preserves_empty_array_and_crlf() -> None:
    src = td("""
        items = [
        ]
    """).replace("\n", "\r\n")
    doc = tomlrt.loads(src)
    doc.format(options=tomlrt.FormatOptions(multiline_trailing_comma=False))
    assert tomlrt.dumps(doc) == src


def test_append_after_format_without_trailing_comma_preserves_style() -> None:
    src = td("""
        items = [
          1,
          2, # final
        ]
    """)
    doc = tomlrt.loads(src)
    items = doc.array("items")
    items.format(options=tomlrt.FormatOptions(multiline_trailing_comma=False))
    items.append(3)
    assert tomlrt.dumps(doc) == td("""
        items = [
          1,
          2, # final
          3
        ]
    """)


def test_comma_first_array_keeps_comment() -> None:
    # A comma-first layout has the item's EOL comment ahead of the comma.
    src = td("""
        a = [
              1 # comma is on the next line
             ,2
            ]
    """)
    assert _roundtrip(src) == td("""
        a = [
          1, # comma is on the next line
          2,
        ]
    """)


def test_comma_first_inline_table_keeps_comment() -> None:
    src = td("""
        t = {
              a = 1 # comma is on the next line
             ,b = 2
            }
    """)
    assert _roundtrip(src) == td("""
        t = {
          a = 1, # comma is on the next line
          b = 2,
        }
    """)


def test_comma_first_leading_blocks_remain_leading_when_formatted() -> None:
    src = td("""
        a = [
              1
              # array leading
             ,2
            ]
        t = {
              a = 1
              # inline leading
             ,b = 2
            }
    """)
    doc = tomlrt.loads(src)
    doc.format()
    assert tomlrt.dumps(doc) == td("""
        a = [
          1,
          # array leading
          2,
        ]
        t = {
          a = 1,
          # inline leading
          b = 2,
        }
    """)


def test_format_preserves_final_block_after_closed_item_row() -> None:
    src = td("""
        x = [
          1, # eol

          # closing
        ]
    """)
    doc = tomlrt.loads(src)
    doc.array("x").format()
    assert tomlrt.dumps(doc) == src


def test_format_preserves_final_block_after_open_item_row() -> None:
    src = td("""
        x = [
          1,

          # closing
        ]
    """)
    doc = tomlrt.loads(src)
    doc.array("x").format()
    assert tomlrt.dumps(doc) == src


@pytest.mark.parametrize(
    "options",
    [
        tomlrt.FormatOptions(multiline_trailing_comma=True),
        tomlrt.FormatOptions(multiline_trailing_comma=False),
    ],
)
def test_comma_first_array_keeps_post_comma_comment(
    options: tomlrt.FormatOptions,
) -> None:
    src = td("""
        a = [
          1
          , # after comma
          2
        ]
    """)
    doc = tomlrt.loads(src)
    doc.format(options=options)
    expected = (
        td("""
            a = [
              1, # after comma
              2,
            ]
        """)
        if options.multiline_trailing_comma
        else td("""
            a = [
              1, # after comma
              2
            ]
        """)
    )
    assert tomlrt.dumps(doc) == expected


@pytest.mark.parametrize(
    "options",
    [
        tomlrt.FormatOptions(multiline_trailing_comma=True),
        tomlrt.FormatOptions(multiline_trailing_comma=False),
    ],
)
def test_comma_first_inline_table_keeps_post_comma_comment(
    options: tomlrt.FormatOptions,
) -> None:
    src = td("""
        t = {
          a = 1
          , # after comma
          b = 2
        }
    """)
    doc = tomlrt.loads(src)
    doc.format(options=options)
    expected = (
        td("""
            t = {
              a = 1, # after comma
              b = 2,
            }
        """)
        if options.multiline_trailing_comma
        else td("""
            t = {
              a = 1, # after comma
              b = 2
            }
        """)
    )
    assert tomlrt.dumps(doc) == expected


@pytest.mark.parametrize(
    "options",
    [
        tomlrt.FormatOptions(multiline_trailing_comma=True),
        tomlrt.FormatOptions(multiline_trailing_comma=False),
    ],
)
def test_comma_first_array_keeps_comments_on_both_sides(
    options: tomlrt.FormatOptions,
) -> None:
    src = td("""
        a = [
          1 # before comma
          , # after comma
          2
        ]
    """)
    doc = tomlrt.loads(src)
    doc.format(options=options)
    expected = (
        td("""
            a = [
              1, # before comma
              # after comma
              2,
            ]
        """)
        if options.multiline_trailing_comma
        else td("""
            a = [
              1, # before comma
              # after comma
              2
            ]
        """)
    )
    assert tomlrt.dumps(doc) == expected


@pytest.mark.parametrize(
    "options",
    [
        tomlrt.FormatOptions(multiline_trailing_comma=True),
        tomlrt.FormatOptions(multiline_trailing_comma=False),
    ],
)
def test_comma_first_inline_table_keeps_comments_on_both_sides(
    options: tomlrt.FormatOptions,
) -> None:
    src = td("""
        t = {
          a = 1 # before comma
          , # after comma
          b = 2
        }
    """)
    doc = tomlrt.loads(src)
    doc.format(options=options)
    expected = (
        td("""
            t = {
              a = 1, # before comma
              # after comma
              b = 2,
            }
        """)
        if options.multiline_trailing_comma
        else td("""
            t = {
              a = 1, # before comma
              # after comma
              b = 2
            }
        """)
    )
    assert tomlrt.dumps(doc) == expected


def test_comma_first_multiple_comments_with_zero_indent() -> None:
    src = td("""
        a = [
          1 # before comma
          , # after comma
          2
        ]
    """)
    doc = tomlrt.loads(src)
    doc.format(
        options=tomlrt.FormatOptions(
            indent=0,
            multiline_trailing_comma=False,
        )
    )
    assert tomlrt.dumps(doc) == td("""
        a = [
        1, # before comma
        # after comma
        2
        ]
    """)


def test_nested_multiline_array_indents_per_depth() -> None:
    src = td("""
        outer = [
        [
        1,
        2,
        ],
        [
        3,
        4,
        ],
        ]
    """)
    assert _roundtrip(src) == td("""
        outer = [
          [
            1,
            2,
          ],
          [
            3,
            4,
          ],
        ]
    """)


def test_nested_multiline_table_indents_per_depth() -> None:
    src = td("""
        outer = {
        a = {
        x = 1,
        y = 2,
        },
        b = {
        x = 3,
        y = 4,
        },
        }
    """)
    assert _roundtrip(src) == td("""
        outer = {
          a = {
            x = 1,
            y = 2,
          },
          b = {
            x = 3,
            y = 4,
          },
        }
    """)


def test_nested_array_in_multiline_table_indents() -> None:
    src = td("""
        outer = {
        items = [
        1,
        2,
        ],
        }
    """)
    assert _roundtrip(src) == td("""
        outer = {
          items = [
            1,
            2,
          ],
        }
    """)


def test_nested_table_in_multiline_array_indents() -> None:
    src = td("""
        outer = [
        {
        x = 1,
        y = 2,
        },
        {
        x = 3,
        y = 4,
        },
        ]
    """)
    assert _roundtrip(src) == td("""
        outer = [
          {
            x = 1,
            y = 2,
          },
          {
            x = 3,
            y = 4,
          },
        ]
    """)


def test_format_options_indent_recurses_through_inline_values() -> None:
    src = td("""
        outer = [
        { nested = [
        1,
        ] },
        ]
    """)
    doc = tomlrt.loads(src)
    doc.format(options=tomlrt.FormatOptions(indent=4))
    assert tomlrt.dumps(doc) == td("""
        outer = [
            { nested = [
                1,
            ] },
        ]
    """)


def test_array_scoped_format_preserves_outer_indent_with_custom_step() -> None:
    src = td("""
        outer = [
          { nested = [
             1,
          ] },
        ]
    """)
    doc = tomlrt.loads(src)
    doc.array("outer").table(0).array("nested").format(
        options=tomlrt.FormatOptions(indent=4)
    )
    assert tomlrt.dumps(doc) == td("""
        outer = [
          { nested = [
              1,
          ] },
        ]
    """)


def test_table_scoped_format_preserves_outer_indent_with_custom_step() -> None:
    src = td("""
        outer = [
          { nested = {
             value=1,
          } },
        ]
    """)
    doc = tomlrt.loads(src)
    doc.array("outer").table(0).table("nested").format(
        options=tomlrt.FormatOptions(indent=4)
    )
    assert tomlrt.dumps(doc) == td("""
        outer = [
          { nested = {
              value = 1,
          } },
        ]
    """)


def test_single_line_scoped_format_indents_nested_value_from_its_own_row() -> None:
    src = td("""
        [s]
          outer = [ {
            value=1,
          } ]
          t = { u = {
            a=1,
          } }
    """)
    doc = tomlrt.loads(src)
    doc["s"].array("outer").format(options=tomlrt.FormatOptions(indent=4))
    doc["s"].table("t").format()
    out = tomlrt.dumps(doc)
    assert out == td("""
        [s]
          outer = [{
              value = 1,
          }]
          t = { u = {
            a = 1,
          } }
    """)
    assert reparses(out) == {"s": {"outer": [{"value": 1}], "t": {"u": {"a": 1}}}}


def test_scoped_format_indents_multiline_siblings_from_the_enclosing_row() -> None:
    doc = tomlrt.loads(
        td("""
        rows = [
          {a=0, b=0},
          {a=[
            1], b=[
            2]},
        ]
        """)
    )
    doc.array("rows").table(1).format()
    assert tomlrt.dumps(doc) == td("""
        rows = [
          {a=0, b=0},
          { a = [
            1,
          ], b = [
            2,
          ] },
        ]
        """)


def test_scoped_format_realigns_a_misaligned_closing_bracket() -> None:
    """A scoped format lines the bracket up with the row the value starts on.

    Where the value sits is the only signal; the column the closing
    bracket was authored at is not one, so `format()` and
    `set_multiline()` give the same answer for the same value.
    """
    src = td("""
        [s]
          a = [
        1,
        ]
          t = {
        b = 1,
        }
    """)
    expected = td("""
        [s]
          a = [
            1,
          ]
          t = {
            b = 1,
          }
    """)
    doc = tomlrt.loads(src)
    doc["s"].array("a").format()
    doc["s"].table("t").format()
    out = tomlrt.dumps(doc)
    assert out == expected
    doc["s"].array("a").format()
    doc["s"].table("t").format()
    assert tomlrt.dumps(doc) == expected
    assert reparses(out) == {"s": {"a": [1], "t": {"b": 1}}}

    doc = tomlrt.loads(src)
    # `set_multiline` indents absolutely where `FormatOptions` steps in
    # from the enclosing row; both close the bracket in the same place.
    doc["s"].array("a").set_multiline(multiline=True, indent=4)
    doc["s"].table("t").set_multiline(multiline=True, indent=4)
    assert tomlrt.dumps(doc) == expected


def test_format_options_zero_indent() -> None:
    src = td("""
        outer = [
          [
            1,
          ],
        ]
    """)
    doc = tomlrt.loads(src)
    doc.format(options=tomlrt.FormatOptions(indent=0))
    assert tomlrt.dumps(doc) == td("""
        outer = [
        [
        1,
        ],
        ]
    """)


def test_aot_recursion() -> None:
    src = td("""
        [[a]]
        x=  1

        [[a]]
        x=2
    """)
    assert _roundtrip(src) == td("""
        [[a]]
        x = 1

        [[a]]
        x = 2
    """)


def test_comments_false_keeps_comment_text() -> None:
    src = td("""
        a = 1   #foo
        b = 2   #   bar
    """)
    assert _roundtrip(src, comments=False) == td("""
        a = 1 #foo
        b = 2 #   bar
    """)


def test_comments_true_normalises_text() -> None:
    src = "a = 1 #foo\nb = 2 #   bar\nc = 3 # baz   \n"
    assert _roundtrip(src, comments=True) == td("""
        a = 1 # foo
        b = 2 # bar
        c = 3 # baz
    """)


def test_format_options_eol_comment_spaces_cover_supported_comments() -> None:
    src = td("""
        top=1#top
        array = [
          1,#array
        ]
        table = {
          value=1,#entry
        }
        [section]#header
        x=1
    """)
    doc = tomlrt.loads(src)
    doc.format(options=tomlrt.FormatOptions(eol_comment_spaces=3))
    assert tomlrt.dumps(doc) == td("""
        top = 1   # top
        array = [
          1,   # array
        ]
        table = {
          value = 1,   # entry
        }

        [section]   # header
        x = 1
    """)


def test_format_options_zero_eol_comment_spaces() -> None:
    src = td("""
        key = 1   # key
        values = [
          1,   # item
        ]
    """)
    doc = tomlrt.loads(src)
    doc.format(options=tomlrt.FormatOptions(eol_comment_spaces=0))
    assert tomlrt.dumps(doc) == td("""
        key = 1# key
        values = [
          1,# item
        ]
    """)


def test_comment_spacing_is_independent_of_text_normalization() -> None:
    src = td("""
        key=1#   text
        values = [
          1,#   item
        ]
    """)
    doc = tomlrt.loads(src)
    doc.format(
        options=tomlrt.FormatOptions(
            normalize_comments=False,
            eol_comment_spaces=2,
        )
    )
    assert tomlrt.dumps(doc) == td("""
        key = 1  #   text
        values = [
          1,  #   item
        ]
    """)


def test_eol_comment_spacing_preserves_opening_bracket_spacing() -> None:
    src = td("""
        values = [   # opening
          1, # item
        ]
    """)
    doc = tomlrt.loads(src)
    doc.format(options=tomlrt.FormatOptions(eol_comment_spaces=2))
    assert tomlrt.dumps(doc) == td("""
        values = [   # opening
          1,  # item
        ]
    """)


def test_eol_comment_spacing_preserves_crlf() -> None:
    src = td("""
        values = [
          1,# item
        ]
    """).replace("\n", "\r\n")
    doc = tomlrt.loads(src)
    doc.array("values").format(options=tomlrt.FormatOptions(eol_comment_spaces=2))
    assert tomlrt.dumps(doc) == td("""
        values = [
          1,  # item
        ]
    """).replace("\n", "\r\n")


def test_nested_empty_inline_table_formats_bracket_comments() -> None:
    src = td("""
        outer = [
          {   #opening
        #closing
          },
        ]
    """)
    expected = td("""
        outer = [
          {   # opening
            # closing
          },
        ]
    """)
    doc = tomlrt.loads(src)
    assert tomlrt.dumps(doc) == src
    doc.format()
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()
    doc.format()
    assert tomlrt.dumps(doc) == expected


def test_nested_array_bracket_comments_preserve_unnormalized_text() -> None:
    src = td("""
        outer = [
          [   #opening
            1,#item
        #closing
          ],
        ]
    """)
    expected = td("""
        outer = [
          [   #opening
            1, #item
            #closing
          ],
        ]
    """)
    doc = tomlrt.loads(src)
    assert tomlrt.dumps(doc) == src
    options = tomlrt.FormatOptions(normalize_comments=False)
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected


def test_scalar_text_does_not_determine_outer_shape() -> None:
    src = td("""
        array = ['''first
        # literal content
        last''']
        table = { text = '''first
        # literal content
        last''' }
    """)
    doc = tomlrt.loads(src)
    assert tomlrt.dumps(doc) == src
    doc.format()
    assert tomlrt.dumps(doc) == src
    assert reparses(src) == doc.to_dict()


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        (
            tomlrt.QuoteStyle.PRESERVE,
            td(r"""
                'key' = 'hello'
                "spaced key" = "say \"hi\""
                plain = "it's"
                path = 'C:\Users'
                line = "line\nbreak"

                [section.'child']
                value = '''
                multi
                line'''
            """),
        ),
        (
            tomlrt.QuoteStyle.DOUBLE,
            td(r'''
                "key" = "hello"
                "spaced key" = 'say "hi"'
                plain = "it's"
                path = 'C:\Users'
                line = "line\nbreak"

                [section."child"]
                value = """
                multi
                line"""
            '''),
        ),
        (
            tomlrt.QuoteStyle.SINGLE,
            td(r"""
                'key' = 'hello'
                'spaced key' = 'say "hi"'
                plain = "it's"
                path = 'C:\Users'
                line = "line\nbreak"

                [section.'child']
                value = '''
                multi
                line'''
            """),
        ),
    ],
)
def test_quote_style_formats_values_and_keys(
    style: tomlrt.QuoteStyle, expected: str
) -> None:
    source = td(r"""
        'key'='hello'
        "spaced key"="say \"hi\""
        plain="it's"
        path='C:\Users'
        line="line\nbreak"
        [section.'child']
        value = '''
        multi
        line'''
    """)
    doc = tomlrt.loads(source)
    before = doc.to_dict()
    options = tomlrt.FormatOptions(quote_style=style)
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == before
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected


def test_quote_style_formats_dotted_and_inline_keys_and_nested_values() -> None:
    source = td(r"""
        'outer'.'k' = 'v'
        "a\"b" = "say \"hi\""
        data = { "inner".'name' = ["hello", "it's"] }
        [section."head"]
        "child" = 'x'
    """)
    expected = td(r"""
        'outer'.'k' = 'v'
        'a"b' = 'say "hi"'
        data = { 'inner'.'name' = ['hello', "it's"] }

        [section.'head']
        'child' = 'x'
    """)
    doc = tomlrt.loads(source)
    before = doc.to_dict()
    doc.format(options=tomlrt.FormatOptions(quote_style=tomlrt.QuoteStyle.SINGLE))
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == before


def test_quote_style_keeps_escape_spellings_when_quotes_do_not_change() -> None:
    tab = "\t"
    source = td(r"""
        "unicode" = "\u0041"
        "mixed" = "a'b\"c"
        "tab" = "a\tb"
    """)
    expected = td(rf"""
        'unicode' = 'A'
        'mixed' = "a'b\"c"
        'tab' = 'a{tab}b'
    """)
    doc = tomlrt.loads(source)
    before = doc.to_dict()
    doc.format(options=tomlrt.FormatOptions(quote_style=tomlrt.QuoteStyle.SINGLE))
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == before
    doc.format(options=tomlrt.FormatOptions(quote_style=tomlrt.QuoteStyle.DOUBLE))
    assert tomlrt.dumps(doc) == td(rf"""
        "unicode" = "A"
        "mixed" = "a'b\"c"
        "tab" = "a{tab}b"
    """)


@pytest.mark.parametrize(
    ("source", "style", "expected"),
    [
        (
            """a = '''say "hi"'''\n""",
            tomlrt.QuoteStyle.DOUBLE,
            '''a = """say "hi""""\n''',
        ),
        (
            '''a = """it's"""\n''',
            tomlrt.QuoteStyle.SINGLE,
            "a = '''it's'''\n",
        ),
        (
            '''a = """a''b"""\n''',
            tomlrt.QuoteStyle.SINGLE,
            "a = '''a''b'''\n",
        ),
        (
            '''a = """a''' + "'''b" + '"""\n',
            tomlrt.QuoteStyle.SINGLE,
            '''a = """a''' + "'''b" + '"""\n',
        ),
        (
            'a = """a""\\"b"""\n',
            tomlrt.QuoteStyle.DOUBLE,
            "a = '''a\"\"\"b'''\n",
        ),
        (
            'a = """ends""""\n',
            tomlrt.QuoteStyle.SINGLE,
            """a = '''ends"'''\n""",
        ),
        (
            "a = '''ends''''\n",
            tomlrt.QuoteStyle.DOUBLE,
            '''a = """ends'"""\n''',
        ),
        (
            "a = '''C:\\Users'''\n",
            tomlrt.QuoteStyle.DOUBLE,
            "a = '''C:\\Users'''\n",
        ),
        (
            'a = """first \\\n  second"""\n',
            tomlrt.QuoteStyle.SINGLE,
            'a = """first \\\n  second"""\n',
        ),
        (
            'a = """first\\nsecond"""\n',
            tomlrt.QuoteStyle.SINGLE,
            'a = """first\\nsecond"""\n',
        ),
        (
            'a = """\\n\\\n  """\n',
            tomlrt.QuoteStyle.SINGLE,
            'a = """\\n\\\n  """\n',
        ),
        (
            'a = """a\\n\\\n  b"""\n',
            tomlrt.QuoteStyle.SINGLE,
            'a = """a\\n\\\n  b"""\n',
        ),
    ],
)
def test_quote_style_multiline_boundaries(
    source: str, style: tomlrt.QuoteStyle, expected: str
) -> None:
    doc = tomlrt.loads(source)
    before = doc.to_dict()
    options = tomlrt.FormatOptions(quote_style=style)
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == before
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected


@pytest.mark.parametrize(
    ("source", "style", "expected"),
    [
        (
            "a = '''\r\n\r\nhi\r\nthere'''\r\n",
            tomlrt.QuoteStyle.DOUBLE,
            'a = """\r\n\r\nhi\r\nthere"""\r\n',
        ),
        (
            'a = """\\r\\n\\\r\n  """\r\n',
            tomlrt.QuoteStyle.SINGLE,
            'a = """\\r\\n\\\r\n  """\r\n',
        ),
    ],
)
def test_quote_style_preserves_multiline_opening_and_crlf(
    source: str, style: tomlrt.QuoteStyle, expected: str
) -> None:
    doc = tomlrt.loads(source)
    before = doc.to_dict()
    doc.format(options=tomlrt.FormatOptions(quote_style=style))
    assert tomlrt.dumps(doc) == expected
    assert tomlrt.loads(expected).to_dict() == before


def test_quote_style_does_not_change_a_copy_source() -> None:
    source = "a = 'hello'\n"
    original = tomlrt.loads(source)
    cloned = copy(original)
    cloned.format(options=tomlrt.FormatOptions(quote_style=tomlrt.QuoteStyle.DOUBLE))
    assert tomlrt.dumps(cloned) == 'a = "hello"\n'
    assert tomlrt.dumps(original) == source


def test_quote_style_formats_str_subclass_values() -> None:
    class _TaggedStr(str):
        __slots__ = ()

    doc = tomlrt.Document()
    doc["a"] = _TaggedStr("hello")
    doc.format(options=tomlrt.FormatOptions(quote_style=tomlrt.QuoteStyle.SINGLE))
    assert tomlrt.dumps(doc) == "a = 'hello'\n"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param(
            {"indent": -1},
            "indent must be non-negative",
            id="indent",
        ),
        pytest.param(
            {"eol_comment_spaces": -1},
            "eol_comment_spaces must be non-negative",
            id="eol-comment-spaces",
        ),
    ],
)
def test_format_options_rejects_negative_values(
    kwargs: _InvalidFormatOptions,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        tomlrt.FormatOptions(**kwargs)


def test_format_options_is_keyword_only() -> None:
    parameters = signature(tomlrt.FormatOptions).parameters
    assert all(p.kind is Parameter.KEYWORD_ONLY for p in parameters.values())


def test_format_options_can_be_updated() -> None:
    options = tomlrt.FormatOptions()
    options.normalize_comments = False
    options.indent = 4
    options.eol_comment_spaces = 2
    options.multiline_trailing_comma = False
    source = td("""
        values=[
          1,#   keep
          2,
        ]
        """)
    expected = td("""
        values = [
            1,  #   keep
            2
        ]
        """)
    doc = tomlrt.loads(source)
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected


def test_strip_comments_throughout_document() -> None:
    src = td("""
        # preamble

        # leading
        items = [ # opening
          # before
          "a", # inline
          # after
        ] # closing
        # orphan

        [section] # header
        "#key" = { # table
          value = "# data" # before comma
          , # after comma
          empty = [
            # only comment
          ],
          # end
        }

        # epilogue
    """)
    doc = tomlrt.loads(src)
    expected = td("""
        items = [
          "a"
        ]

        [section]
        "#key" = {
          value = "# data",
          empty = [
          ]
        }
    """)
    options = tomlrt.FormatOptions(
        strip_comments=True, normalize_comments=False, multiline_trailing_comma=False
    )
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == reparses(src)
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected


def test_strip_comments_scoped_to_array() -> None:
    src = td("""
        a = [
          1 # inside
        ] # outside
    """)
    doc = tomlrt.loads(src)
    doc.array("a").format(options=tomlrt.FormatOptions(strip_comments=True))
    assert tomlrt.dumps(doc) == td("""
        a = [
          1,
        ] # outside
    """)


def test_strip_comments_scoped_to_section() -> None:
    src = td("""
        root = 1 # keep

        # remove
        [a] # remove
        key = 2 # remove

        # keep
        [b] # keep
    """)
    doc = tomlrt.loads(src)
    doc.table("a").format(options=tomlrt.FormatOptions(strip_comments=True))
    assert tomlrt.dumps(doc) == td("""
        root = 1 # keep

        [a]
        key = 2

        # keep
        [b] # keep
    """)


def test_strip_comments_without_final_newline() -> None:
    options = tomlrt.FormatOptions(strip_comments=True)
    doc = tomlrt.loads("a = 1 # end")
    doc.format(options=options)
    assert tomlrt.dumps(doc) == "a = 1"
    doc = tomlrt.loads("# only")
    doc.format(options=options)
    assert tomlrt.dumps(doc) == ""


def test_all_format_options_interact_without_changing_data() -> None:
    src = td("""
        root=1#   root
        outer = [
          {
            values = [
              1,
              2,#   final
            ],
            table = {
              value=3,#   entry
            },
          },
        ]
        [section]#   header
        key=4
    """)
    doc = tomlrt.loads(src)
    before = doc.to_dict()
    options = tomlrt.FormatOptions(
        normalize_comments=False,
        indent=4,
        eol_comment_spaces=2,
        multiline_trailing_comma=False,
    )
    doc.format(options=options)
    expected = td("""
        root = 1  #   root
        outer = [
            {
                values = [
                    1,
                    2  #   final
                ],
                table = {
                    value = 3  #   entry
                }
            }
        ]

        [section]  #   header
        key = 4
    """)
    assert tomlrt.dumps(doc) == expected
    assert doc.to_dict() == before
    assert tomli.loads(expected) == before
    doc.format(options=options)
    assert tomlrt.dumps(doc) == expected


def test_format_rejects_removed_comments_keyword_without_mutating() -> None:
    src = td("""
        a = { x=1 }
        b = [1,2 ]
        [section]
        c   =3
    """)
    doc = tomlrt.loads(src)
    receivers = (doc, doc.table("a"), doc.array("b"), doc.table("section"))
    kwargs: dict[str, None] = {"comments": None}
    for receiver in receivers:
        with pytest.raises(TypeError, match="unexpected keyword argument 'comments'"):
            receiver.format(**kwargs)
        assert tomlrt.dumps(doc) == src


def test_recursive_format_with_options() -> None:
    doc = tomlrt.loads(
        td("""
        a.x   =1
        [a.b]
        y=2
    """)
    )
    doc.table("a").format(options=tomlrt.FormatOptions())
    assert tomlrt.dumps(doc) == td("""
        a.x = 1
        [a.b]
        y = 2
    """)


def test_bare_hash_comment_stays() -> None:
    assert _roundtrip("a = 1 #\n", comments=True) == "a = 1 #\n"


def test_crlf_newlines_retargeted() -> None:
    src = "a   =   1\r\nb=2\r\n"
    out = _roundtrip(src)
    assert out == "a = 1\r\nb = 2\r\n"


def test_preamble_preserved() -> None:
    src = td("""
        # preamble line one
        # preamble line two

        [a]
        x = 1
    """)
    assert _roundtrip(src) == td("""
        # preamble line one
        # preamble line two

        [a]
        x = 1
    """)


def test_preamble_blank_run_collapses_before_kv() -> None:
    # A preamble separated from the first slot by 2+ blank lines must
    # collapse to a single blank line, like any other blank run.
    src = td("""
        # pre



        k = 1
    """)
    out = _roundtrip(src)
    assert out == td("""
        # pre

        k = 1
    """)
    assert reparses(out) == {"k": 1}


def test_preamble_blank_run_collapses_before_section() -> None:
    src = td("""
        # pre



        [a]
        x = 1
    """)
    out = _roundtrip(src)
    assert out == td("""
        # pre

        [a]
        x = 1
    """)
    assert reparses(out) == {"a": {"x": 1}}


def test_preamble_blank_run_collapses_before_orphan_comment() -> None:
    src = td("""
        # pre


        # orphan
        k = 1
    """)
    out = _roundtrip(src)
    assert out == td("""
        # pre

        # orphan
        k = 1
    """)
    assert reparses(out) == {"k": 1}


def test_detached_section_raises() -> None:
    t = tomlrt.Table.section()
    t["x"] = 1
    with pytest.raises(TOMLError):
        t.format()


def test_detached_inline_factory_raises() -> None:
    t = tomlrt.Table.inline()
    t["x"] = 1
    with pytest.raises(TOMLError):
        t.format()


def test_inline_root_format() -> None:
    src = "t = {x=1, y=2}\n"
    doc = tomlrt.loads(src)
    t = doc.table("t")
    t.format()
    assert tomlrt.dumps(doc) == "t = { x = 1, y = 2 }\n"


def test_array_format_direct() -> None:
    src = "arr = [1, 2,3 ]\n"
    doc = tomlrt.loads(src)
    arr = doc.array("arr")
    arr.format()
    assert tomlrt.dumps(doc) == "arr = [1, 2, 3]\n"


def test_section_scoped() -> None:
    src = td("""
        [keep]
        a   =1



        [target]
        b   =2
    """)
    doc = tomlrt.loads(src)
    doc.table("target").format()
    # 'keep' subtree is untouched (raw spacing, blank gap intact);
    # 'target' subtree is canonicalised, but the gap above its header
    # is owned by the parent so it stays as-is.
    assert tomlrt.dumps(doc) == td("""
        [keep]
        a   =1



        [target]
        b = 2
    """)


@pytest.mark.parametrize("final_newline", ["", "\n"])
def test_format_canonicalises_epilogue(final_newline: str) -> None:
    src = "key = 1\n#trailing  \n#  more  " + final_newline
    assert _roundtrip(src) == "key = 1\n# trailing\n# more" + final_newline


def test_format_canonicalises_epilogue_no_comments_flag() -> None:
    # comments=False strips trailing WS on blank lines, but leaves
    # comment text (including its trailing whitespace) alone.
    src = "key = 1\n#trailing  \n  \n"
    assert _roundtrip(src, comments=False) == "key = 1\n#trailing  \n\n"


def test_format_collapses_document_boundary_blank_runs() -> None:
    assert _roundtrip("\n\n\nkey=1\n\n\n") == "\nkey = 1\n\n"


def test_format_canonicalises_empty_doc_preamble() -> None:
    # Empty doc: everything lives in _trailing and surfaces as preamble.
    src = "#hello  \n#  world\n"
    assert _roundtrip(src) == "# hello\n# world\n"


def test_format_and_sort_commute_when_last_section_lacks_newline() -> None:
    src = '# Header\n\ntitle = "X"\n\n[a]\nx = 1\n\n[b]\ny = 2'
    doc = tomlrt.loads(src)
    doc.format()
    doc.sort(reverse=True)
    expected = td("""
        # Header

        title = "X"

        [b]
        y = 2

        [a]
        x = 1
    """)
    assert tomlrt.dumps(doc) == expected

    doc = tomlrt.loads(src)
    doc.sort(reverse=True)
    doc.format()
    assert tomlrt.dumps(doc) == expected


def test_format_inserts_blank_before_commented_aot_header_after_sort() -> None:
    doc = tomlrt.loads(
        td("""
        [c]
        x = 1

        # start
        [[a.hello]]
        x = 1

        [a]
        name = "x"
        """)
    )

    doc.table("a").sort()
    doc.format()

    assert tomlrt.dumps(doc) == td("""
        [c]
        x = 1

        [a]
        name = "x"

        # start
        [[a.hello]]
        x = 1
    """)


def test_format_preserves_above_item_comment_indent_in_multiline_array() -> None:
    src = td("""
        arr = [
          # block comment
          'a',
        ]
        """)
    assert _roundtrip(src) == src


def test_format_preserves_above_item_comment_indent_in_multiline_inline_table() -> None:
    src = td("""
        t = {
          # block comment
          a = 1,
        }
        """)
    assert _roundtrip(src) == src


def test_format_preserves_orphan_comment_indent_in_multiline_array() -> None:
    src = td("""
        arr = [
          # orphan

          'a',
        ]
        """)
    assert _roundtrip(src) == src


def test_multiline_item_comment_separation_collapses_to_one_blank() -> None:
    src = td("""
        arr = [
          'g',



        # attached
          'w', # inline


          # orphan


          # attached
          'a', # final inline



          # trailing
        ]
        table = {
          g = 1,



        # attached
          w = 2, # inline


          # orphan
          a = 3, # final inline



          # trailing
        }
    """)
    assert _roundtrip(src) == td("""
        arr = [
          'g',

          # attached
          'w', # inline

          # orphan

          # attached
          'a', # final inline

          # trailing
        ]
        table = {
          g = 1,

          # attached
          w = 2, # inline

          # orphan
          a = 3, # final inline

          # trailing
        }
    """)


def test_format_returns_none() -> None:
    doc = tomlrt.loads("a = 1\n")
    assert doc.format() is None  # type: ignore[func-returns-value]
    arr = tomlrt.loads("a = [1]\n").array("a")
    assert arr.format() is None  # type: ignore[func-returns-value]


def test_roundtrip_through_tomli() -> None:
    src = td("""
        # top
        [section]
        a = 1
        b = 2.5
        c = "hi"
        arr = [1, 2, 3]
        inl = { x = 1, y = 2 }

        [[aot]]
        n = 1

        [[aot]]
        n = 2
    """)
    out = _roundtrip(src)

    assert tomli.loads(out) == tomli.loads(src)


def test_format_aot_entry_does_not_leak_to_siblings() -> None:
    src = td("""
        [[a]]
        x=1
        [[a]]
        y    =    2
        [[a]]
        z=3
    """)
    doc = tomlrt.loads(src)
    doc["a"][1].format()
    assert tomlrt.dumps(doc) == td("""
        [[a]]
        x=1
        [[a]]
        y = 2
        [[a]]
        z=3
    """)


def test_format_first_aot_entry_does_not_touch_siblings() -> None:
    src = td("""
        [[a]]
        x   =   1
        [[a]]
        y=2
        [[a]]
        z=3
    """)
    doc = tomlrt.loads(src)
    doc["a"][0].format()
    assert tomlrt.dumps(doc) == td("""
        [[a]]
        x = 1
        [[a]]
        y=2
        [[a]]
        z=3
    """)


def test_format_multiline_inline_table_keeps_eol_comment_no_blank() -> None:
    src = td("""
        a = {
          x = 1, # eol
          y = 2
        }
    """)
    doc = tomlrt.loads(src)
    doc.table("a").format()
    assert tomlrt.dumps(doc) == td("""
        a = {
          x = 1, # eol
          y = 2,
        }
    """)


def test_format_multiline_array_keeps_eol_comment_no_blank() -> None:
    src = td("""
        a = [
          1, # eol
          2,
        ]
    """)
    doc = tomlrt.loads(src)
    doc.array("a").format()
    assert tomlrt.dumps(doc) == td("""
        a = [
          1, # eol
          2,
        ]
    """)


def test_format_implicit_section() -> None:
    """`format()` on an implicit-section view canonicalises all owned slots.

    Implicit sections have no `[a]` header in source — their slots are
    only reached via descendants (dotted KVs like `a.x = 1`, sub-section
    headers like `[a.b]`, AoT headers like `[[a.arr]]`) — so the path
    cannot reuse the contiguous subtree walk used for SECTION views.
    Exercise all three flavours so every branch of the implicit-section
    canonicaliser runs.
    """
    src = td("""
        a.x   =1
        [a.b]
        y=2
        [[a.arr]]
        z=3
    """)
    doc = tomlrt.loads(src)
    doc.table("a").format()
    assert tomlrt.dumps(doc) == td("""
        a.x = 1
        [a.b]
        y = 2
        [[a.arr]]
        z = 3
    """)


def test_format_implicit_orphan_preserves_its_former_document() -> None:
    doc = tomlrt.loads(
        td("""
        [a.b]
        x  = 1
        [stay]
        y  = 2
        """)
    )
    implicit = doc.table("a")
    del doc["a"]
    implicit.format()
    target = tomlrt.Document()
    target["picked"] = implicit
    assert tomlrt.dumps(target) == td("""
        [picked.b]
        x = 1
        """)
    assert tomlrt.dumps(doc) == td("""
        [stay]
        y  = 2
        """)


def test_format_orphan_child_stops_before_outer_hosted_body() -> None:
    source = tomlrt.loads(
        td("""
        [a.b.c]
        y   =1
        [a]
        b.x   =2
        """)
    )
    held = source.table("a").table("b")
    del source.table("a")["b"]
    held.table("c").format()
    target = tomlrt.Document()
    target["copy"] = held
    expected = td("""
        copy.x   =2
        [copy.c]
        y = 1
        """)
    assert tomlrt.dumps(target) == expected
    assert reparses(expected) == target.to_dict()
    assert tomlrt.dumps(source) == "[a]\n"


def test_format_deep_implicit_values_is_idempotent() -> None:
    doc = tomlrt.loads(
        td("""
        a.b.c.d.e.f.g.h.values   = [ { x= [1,2] }, [3 ,4] ] # values
        a.b.c.d.e.f.g.h.options = { x= [5,6] }
        outside  =9
        """)
    )
    implicit = doc.table("a")
    implicit.format()
    expected = td("""
        a.b.c.d.e.f.g.h.values = [{ x = [1, 2] }, [3, 4]] # values
        a.b.c.d.e.f.g.h.options = { x = [5, 6] }
        outside  =9
        """)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()
    implicit.format()
    assert tomlrt.dumps(doc) == expected


def test_format_implicit_scopes_preserve_parent_owned_gaps() -> None:
    doc = tomlrt.loads(
        td("""
        a.x   =1


        [a.b]
        y=2
        [a.b.deep]
        z=3
        [[a.rows]]
        v=4
        [a.rows.deep]
        w=5
        """)
    )
    doc.table("a").format()
    expected = td("""
        a.x = 1


        [a.b]
        y = 2

        [a.b.deep]
        z = 3
        [[a.rows]]
        v = 4

        [a.rows.deep]
        w = 5
        """)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()


def test_format_implicit_scope_leaves_gaps_between_its_own_dotted_keys() -> None:
    """An implicit scope's body slots are spelled in someone else's block.

    Its dotted keys sit among the outer host's lines, so the gaps
    between them belong to that host. Formatting the host closes them;
    formatting the implicit table alone must not.
    """
    src = td("""
        a.b   =  1


        a.c = 2
        """)
    doc = tomlrt.loads(src)
    doc.table("a").format()
    kept = td("""
        a.b = 1


        a.c = 2
        """)
    assert tomlrt.dumps(doc) == kept
    assert reparses(kept) == doc.to_dict()

    whole = tomlrt.loads(src)
    whole.format()
    closed = td("""
        a.b = 1
        a.c = 2
        """)
    assert tomlrt.dumps(whole) == closed
    assert reparses(closed) == whole.to_dict()


def test_format_scattered_implicit_section_leaves_foreign_text_untouched() -> None:
    source = (
        td("""
        a.x  =1

        outside  =2

        [a.left]
        x=3

        [foreign]
        a  =4
        [a.right]
        y=5
        """)
        .replace("\n", "\r\n")
        .rstrip("\r\n")
    )
    doc = tomlrt.loads(source)
    doc.table("a").format()
    expected = (
        td("""
        a.x = 1

        outside  =2

        [a.left]
        x = 3

        [foreign]
        a  =4
        [a.right]
        y = 5
        """)
        .replace("\n", "\r\n")
        .rstrip("\r\n")
    )
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()


def test_format_headered_scope_includes_forward_and_interleaved_children() -> None:
    doc = tomlrt.loads(
        td("""
        [ a . child ]
        value= [1,2] # child

        [foreign]
        keep  =7

        [a]
        root  =1
        [a.later]
        value=2
        """)
    )
    section = doc.table("a")
    section.format()
    expected = td("""
        [a.child]
        value = [1, 2] # child

        [foreign]
        keep  =7

        [a]
        root = 1

        [a.later]
        value = 2
        """)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()
    section.format()
    assert tomlrt.dumps(doc) == expected


def test_format_aot_entry_skips_foreign_sections_and_sibling_entries() -> None:
    doc = tomlrt.loads(
        td("""
        [[rows]]
        id=1
        [rows.nested]
        value= [1,2]

        [foreign]
        keep  =3
        [rows.nested.deep]
        x=4

        [[rows]]
        id  =5
        [rows.nested]
        value= [6,7]
        """)
    )
    doc.aot("rows")[0].format()
    expected = td("""
        [[rows]]
        id = 1

        [rows.nested]
        value = [1, 2]

        [foreign]
        keep  =3
        [rows.nested.deep]
        x = 4

        [[rows]]
        id  =5
        [rows.nested]
        value= [6,7]
        """)
    assert tomlrt.dumps(doc) == expected
    assert reparses(expected) == doc.to_dict()


# ---------------------------------------------------------------------------
# Host-slot resolution: a scoped layout call finds where its value starts
# by walking up to the hosting KV slot in O(depth), not by scanning the
# whole document.
# ---------------------------------------------------------------------------


def test_host_kv_slot_resolves_a_top_level_array() -> None:
    doc = tomlrt.loads(
        td("""
        a = [1]
        b = [2, 3]
    """)
    )
    slot = _host_kv_slot(doc.array("b"))
    assert isinstance(slot, KVSlot)
    assert slot.key_path == ("b",)


def test_host_kv_slot_resolves_a_nested_inline_table() -> None:
    doc = tomlrt.loads("a = { b = [1, 2], c = { d = 3 } }\n")
    # The nested inline table `c` and the array `b` both hang off the
    # single KV slot `a`, reached by climbing their parent chains.
    for view in (doc.table("a").table("c"), doc.table("a").array("b")):
        slot = _host_kv_slot(view)
        assert isinstance(slot, KVSlot)
        assert slot.key_path == ("a",)


def test_host_kv_slot_resolves_a_dotted_key_array() -> None:
    doc = tomlrt.loads(
        td("""
        [s]
          a = [1, 2]
    """)
    )
    slot = _host_kv_slot(doc.table("s").array("a"))
    assert isinstance(slot, KVSlot)
    assert slot.key_path == ("a",)
    assert slot.host_path == ("s",)


def test_host_kv_slot_none_when_detached() -> None:
    assert _host_kv_slot(tomlrt.Array([1, 2])) is None


def test_host_kv_slot_resolves_an_inline_array_element() -> None:
    # An array element and any value nested inside it climb out to the
    # array's own hosting KV slot: an element is uplinked to its array,
    # so the climb hops to the array and resolves there.
    doc = tomlrt.loads("outer = [ { nested = [1, 2] } ]\n")
    element = doc.array("outer").table(0)
    nested = element.array("nested")
    for view in (element, nested):
        slot = _host_kv_slot(view)
        assert isinstance(slot, KVSlot)
        assert slot.key_path == ("outer",)


def test_scoped_set_multiline_visits_only_the_host_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 400
    doc = tomlrt.loads("".join(f"k{i} = [{i}]\n" for i in range(n)))

    visited: list[KVSlot] = []
    original = _format._value_row_in_slot  # noqa: SLF001

    def spy(slot: KVSlot, value: ArrayValue | InlineTableValue) -> str | None:
        visited.append(slot)
        return original(slot, value)

    monkeypatch.setattr(_format, "_value_row_in_slot", spy)

    # Laying out the *last* array must not touch the other 399 KV slots.
    doc.array(f"k{n - 1}").set_multiline(multiline=True, indent=2)
    assert len(visited) == 1


def test_scoped_set_multiline_of_array_element_visits_only_the_host_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A value reachable only through an inline array element must resolve
    # its host in O(depth) too -- no document scan may return.
    n = 400
    doc = tomlrt.loads("".join(f"k{i} = [ {{ x = [1, 2] }} ]\n" for i in range(n)))

    visited: list[KVSlot] = []
    original = _format._value_row_in_slot  # noqa: SLF001

    def spy(slot: KVSlot, value: ArrayValue | InlineTableValue) -> str | None:
        visited.append(slot)
        return original(slot, value)

    monkeypatch.setattr(_format, "_value_row_in_slot", spy)

    doc.array(f"k{n - 1}").table(0).array("x").set_multiline(multiline=True, indent=2)
    assert len(visited) == 1


def test_scoped_set_multiline_host_lookup_is_byte_exact() -> None:
    src = td("""
        one = [1]
        two = [2]
        three = [3, 4]
    """)
    doc = tomlrt.loads(src)
    doc.array("three").set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        one = [1]
        two = [2]
        three = [
          3,
          4,
        ]
    """)
    assert reparses(out) == {"one": [1], "two": [2], "three": [3, 4]}


def test_inline_array_element_layout_is_byte_exact_under_a_section() -> None:
    # A value nested inside an inline array element resolves its host KV
    # slot by climbing to the array via its element uplink, and
    # lays out at the indent of the row it starts on -- the `[s]` header
    # is never scanned.
    src = td("""
        [s]
        outer = [
          { nested = [1, 2] },
        ]
    """)
    doc = tomlrt.loads(src)
    doc.table("s").array("outer").table(0).array("nested").set_multiline(
        multiline=True, indent=4
    )
    out = tomlrt.dumps(doc)
    assert out == td("""
        [s]
        outer = [
          { nested = [
            1,
            2,
          ] },
        ]
    """)
    assert reparses(out) == {"s": {"outer": [{"nested": [1, 2]}]}}


# An ``Array.__imul__`` clone-append is an element-birth site too: the
# cloned element view must be uplinked to its array or a
# scoped layout call on it walks off the top of the chain. These pin both
# flavours.


def test_imul_cloned_nested_array_element_set_multiline() -> None:
    doc = tomlrt.loads("k = [[1, 2]]\n")
    arr = doc.array("k")
    arr *= 2
    arr.array(1).set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        k = [[1, 2], [
          1,
          2,
        ]]
    """)
    assert reparses(out) == {"k": [[1, 2], [1, 2]]}


def test_imul_cloned_nested_array_element_format() -> None:
    doc = tomlrt.loads("k = [[1, 2]]\n")
    arr = doc.array("k")
    arr *= 2
    arr.array(1).format()
    out = tomlrt.dumps(doc)
    assert out == "k = [[1, 2], [1, 2]]\n"
    assert reparses(out) == {"k": [[1, 2], [1, 2]]}


def test_imul_cloned_inline_table_element_set_multiline() -> None:
    doc = tomlrt.loads("k = [{ x = 1 }]\n")
    arr = doc.array("k")
    arr *= 2
    arr.table(1).set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        k = [{ x = 1 }, {
          x = 1,
        }]
    """)
    assert reparses(out) == {"k": [{"x": 1}, {"x": 1}]}


def test_imul_cloned_inline_table_element_format() -> None:
    doc = tomlrt.loads("k = [{ x = 1 }]\n")
    arr = doc.array("k")
    arr *= 2
    arr.table(1).format()
    out = tomlrt.dumps(doc)
    assert out == "k = [{ x = 1 }, { x = 1 }]\n"
    assert reparses(out) == {"k": [{"x": 1}, {"x": 1}]}


# Appending / inserting and assigning a plain nested list both synthesise
# element views. Each must uplink the element to its array or a scoped layout
# call on it walks off the top of the chain. These pin both paths.


def test_appended_nested_array_element_set_multiline() -> None:
    doc = tomlrt.loads("a = [[1]]\n")
    arr = doc.array("a")
    arr.append([2, 3])
    arr.array(1).set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        a = [[1], [
          2,
          3,
        ]]
    """)
    assert reparses(out) == {"a": [[1], [2, 3]]}


def test_appended_nested_array_element_format() -> None:
    doc = tomlrt.loads("a = [[1]]\n")
    arr = doc.array("a")
    arr.append([2, 3])
    arr.array(1).format()
    out = tomlrt.dumps(doc)
    assert out == "a = [[1], [2, 3]]\n"
    assert reparses(out) == {"a": [[1], [2, 3]]}


def test_appended_inline_table_element_set_multiline() -> None:
    doc = tomlrt.loads("a = [{ x = 1 }]\n")
    arr = doc.array("a")
    arr.append({"y": 2})
    arr.table(1).set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        a = [{ x = 1 }, {
          y = 2,
        }]
    """)
    assert reparses(out) == {"a": [{"x": 1}, {"y": 2}]}


def test_appended_inline_table_element_format() -> None:
    doc = tomlrt.loads("a = [{ x = 1 }]\n")
    arr = doc.array("a")
    arr.append({"y": 2})
    arr.table(1).format()
    out = tomlrt.dumps(doc)
    assert out == "a = [{ x = 1 }, { y = 2 }]\n"
    assert reparses(out) == {"a": [{"x": 1}, {"y": 2}]}


def test_inserted_nested_array_element_set_multiline() -> None:
    doc = tomlrt.loads("a = [[1]]\n")
    arr = doc.array("a")
    arr.insert(0, [2, 3])
    arr.array(0).set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        a = [[
          2,
          3,
        ], [1]]
    """)
    assert reparses(out) == {"a": [[2, 3], [1]]}


def test_assigned_plain_nested_array_element_set_multiline() -> None:
    doc = tomlrt.loads("x = 1\n")
    doc["k"] = [[1, 2]]
    doc.array("k").array(0).set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        x = 1
        k = [[
          1,
          2,
        ]]
    """)
    assert reparses(out) == {"x": 1, "k": [[1, 2]]}


def test_assigned_plain_nested_array_element_format() -> None:
    doc = tomlrt.loads("x = 1\n")
    doc["k"] = [[1, 2]]
    doc.array("k").array(0).format()
    out = tomlrt.dumps(doc)
    assert out == td("""
        x = 1
        k = [[1, 2]]
    """)
    assert reparses(out) == {"x": 1, "k": [[1, 2]]}


def test_assigned_plain_inline_table_element_set_multiline() -> None:
    doc = tomlrt.loads("x = 1\n")
    doc["k"] = [{"y": 2}]
    doc.array("k").table(0).set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        x = 1
        k = [{
          y = 2,
        }]
    """)
    assert reparses(out) == {"x": 1, "k": [{"y": 2}]}


def test_assigned_plain_inline_table_element_format() -> None:
    doc = tomlrt.loads("x = 1\n")
    doc["k"] = [{"y": 2}]
    doc.array("k").table(0).format()
    out = tomlrt.dumps(doc)
    assert out == td("""
        x = 1
        k = [{ y = 2 }]
    """)
    assert reparses(out) == {"x": 1, "k": [{"y": 2}]}


# Assigning an already-built, free `Array` view live-attaches it to the
# document. Its materialised element tree is re-pointed to the new document,
# so scoped layout calls still climb through the correct host chain.


def test_live_attached_detached_array_of_inline_tables_set_multiline() -> None:
    doc = tomlrt.loads("")
    doc["b"] = tomlrt.Array([{"x": 1}])
    doc.array("b").table(0).set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        b = [{
          x = 1,
        }]
    """)
    assert reparses(out) == {"b": [{"x": 1}]}


def test_live_attached_detached_array_of_inline_tables_format() -> None:
    doc = tomlrt.loads("")
    doc["b"] = tomlrt.Array([{"x": 1}])
    doc.array("b").table(0).format()
    out = tomlrt.dumps(doc)
    assert out == "b = [{ x = 1 }]\n"
    assert reparses(out) == {"b": [{"x": 1}]}


def test_live_attached_detached_array_of_arrays_set_multiline() -> None:
    doc = tomlrt.loads("")
    doc["b"] = tomlrt.Array([[1, 2]])
    doc.array("b").array(0).set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        b = [[
          1,
          2,
        ]]
    """)
    assert reparses(out) == {"b": [[1, 2]]}


def test_live_attached_detached_array_of_arrays_format() -> None:
    doc = tomlrt.loads("")
    doc["b"] = tomlrt.Array([[1, 2]])
    doc.array("b").array(0).format()
    out = tomlrt.dumps(doc)
    assert out == "b = [[1, 2]]\n"
    assert reparses(out) == {"b": [[1, 2]]}


# An element still owned by a detached array clones when assigned under a
# key. The cloned view must receive the key host rather than retaining the
# source array's binding, or scoped layout calls walk the wrong host chain.


def test_detached_inline_table_element_cloned_under_key_set_multiline() -> None:
    doc = tomlrt.loads("")
    doc["b"] = tomlrt.Array([{"x": 1}])[0]
    doc.table("b").set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        b = {
          x = 1,
        }
    """)
    assert reparses(out) == {"b": {"x": 1}}


def test_detached_inline_table_element_cloned_under_key_format() -> None:
    doc = tomlrt.loads("")
    doc["b"] = tomlrt.Array([{"x": 1}])[0]
    doc.table("b").format()
    out = tomlrt.dumps(doc)
    assert out == "b = { x = 1 }\n"
    assert reparses(out) == {"b": {"x": 1}}


def test_detached_array_element_cloned_under_key_set_multiline() -> None:
    doc = tomlrt.loads("")
    doc["b"] = tomlrt.Array([[1, 2]])[0]
    doc.array("b").set_multiline(multiline=True, indent=2)
    out = tomlrt.dumps(doc)
    assert out == td("""
        b = [
          1,
          2,
        ]
    """)
    assert reparses(out) == {"b": [1, 2]}


def test_detached_array_element_cloned_under_key_format() -> None:
    doc = tomlrt.loads("")
    doc["b"] = tomlrt.Array([[1, 2]])[0]
    doc.array("b").format()
    out = tomlrt.dumps(doc)
    assert out == "b = [1, 2]\n"
    assert reparses(out) == {"b": [1, 2]}
