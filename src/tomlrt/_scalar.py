"""Scalar predicates and Python-to-TOML scalar coercion.

Pure helpers for wire-format `Value` types, kept out of the container
layer.
"""

from __future__ import annotations

import copy
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    import sys

    if sys.version_info >= (3, 13):
        from typing import TypeIs
    else:  # pragma: no cover -- backport for Python < 3.13
        from typing_extensions import TypeIs

    from tomlrt._values import Scalar

from tomlrt._values import _KEY_ESCAPES, ScalarValue

# The TOML scalar types, split by whether TOML can always represent
# them: only the second group can fail `validate_scalar`. `bool` and
# `datetime` need no entries of their own, being subclasses of `int`
# and `date`.
PLAIN_SCALARS: Final = (int, float, str)
CHECKED_SCALARS: Final = (date, time)
SCALAR_TYPES: Final = PLAIN_SCALARS + CHECKED_SCALARS

ATOMIC_TYPES: Final = frozenset((str, int, float, bool, date))
"""Exact types that cannot change, which a deep copy can share."""


def deepcopy_payload(v: Any, memo: dict[int, object]) -> Any:
    """`copy.deepcopy`, except that the common dates and times are shared."""
    if type(v) in {datetime, time} and (v.tzinfo is None or v.tzinfo is UTC):
        return v
    return copy.deepcopy(v, memo)


def is_scalar(v: object) -> TypeIs[Scalar]:
    """True iff ``v`` is a TOML scalar (and not an array / table)."""
    return isinstance(v, SCALAR_TYPES)


def scalar_node(v: object) -> ScalarValue | None:
    """A fresh `ScalarValue` for ``v`` with a default lexeme, if ``v`` is a scalar.

    Classifies and coerces in one ladder, raising for a scalar TOML
    cannot represent. The node keeps ``v`` itself. Its text comes from
    the built-in type's own methods: an enum or other subclass may print
    as something else.
    """
    if isinstance(v, str):
        return ScalarValue(basic_string_lexeme(v), v)
    if isinstance(v, int):
        if isinstance(v, bool):
            return ScalarValue("true" if v else "false", v)
        return ScalarValue(int.__repr__(v), v)
    if isinstance(v, float):
        return ScalarValue(float.__repr__(v), v)
    if isinstance(v, datetime):
        validate_scalar(v)
        return ScalarValue(datetime.isoformat(v), v)
    if isinstance(v, date):
        return ScalarValue(date.isoformat(v), v)
    if isinstance(v, time):
        validate_scalar(v)
        return ScalarValue(time.isoformat(v), v)
    return None


def validate_scalar(v: date | time) -> None:
    """Raise if a date or time cannot be represented in TOML."""
    if isinstance(v, datetime):
        offset = datetime.utcoffset(v)
        if offset is not None and offset % timedelta(minutes=1):
            msg = (
                f"cannot represent {v!r} in TOML: timezone offset {offset} is not "
                "a whole number of minutes"
            )
            raise ValueError(msg)
    elif isinstance(v, time) and v.tzinfo is not None:
        msg = f"cannot represent {v!r} in TOML: local time cannot carry a timezone"
        raise ValueError(msg)


_STRING_ESCAPES: dict[int, str] = {
    **_KEY_ESCAPES,
    0x08: "\\b",
    0x09: "\\t",
    0x0A: "\\n",
    0x0C: "\\f",
    0x0D: "\\r",
}


def basic_string_lexeme(v: str) -> str:
    return f'"{str.translate(v, _STRING_ESCAPES)}"'
