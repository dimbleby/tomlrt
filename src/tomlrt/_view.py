"""Logical ownership and copying shared by `Container`, `AoT` and `Array`.

Ownership walks follow hosts and children, independent of physical layout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Self

    from tomlrt._array import AoT, Array
    from tomlrt._container import Container, Document


class _ViewBase:
    """Base for a live view; the subclasses own all the storage.

    ``_layout_root`` — the document a view reads and writes through, or
    ``None`` when detached — and ``_inline`` are declared here so a walk
    can ask a view about its document and its shape without first
    narrowing it to a concrete class, and the accessors derived from
    them are shared. The storage itself stays on each subclass: a
    slotted base would clash with the ``dict`` / ``list`` they also
    inherit from.
    """

    __slots__ = ()

    _layout_root: Document | None

    _inline: bool
    """Whether this view is an inline *value* rather than section-backed.

    Only `Container` varies per instance, so only `Container` spends a
    slot on it; `Array` and `AoT` answer with a class attribute, which
    their ``__slots__`` also make read-only.
    """

    @property
    def _attached_doc(self) -> Document:
        """The backing document, including private orphan roots.

        Slot-stream mutations need a document, not a detached factory.
        """
        lr = self._layout_root
        assert lr is not None, "view is not attached to a document"
        return lr

    @property
    def _needs_layout(self) -> bool:
        """Whether this is a factory still holding raw input in its storage.

        It owns no slots and no inline value, so it renders nothing and
        structural edits are pure dict or list edits. Layout appears when
        it is attached to a document, or materialised in place by the
        first comment written on it.
        """
        return self._layout_root is None and not self._inline

    @property
    def _doc_newline(self) -> str:
        r"""The active newline of the owning document, or ``"\n"`` if detached."""
        lr = self._layout_root
        return lr._newline if lr is not None else "\n"  # noqa: SLF001

    def __copy__(self) -> Self:
        """Copy this view and those in it, retaining layout and sharing scalars."""
        raise NotImplementedError

    def __deepcopy__(self, memo: dict[int, object]) -> Self:
        """Copy the view, then the scalars that a plain copy shares.

        Only a finished copy runs a scalar's own copy hooks, so they
        cannot disturb an edit.
        """
        new = self.__copy__()
        # A scalar, or the caller's structure, may refer to any of the views.
        self._record_copies(new, memo)
        new._deepcopy_scalars(memo)  # noqa: SLF001
        return new

    def _record_copies(self, new: Any, memo: dict[int, object]) -> None:
        """Note which view in ``new`` stands for each view here.

        Matched by key: a copy need not keep an edited table's key order.
        """
        memo.setdefault(id(self), new)
        source: Any = self
        for key in source if isinstance(source, dict) else range(len(source)):
            child = source[key]
            if isinstance(child, _ViewBase):
                child._record_copies(new[key], memo)  # noqa: SLF001

    def _deepcopy_scalars(self, memo: dict[int, object]) -> None:
        """Replace the scalars in this fresh copy with deep copies."""
        raise NotImplementedError

    def _view_children(self) -> Iterator[object]:
        """A one-shot iterator over this view's native backing storage.

        Ownership walks must see stored children, not a subclass's
        projection of ``values()`` or ``__iter__()``.
        """
        raise NotImplementedError


# The concrete union exposes subclass slots to type checkers.
# The shared base recognises the same views without runtime imports.
if TYPE_CHECKING:
    View = Container | AoT | Array
else:
    View = _ViewBase


def is_inline_value(v: object) -> TypeGuard[Container | Array]:
    """True iff ``v`` is an inline value view — an `Array` or inline `Table`."""
    return isinstance(v, View) and v._inline  # noqa: SLF001


def is_structural(v: object) -> TypeGuard[Container | AoT]:
    """True iff ``v`` is a section-style view — a section `Table` or an `AoT`."""
    return isinstance(v, View) and not v._inline  # noqa: SLF001


def is_container(v: object) -> TypeGuard[Container]:
    """A mapping view, not a plain input mapping."""
    return isinstance(v, dict) and isinstance(v, View)


# Keep the shape checks flat: layout walks apply them to every child.
def is_section(v: object) -> TypeGuard[Container]:
    """A structural mapping view, including the document itself."""
    return isinstance(v, dict) and isinstance(v, View) and not v._inline  # noqa: SLF001


def is_aot(v: object) -> TypeGuard[AoT]:
    """A structural sequence view, not an inline array or plain input list."""
    return isinstance(v, list) and isinstance(v, View) and not v._inline  # noqa: SLF001


def contains(view: View, other: View) -> bool:
    """Whether ``other`` is ``view`` or lies within it.

    Paths cannot tell: every entry of an array of tables shares one.
    """
    cur: View | None = other
    while cur is not None:
        if cur is view:
            return True
        cur = cur._host  # noqa: SLF001
    return False


def retarget_views(root: View, doc: Document | None) -> None:
    """Change a subtree's document without disturbing internal bindings.

    Resume each parent's child iterator after its child's whole subtree.
    Scalars are skipped, and the pending stack grows only with depth.
    """
    root._layout_root = doc  # noqa: SLF001
    pending = [root._view_children()]  # noqa: SLF001
    while pending:
        for node in pending[-1]:
            if isinstance(node, View):
                node._layout_root = doc  # noqa: SLF001
                pending.append(node._view_children())  # noqa: SLF001
                break
        else:
            pending.pop()


def reset_displaced_views(root: object) -> None:
    """Detach an inline root removed from its current materialised owner.

    A CST-owning root becomes adoptable while keeping its descendants
    bound to their existing occurrences. A CST-less dotted navigator
    becomes a factory and frees each child CST component independently.
    """
    if not isinstance(root, View):
        return
    assert is_inline_value(root), "structural views are orphaned with their slots"
    pending: list[Container | Array] = [root]
    while pending:
        current = pending.pop()
        current._host = None  # noqa: SLF001
        if current._value is not None:  # noqa: SLF001
            retarget_views(current, None)
        else:
            current._layout_root = None  # noqa: SLF001
            children = current._view_children()  # noqa: SLF001
            pending.extend(child for child in children if is_inline_value(child))


def can_adopt(value: Container | AoT) -> bool:
    """Whether a structural ``value`` is free to move rather than be copied."""
    root = value._layout_root  # noqa: SLF001
    return value._host is None if root is None else root._detached_root is value  # noqa: SLF001
