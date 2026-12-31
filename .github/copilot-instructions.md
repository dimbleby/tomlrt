# Instructions for AI coding agents

This file is read by GitHub Copilot, Copilot CLI, and similar agents
when they work in this repository. Humans are welcome to read it too —
it doubles as a high-signal contributor guide.

## What this project is

`tomlrt` is a **pure-Python, format-preserving** TOML parser and
writer. The non-negotiable invariant is:

> Parsing a document and dumping it again, with no mutations in
> between, must return the **exact same bytes** — including comments,
> whitespace, string style (literal vs basic, single vs multiline),
> number formatting, and line endings (LF vs CRLF).

If a change you are about to make could break that, stop and rethink.

## Toolchain

- **`uv`** is the only supported package/dependency manager. Do not
  introduce `pip`, `poetry`, `pipenv`, `tox`, `nox`, `setuptools`, or
  `requirements.txt`.
- Build backend is **`flit_core.buildapi`**.
- Supported Python versions: **3.11 – 3.15**.

## Common commands

```bash
uv sync                          # install dev deps
uv run pytest -q                 # run the test suite (~10s)
uv run pytest --cov              # tests + branch coverage
uv run pytest -m slow            # property + bytes-level fuzz suite
uv run mypy                      # strict type-check src/ and tests/
uvx ty check                     # second (Astral) type-checker
uv run ruff check .              # lint
uv run ruff format .             # apply formatting
uv run ruff format --check .     # CI-style format check
uv run pytest benchmarks --benchmark-only -q   # benchmarks (~75s)
```

A `Makefile` wraps the most common invocations (`make test`, `make
fuzz`, `make coverage`, `make lint`, `make docs`, `make docs-serve`,
`make bench`, `make clean`); use it if you prefer.

All five checks (`pytest`, `mypy`, `ty check`, `ruff check`, `ruff
format --check`) must pass before any commit. CI runs the same set on
Python 3.11–3.15. `ty` is a second, independent type-checker (run via
`uvx`; it is not a declared dev dependency) — it sometimes flags things
`mypy` does not, so keep both green.

## Coding standards

- **`mypy --strict`** clean — no `# type: ignore` without a specific
  error code, and ideally no ignores at all. Prefer fixing the type.
- **`ruff` with `select = ["ALL"]`** clean — see `[tool.ruff.lint.ignore]`
  in `pyproject.toml` for the curated exceptions. Do not add new
  per-line `# noqa` without a strong reason.
- **`ruff format`** is the source of truth for formatting. Run it
  before committing.
- **No runtime dependencies beyond conditional stdlib backports.**
  The only declared runtime dep is `typing_extensions` on
  Python < 3.12 (for `Self` / `override`), behind a `python_version`
  marker. Don't add others. `dependency-groups.dev` and
  `dependency-groups.docs` may grow, but only with care.
- **No `cast()` in user-facing code paths.** Tests should not need
  `cast()` either; the typed accessors `Table.array(k)`,
  `Table.table(k)`, `Table.aot(k)`, `Array.array(i)`, `Array.table(i)`
  exist precisely to avoid this.
- **Use plain slotted records, not dataclasses.** Runtime class and
  method generation and its dependency imports are material startup
  costs. Field-adding subclasses on hot paths initialize inherited
  fields directly, without extra base-initializer calls.
- **Construct hot-path records positionally.** `Slot`, `CommaItem`
  and `Gap` are built once per line, item or inline edit. A constructor
  call carrying *any* keyword falls off CPython's alloc-and-enter-init
  specialisation and costs roughly
  twice as much, measurably: `test_insert_into_inline_array` in
  `benchmarks/` is ~13% faster for this alone. Keywords are fine anywhere else —
  an ordinary function call loses only a few ns to them, well below what
  any benchmark here can resolve. At call sites, ruff `FBT003` rejects
  a bare boolean *literal* (a name is fine);
  take a targeted `# noqa` where the win is measured, as `_parser` and
  `_slots.synthetic_header` do. Targeted `FBT001` suppressions on record
  constructor signatures preserve this positional convention.
- **`from __future__ import annotations`** at the top of every module
  (enforced by ruff's isort `required-imports`).
- Do not add comments that merely restate the code. Comment intent and
  invariants, not mechanics.
- **Validate at the API boundary; trust validated inputs below it.**
  Detached table and AoT factories check mapping shape and keys, but
  can hold raw values until materialisation. Edits check that values
  are representable in their destination before disturbing existing
  bindings. `AoT._prepare_entries` checks every entry's mapping shape
  before checking any entry's contents. Document synthesis validates
  as it plans. Don't repeat these checks in storage helpers such as
  `_make_unattached_entry` or `_populate_unattached`.

## Architecture (in `src/tomlrt/`)

Distinguish three questions when deciding where code belongs:

- **Who owns this view?** `_view` follows logical hosts and children.
- **Which source text represents it?** `_layout` discovers section slots;
  `_inline_ops` resolves inline entries. A subtree need not be contiguous.
- **Where can it go?** `_layout_ops` places slots in a live document,
  `_reorder` permutes existing blocks, and `_comma_ops` splices items
  inside an inline value.

Keep `_view`, `_input`, `_layout`, `_reorder` and `_inline_ops` independent of the
concrete view classes at runtime. `_build` and `_synth` construct views
and slot runs without importing `_layout_ops`. If construction and
editing need the same operation, put it with the representation it
maintains rather than making construction go through live edits.

### Foundation

- **`_errors.py`** — public exception hierarchy.
- **`_view.py`** — `View` names the union of `Container`, `AoT` and
  `Array` for type checking and their shared `_ViewBase` at runtime.
  The base declares `_layout_root` (the document a view
  reads and writes through, or `None` when detached) and `_inline`
  (whether the view is an inline value), plus the `_view_children`
  hook for descent and the `is_inline_value` and
  `is_structural` predicates over `_inline`. Use `is_container`,
  `is_section` and `is_aot` on arbitrary inputs. A `dict` or `list`
  check alone distinguishes sections from AoTs only after narrowing
  to structural views. Keep these hot traversal predicates flat.
  `_ViewBase` also owns the copy
  protocol. `__copy__` copies every nested view but shares scalars;
  `__deepcopy__` then copies those too. The `__copy__` stub makes a
  subclass that forgets to implement it raise rather than silently fall
  back to `dict` / `list` copying, which would drag the whole source
  document along. `contains`, `retarget_views`,
  `reset_displaced_views` and `can_adopt` operate on logical ownership
  independently of the slot stream.
- **`_paths.py`** — key-path argument parsing and validation
  (the `t["a", "b"]` / `t[("a", "b")]` shapes used by the public
  API).
- **`_typecheck.py`** — shallow checks for Python inputs. `_require_mapping`
  checks shape; `_validate_mapping` also checks keys with `_validate_key`.
  `_mapping_items` supplies unique keys in first-occurrence order.
- **`_input.py`** — `validate_input` and `validate_mapping_items` check
  values recursively for inline or structural contexts. Materialised
  views have already been validated; factories still need descent.
- **`_list_ops.py`** — shared slice replacement helpers for `Array` and
  `AoT`. `replacement_indices` skips identity-preserving pairs;
  `replace_range` writes to list storage at already-normalised indices.
- **`_trivia.py`** — trivia is verbatim source text (whitespace,
  newlines, comments) held in a plain `str`; this module is the pure
  string helpers over it. No dependencies.
- **`_scanner.py`** — the `(src, end, pos)` cursor and the `scan_*`
  primitives the parser drives. String scanning is *semantic*:
  escapes are decoded, surrogate code points rejected, and the
  resulting node carries both the raw lexeme and the decoded value.
  Performance-sensitive: prefer bulk `str` scans over per-character
  loops.
- **`_values.py`** — the inline-value layer. Every TOML value
  (scalar, `ArrayValue`, `InlineTableValue`) carries enough source
  text to re-emit byte-exactly. Pure data; no slot-stream awareness.
  `ArrayValue` and `InlineTableValue` share a generic `CommaValue`
  base that owns `items` and an `opening` string. Each item carries its
  payload plus its `gap`: the verbatim text up to the next item or closing
  bracket, comma included. `opening` is the gap before item zero, or all
  interior trivia when empty. Each item is one of
  two sibling concrete leaves of a `CommaItem` base: `ArrayItem` (bare value,
  used by `ArrayValue`) or `InlineTableEntry` (with a ``key = ``
  prefix, used by `InlineTableValue`). Annotate with `CommaItem`
  when working polymorphically over both flavours and with the
  concrete leaf when the code is flavour-specific —
  `ArrayValue.items: list[ArrayItem]` narrows away
  `InlineTableEntry` at the type level.
  Nodes emit through class-specific `render_into` methods into one shared
  fragment buffer, joined once per outer value rather than at every depth.
  Values and slots copy themselves with `clone()`; keep it in sync with
  their fields. Scalar nodes are immutable, so clones share them, along
  with the Python value inside: a user's scalar is kept as given, never
  converted. Only `copy.deepcopy()`, `to_dict()` and `to_list()` copy it,
  once their result is otherwise complete.
  `InlineTableValue` indexes keys directly to entries. Entry order labels
  locate their positions without renumbering on deletion. File appended
  entries through `record_entry`; `forget_entries`, `shorten_key` and
  `transfer_order` maintain the index during edits without rebuilding it.
  Batch entry location uses ordered exponential search,
  linear for adjacent entries while skipping unrelated gaps.
  Arrays carry no key index or entry order labels.
- **`_scalar.py`** — Python-to-TOML scalar predicates / coercion
  helpers (`is_scalar`, etc.). Depends on `_values` only.
- **`_slots.py`** — the **physical slot stream**:
  - `Slot` — base; carries whole-line trivia (`leading: str`, `eol: str`
    — the line's whole end-of-line run, gap + comment + terminator,
    verbatim, so that a line's tail costs the cycle collector nothing)
    and intrusive linked-list pointers (`_prev`, `_next`, `_order`).
  - `KVSlot` — one `key = value` line (`host_depth`, `key_parts`,
    `key_seps`, `key_path`, `pre_eq`, `post_eq`, `value`).
  - `StructuralHeaderSlot` — one `[a.b]` / `[[a.b]]` header
    (`key_parts`, `key_seps`, `key_path`, `inner_pre`, `inner_post`,
    `is_aot`, `synthetic`, `container`); `is_aot` distinguishes
    `[[a.b]]` from `[a.b]`, and `container` names the live `Table`
    owning the header. Sibling `[[a]]` entries are distinguished by
    their `Table` and `StructuralHeaderSlot` identity; there is no
    separate ownership token or per-slot back-pointer list.

### Parser

- **`_parser.py`** — hand-written recursive-descent parser,
  TOML 1.0 + 1.1, that drives `_Scanner`, validates declarations against
  the views being built, and streams linked slots directly into the
  document in a single pass.
- **`_validator.py`** — semantic validator for the cross-section /
  cross-line rules that the per-line slot stream cannot express on
  its own (a key bound as a value cannot later be opened as a
  table, `[H]` cannot redefine an already-opened table, dotted
  keys cannot extend an explicitly defined table / AoT, inline-
  table local key rules). Structural checks use the views being built,
  not a separate namespace: headers identify explicit tables,
  `has_dotted_kvs` identifies dotted declarations in headerless tables,
  and each new AoT entry opens a fresh scope. Only a forbidden dotted
  prefix needs a suffix lookup to preserve terminal-conflict diagnostic
  precedence. These are TOML declaration rules, not the Python input
  checks in `_typecheck` and `_input`.

### Logical view construction & mutation

- **`_build.py`** — constructs `Document`, `Table`, `Array`, and `AoT`
  views in doc-stream-first-occurrence order. Parsing checks declarations
  while applying each slot; trusted clone and extraction paths replay
  already linked slots through the same construction helpers. The *one*
  place that derives implicit containers from slot paths.
- **`_synth.py`** — reserves each section body before walking its mapping
  in input order. The resulting flat sequence of bodies and deferred
  grafts is already in document order. Graft copying waits for emission,
  after input validation. Only document construction records key-order
  repairs, using the emitted headers to find the affected views.
  Serialization consumes synthesized or extracted slot runs directly;
  only document construction builds logical views over them.
- **`_inline_synth.py`** — `build_value` validates and builds syntax alone
  for document planning. `build_live_value` takes validated edit inputs
  and builds both syntax and live views, preserving adoptable identities.
- **`_copy.py`** — snapshotting, copying and exporting shared by mapping
  and sequence views. Distinguish raw inputs, which may share children,
  from materialized views, which own their descendants.
- **`_layout.py`** — discover hosts, headers, dotted keys, owned slots
  and formatting scopes. Clone, split and rebase subtree runs without
  placing them in a live document. `extract_subtree_slots` turns a
  section into a standalone document run, promoting its own header
  comments to opening trivia and leaving the source untouched.
- **`_layout_ops.py`** — section-side mutation primitives: insert
  / delete on the doc-stream linked list; `_bindings` and
  `_body_tail` bookkeeping; KV / section / AoT-entry append; subtree
  rehome. `bind_new` installs prepared values for new keys, replacements,
  section bodies and inline-table promotion without re-entering public
  assignment.
  For a KV it prepares the scalar node or calls `build_live_value`, then
  places the slot before publishing the value in dict storage.
  `install_layout` places sections and whole AoTs by shape, whether
  moved or copied. Header-bearing blocks splice once; implicit sections
  split their dotted body from descendant headers. Moves retain their
  views; copies replay slots through `_build_cloned_views`.
  `replacing` removes a binding and yields its `Place`: the slot before the
  gap, and whether a KV or a header may go there. Installers take it as an
  optional argument and splice there directly, or else where a new key would
  go; nothing is moved afterwards. A header may use the gap only if no KV
  follows, so even a part-built section there has nothing to swallow.
  Populated AoTs, including promoted arrays, install directly without
  a `key = []` placeholder or parent promotion. First entries use the same
  local, scope-safe child anchor as section children; only genuinely empty
  AoTs materialise a placeholder.
  `_install_entry` is the one way in for an AoT entry, whether it is moved,
  copied or built, appended, inserted or replacing another. Slice assignment
  detaches every departing entry first, leaving a vacant header in each
  place, so that entries can be reordered without copying them.
  Inline replacements prepare their value before entering the replacement
  context, so conversion precedes deletion.
  `Container` checks promotion preconditions; `_layout_ops` converts
  inline entries to structural slots and transfers declaration trivia.
  Removal separates physical slot discovery (`owned_slots`) from logical
  traversal (`retarget_views`). Unlinking leaves the logical subtree intact:
  walk its views directly during transplantation, including inline descendants.
  Internal hot-path conventions:
  - **Headed containers (`Document`, `SECTION`)** maintain `_body_tail`
    in O(1) directly from contiguous body links (`Container._advance_body_tail` /
    `_layout_ops._repair_body_tail_on_unlink`). Parsing in source order
    sets the tail directly.
  - **Implicit containers (`IMPLICIT_SECTION`)** store nothing about their
    layout. `_iter_dotted_kvs` finds the dotted keys that spell one, in an
    enclosing body, by descending through its headerless children.
  - **Child header placement (`_child_header_anchor`)** descends to the last
    headed child in key order. Key order need not match file order, so it
    then passes the parent's blocks that directly follow; those beyond a
    foreign block are not sought. A new dotted key is placed likewise.
- **`_reorder.py`** — reorder existing structural blocks. AoT entries
  exchange positions without moving intervening foreign blocks. Container
  sorting keeps leaf / dotted-KV blocks before section / AoT blocks so
  re-parsing cannot change ownership. `key` / `reverse` apply within
  partitions; mixed keys exchange separators only with other mixed keys.
  Both operations use `_slots.link_run_between` and `terminate_unless_tail`.
- **`_inline_ops.py`** — resolve dotted keys against the outermost
  `InlineTableValue` and select the entries to edit. The value maintains
  its index; `_comma_ops` handles splicing, reordering and gap repair.
  `detached_inline_value` clones an array or inline root, extracts just
  the indexed entries of a dotted navigator, or returns `None` for a
  factory with no layout yet. `set_inline_multiline` and
  `ensure_inline_multiline` delegate expansion and collapse to
  `_format.set_comma_value_multiline`.
- **`_comma_ops.py`** — structural mutation primitives shared by
  inline arrays (`Array`) and inline tables (`_inline_ops`).
  `Gap` splits one gap, losslessly, into the left item's row (`head`),
  whole lines above the right item (`lower`), and the right item's row
  (`tail`). A comma alone on its row has its own `comma_row`, with any lines
  before it in `upper`. It is an ephemeral view: `get_gap` reads one, and
  `set_gap` writes it back. `comma_end` finds the comma, whose place is not
  recorded anywhere. The other entry points are `splice_*`,
  `reorder_owned` and `separator`, which samples the gap that a value puts
  between two items.
- **`_format.py`** — pure-function canonicaliser invoked by the
  public `Container.format()` / `Array.format()` methods. Walks a
  subtree of slots / values and rewrites trivia to a canonical
  shape (KV `key = value` spacing, header inner-pad, sibling-
  spacing rules, single-line vs multi-line inline shape, EOL
  comment placement), configured by the public `FormatOptions`.
  `FormatOptions` is an
  ordinary mutable slotted settings object. Numeric validation belongs
  in its constructor, not on each use; dataclass compatibility and
  freezing are not part of its interface. Shape-preserving for
  inline values (single-line stays single-line; multi-line stays
  multi-line) and idempotent. The structural counterpart is
  `_comma_ops`, which owns *changing* layout; this module owns
  *canonicalising* the layout you already have. It reuses one separator
  between items, splitting only commented gaps with `Gap`. Also owns
  `set_comma_value_multiline` — the shared single ↔ multi-line
  expand / collapse for any `CommaValue`, used by both
  `Array.set_multiline` and the inline-table multi-line control.
- **`_render.py`** — pure linear walk of the doc-stream slot list
  + trailing trivia → source string. Byte-exact for any
  unmodified parse.

### Logical views

- **`_container.py`** — `Container` (the abstract base, a `dict`
  subclass), `Document`, and `Table`. Holds `_bindings`,
  `_name`, `_host`, `_layout_root`, `_body_tail`, `_value`, `_header`,
  `_inline`. Exposes `_wire(layout_root=, parent=, name=)` — every
  container construction site goes through it for the three common
  attachment fields; flavour-specific bits (`_inline`, `_value`,
  `_header`, `_body_tail`) stay explicit at the call site so the
  table's kind is visible. `_doc_newline` is the canonical "newline of
  the owning document, or `\n` if detached" accessor — prefer it over
  reaching into `_layout_root._newline`. `Container` validates and isolates
  edit inputs, handles in-place overwrites and delegates new section-side
  bindings to `_layout_ops.bind_new`.
- **`_array.py`** — `Array(list)` (inline arrays) and
  `AoT(list[Table])` (array-of-tables) views. Inline-array structural
  mutation is forwarded to `_comma_ops`. `AoT._wire(parent, name)`
  binds the AoT to its host and document without touching slots.
  Attached entry edits go through `_layout_ops`; sort and reverse use
  `_reorder`.
- **`_comment_text.py`** — the comment *text format*: encode / decode
  (`_encode_comment`, `_decode_comment`), user-input validation
  (`_validate_comment_str`, `_validate_comment_seq`), and the leading
  trivia splitters (`_split_attached_block`, `_split_preamble`). Pure
  string helpers over `_trivia` and nothing else, so both comment-view
  flavours — and `_build` / `_layout_ops` — import it as a peer instead
  of reaching into the section-flavour module.
- **`_comments.py`** — the `MutableMapping`-shaped EOL / leading-
  comment side-channel views over **section** `Container` slot trivia
  (`Container.comments` / `leading_comments` / `leading_block` when the
  container is section-backed). These operate on the physical slot
  stream (`KVSlot` / `StructuralHeaderSlot`), and take the text format
  itself from `_comment_text`.
- **`_comma_comments.py`** — the flavour-agnostic comment core shared
  by inline **arrays** and inline **tables**, both of which carry
  comments on a `CommaValue` / `CommaItem` (not the slot stream). Owns
  the per-item EOL / above-block read-write plumbing **and** the
  generic keyed mapping views: `CommaCommentAdapter` (per-flavour hooks
  `value` / `resolve` / `promote` / `newline` / `candidates`) plus
  `CommaEolView` / `CommaLeadingView`, which hold all the
  get / set / del / iterate logic once. A future change to comma-value
  comment behaviour lands here.
- **`_array_comments.py`** — the int-keyed `Array` adapter
  (`_ArrayAdapter`); `Array.comments` / `leading_comments` construct
  the generic views over it directly.
- **`_inline_comments.py`** — the str-keyed inline-**table** adapter
  (`_InlineAdapter`, leaf-key → entry resolution via `_inline_ops`).
  Backs `Table.comments` / `leading_comments` when the table is inline;
  setting a comment auto-promotes a single-line table to multi-line
  (TOML 1.1), and a detached `Table.inline()` factory raises until it
  is attached.

### Public API

- **`_public.py`** — top-level `loads` / `load` / `dumps` / `dump`.
  `load` / `dump` require **binary** file objects (`IO[bytes]`);
  text mode would silently translate newlines on Windows and
  break round-tripping.
- **`__init__.py`** — re-exports the public API; keep `__all__`
  alphabetised.

When in doubt: a change that touches only one of these layers is
usually right; a change that has to touch all of them is usually
wrong.

### Invariants worth knowing

- **Every materialized view names its immediate owner with `_host`.**
  Inline elements name their containing `Array`; keyed values name their
  `Container`; AoT entries name their `AoT`. An AoT itself is held by a
  `Container`. Factory storage can merely reference independently owned
  views, so it does not establish ownership. `_decode_value` and `build_live_value`
  receive one immediate host, not separate array and table parents. Decoding
  binds fresh views directly; synthesis claims array elements after conversion.
  Pass the destination document through nested conversions: a user hook may
  temporarily reattach the host before the new value has been published.
  Reattaching materialized inline trees preserves child hosts and local names;
  only document ownership needs refreshing below the root. `_path` reuses
  the nearest header's key path and derives any suffix from local names.
  Inline tables inside arrays start relative paths, not document-rooted ones.
  A value that already contains the detached view being written to is copied
  first (`independent_of`), so that view is never taken out of the value.
  Factory materialization keeps pending inputs outside the rooted
  view's storage.
  Detached whole AoTs move through the same header-bearing block installer
  as sections, retaining entry hosts without creating intermediate private
  documents. An individually popped entry becomes a standalone section:
  only its own `[[header]]` changes to `[header]`.
- **An edit reads its inputs as it goes.** That is safe because it disturbs
  only the tables that contain the edit site: others may be detached, but
  whole. `snapshot` copies the former before a structural edit begins.
  A detached root is free to move (`can_adopt`) until it is first stored;
  after that it has an owner, so a second occurrence is copied.
- **A comma-value gap has one owner**: the item before it, or `opening` at
  the head. Everything up to its first newline, and any comma alone on a
  later row, goes with the item on its left; comment lines go with the item
  on its right.
  Blank-only lines stay put when items move. A reorder reads every affected
  gap before moving items, then writes each once.
- **Slot-stream linked list** is the single source of physical
  ordering. Post-parse splices go through `stitch_run` (via
  `_slots.link_run_between`, which updates the document's head and tail),
  updating `_prev` / `_next` and stamping order keys; the parser
  streams initial slots directly in source order. Never rebuild the list.
- **`Slot._order` is a doc-stream order key**, strictly increasing
  along `_next`, so "which slot comes first?" is a comparison rather
  than a walk. Keys are laid out with gaps, a whole run at a time,
  and a local window is relabelled when a seam runs out of room;
  they are arbitrary and meaningless for an unlinked slot.
- **Key layout uses parallel tuples**, shared by KV slots, headers and
  inline entries: `key_parts` contains raw strings, `key_path` their decoded
  names, and `key_seps` the intervening text. Rebase all three together;
  formatting changes only separators. Bare keys may share the parts/path
  tuple, but no behavior depends on that identity.
- **`Container._bindings[k]`** names only the exact leaf KV for `k`,
  including inline values and empty-AoT placeholders. Structural headers
  are discovered from the logical tree via `iter_subtree_headers` and
  `owned_slots`.
- **`Container._body_tail`** on a headed container is the last KV in
  its contiguous direct body, or `_header` when empty (`None` on an
  empty `Document` or non-host implicit table). Because a headed
  section's body is contiguous in the flat stream, unlinking `_body_tail`
  repairs it in O(1) via `slot._prev` (`_repair_body_tail_on_unlink`)
  or the preceding slot of the removed run. `_slots.cut_slots` returns
  surviving marker positions; callers update the host's tail.
- **AoT entry membership and order live in the `AoT` list and the
  linked stream.** Sibling entries at the same path are distinguished
  by their `Table` and `StructuralHeaderSlot` identity; `owned_slots`
  walks only `entry`'s logical subtree and never sees sibling entries.
- **Container shape** is named explicitly by the `_Kind` enum in
  `_kind.py` and surfaced as `Container._kind`. The six kinds —
  `DOCUMENT`, `SECTION`, `IMPLICIT_SECTION`, `INLINE_ROOT`,
  `INLINE_FACTORY`, `INLINE_DOTTED_INNER` — pick out the
  combinations of `_inline` / `_value` / `_host` / `_header`
  that previously had to be re-derived at every
  call site. In particular, `INLINE_FACTORY` (a detached
  `Table.inline()` not yet assigned anywhere) and
  `INLINE_DOTTED_INNER` (the navigator view for the `a` in
  `{a.b = 1}`) share `_inline=True, _value=None` and differ only in
  `_host`; dispatch on `_kind` rather than re-discovering the
  discriminator.

## Tests

- `tests/test_basic.py`, `test_spacing.py`, `test_edit_golden.py` —
  parser and writer regressions, including byte-exact round-trip
  fixtures.
- `tests/test_comments.py` — the comment manipulation API.
- `tests/test_compliance.py` — the official **`toml-test`** suite
  (vendored under `vendor/`). Do not edit fixtures there to make
  failures pass.
- `tests/test_dict_semantics.py` — pins the user-visible behaviours
  that come from `Table` actually being a `dict` subclass
  (`isinstance`, ``**t`` unpacking, identity stability of lookups).
- `tests/test_toml11.py` — TOML 1.1-specific coverage.
- `tests/test_fuzz_roundtrip.py` — property-based round-trip tests
  (Hypothesis). If you break round-tripping, this will usually catch
  it; add new strategies here when you add a new construct.
- `tests/test_fuzz_synthesis.py` — generated synthesis round-trips and
  equivalence with key-by-key assignment.
- `tests/test_fuzz_parser.py` — bytes-level grammar fuzzer that feeds the
  parser arbitrary / near-valid input and asserts it either raises
  `TOMLParseError` or accepts and round-trips byte-exactly, plus every
  short multi-line string compared with `tomli`. Marked
  `slow`, so it is only picked up by `pytest -m slow` (`make fuzz`).
- `tests/test_fuzz_mutation.py` — mutation fuzzer over the vendored
  `toml-test` corpus, and from an empty document: runs random edit
  programs (set / delete / overwrite / sort / array + AoT ops,
  including building fresh `[section]` / `[[AoT]]` structure from
  scratch) over each parsed document, and once starting from empty,
  asserting the model stays self-consistent — valid TOML out, a
  dump→load→dump fixed point, and (the important oracle)
  `tomli.loads(dumps(doc))` matching `doc.to_dict()`, which catches a
  mutation that places a slot where a re-parse attributes it to a
  different owner than the logical view says. Draws **fresh random
  seeds** each run and reports the failing seed for reproduction.
  Marked `slow`; skips if the corpus is not vendored.
- `tests/test_fuzz_sources.py` — what an edit may be given to store: values
  mixing new, borrowed, detached and repeated tables, some containing the
  place they go to. Each step is mirrored on plain dicts and lists, and
  checks that a table stored directly is attached if it was free. It does
  not check comments or layout. Marked `slow`.
- **Reproducing a fuzz failure.** The seed-driven fuzzers
  (`test_fuzz_mutation.py`, `test_fuzz_detached.py`,
  `test_fuzz_sources.py`) prefix every
  failure — oracle mismatch or an exception raised from inside the
  library — with the seed of the program that caused it. Re-run the
  same test id with that seed pinned to replay exactly that one
  program:

  ```bash
  TOMLRT_FUZZ_SEED=<seed> uv run pytest -m slow "<test id from the report>"
  ```
- `tests/test_mutation.py` — the dict/list mutation API.
- `tests/test_format.py` — the `Container.format()` /
  `Array.format()` canonicaliser.
- `tests/test_live_attach.py` — live-attach semantics for
  `Table.inline`, `Array`, and `AoT` when assigned into a document.
- `tests/test_synthesis.py` — value synthesis through construction and
  assignment, including shape selection, validation, and layout grafting.
- `tests/test_io.py` — binary I/O, encoding, and newline handling.
- `tests/test_copy.py` — copying, layout preservation, and export isolation.
- `tests/_helpers.py` — shared test helpers: `td(""" … """)` for writing
  TOML fixtures as indented triple-quoted literals (prefer it over walls
  of `\n`-escaped strings in new tests), and `reparses(src)` for the
  re-parse sanity check via `tomli` (used unconditionally because, as of
  writing, stdlib `tomllib` is TOML 1.0 only whereas `tomli` 2.4+ accepts
  TOML 1.1 syntax), plus `fuzz_seeds(n)` / `fuzz_context(ctx)` — the
  seed source and failure-annotation wrapper every seed-driven fuzzer
  goes through.

When adding behaviour, add a focused unit test in the relevant file
**and** consider whether the property tests should grow.

### Test-writing conventions

- **Test through the public API.** Assert observable behaviour rather
  than private fields, record representations, or storage details.
  Existing white-box tests are not a precedent for adding more.
- **Assert on the full rendered document, not substrings.** Compare
  `tomlrt.dumps(doc)` to the complete expected output with `==`.
  Substring checks (`"foo" in out`, `"\n[bar]\n" not in out`) and
  dict-membership checks (`doc["a"]["b"] == 1`) silently miss the
  whitespace, comment, and trivia regressions the format-preserving
  invariant exists to catch. The few exceptions are pure error-path
  tests (`pytest.raises(...)`) that don't render anything.
- **Use `td(""" … """)` for both input fixtures and expected output.**
  Indented triple-quoted literals read top-to-bottom in TOML
  syntax; walls of `\n`-escaped strings hide structure and make
  byte-level diffs unreadable when an assertion fails. Reach for
  `\n`-escaped strings only for very short single-line fixtures
  where the noise of `td()` would dominate.
- **Don't reference line numbers in test docstrings or comments.**
  Source line numbers shift on every refactor; an explanatory note
  that names the function and the behaviour it pins ages well, a
  line-number reference doesn't.

## Benchmarks

`benchmarks/` holds `pytest-benchmark` suites, kept out of `testpaths`
so a plain `pytest` run does not collect them. `make bench` runs them.

- **`make bench` records where we are; comparing answers whether a
  change cost anything.** Save a baseline on the parent commit, then
  compare:

  ```bash
  pytest benchmarks --benchmark-only -q --benchmark-autosave
  pytest benchmarks --benchmark-only -q --benchmark-compare
  ```

  Comparing switches to the plugin's own table, grouped so that each one
  holds the baseline and this run with the ratio between them.
- **The `+/-` column is sampling noise within one run, not a regression
  threshold.** It is twice the standard error of the median, estimated
  as `0.93 * IQR / sqrt(rounds)` — where `0.93 = sqrt(pi/2) / 1.349`
  converts an IQR to the *median's* error, 1.349 being the IQR of a
  standard normal. It is a floor: between runs the machine drifts by far
  more, so a change larger than `+/-` still needs a baseline comparison
  before you believe it.
- **A non-idempotent case needs `benchmark.pedantic(setup=...)`.**
  Appending grows the document and deleting twice raises, so each round
  needs its own parse, and `setup` is pedantic-only. Plain
  `benchmark(...)` suits anything that only reads, and calibrates
  iteration counts for you.
- **`rounds` is then yours to choose, so choose it from data.** Setup
  dominates — a 10k-line fixture costs ~60ms to parse to time ~1ms of
  work — so a needlessly large `rounds` buys nothing but wall time.
  Watch `+/-` rather than guessing.
- **The suite pins itself to one CPU, and needs to.** Left to migrate,
  a case repeated in fresh processes spanned 56% here — enough to
  invent a 37% regression between two runs of identical code — against
  1% pinned. `benchmarks/conftest.py` sets the affinity; a comparison
  made without it is measuring the scheduler.
- **A saved baseline is still a different process at a different
  time.** Pinning leaves a few percent, and more for a
  `pedantic` case whose setup churns the cache between rounds. Treat a
  move under ~5% as unresolved: re-run the baseline arm against itself,
  and believe only what the control does not also show. To resolve less
  than that, measure two implementations interleaved in one process.

## Documentation

User-facing prose docs live under `docs/` and are published at
<https://dimbleby.github.io/tomlrt/>. The site is built with
[Zensical](https://zensical.org/) (a static site generator from the
creators of Material for MkDocs) plus the `mkdocstrings` Python
handler. Site config lives in `zensical.toml` (the nav lives there
too — update it when you add or rename a page). The dependency group
is `docs`:

```bash
uv run --group docs zensical serve     # preview locally
uv run --group docs zensical build     # what CI runs
```

The API reference page (`docs/api.md`) is generated from docstrings
via `mkdocstrings`, so docstring changes flow through automatically.
The task-oriented pages (`quickstart.md`, `building.md`, `reading.md`,
`editing.md`, `comments.md`, `layout.md`, `errors.md`) are
hand-written — update them when you add, rename, or change behaviour
of any public API.

## Things to avoid

- Adding an unconditional runtime dependency.
- Reaching into `_slots` / the doc-stream linked list from
  user-facing code instead of going through `_layout_ops` /
  `_inline_ops`.
- Adding per-membership records, back-pointer lists on slots, or
  storing a slot's local key — the slot and its container already
  determine that key.
- Scanning the slot stream for a body anchor instead of reading
  `_body_tail` through `_last_body_kv` (or `last_dotted_kv` on an
  implicit table).
- "Fixing" formatting differences in the writer's output without
  adding a round-trip test that proves it.
- Touching `vendor/` (it is third-party, vendored verbatim).
- Editing `uv.lock` by hand — let `uv` regenerate it.
- Changing actions in `.github/workflows/*.yml` without running
  `gh actions-lock` to update `.github/workflows/actions.lock`.
  Use full version tags in workflows; do not edit the lockfile by hand.
  Verify with `gh actions-lock --verify`. The workflows are **`zizmor`
  clean** and must stay that way (`uv tool run zizmor .`).

## Commit conventions

- Subject line: imperative mood, ≤ ~70 chars, no trailing period.
- Body: wrap around 72 chars; explain *why* not *what*. Bullets are
  fine.
- One logical change per commit. Keep mechanical reformat passes
  separate from substantive changes.
- Append a `Co-authored-by` trailer when an AI agent did the work, e.g.
  `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`.
