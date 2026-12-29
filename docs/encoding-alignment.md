# Encoding alignment contract

A native Encoding owns its six parallel lists (IDs, tokens, type IDs,
attention masks, special masks and source offsets). Explicit lists must
have the same length. Offsets are copied to immutable nonnegative ordered
integer pairs. Public list properties return snapshots, so editing returned
lists or nested input offsets cannot invalidate the native object's shape.

Truncation and padding accept only left or right directions, even on a
no-op. Left truncation to zero removes every token and metadata row.
Padding adds zero attention and a special-token marker, with the empty
source span (0,0). Batch padding accepts the same unsigned 32-bit token IDs
as individual encodings and validates length/direction before mutation.
The batch container owns its list of encodings; individual Encoding
objects remain explicitly mutable through pad/truncate.

The raw source string remains unchanged by padding and truncation.

## Unicode source provenance

Built-in normalizers expose `normalize_with_offsets(text)`, returning the
same normalized text as `normalize` and one original half-open character
span per normalized character. Lowercase and compatibility decomposition
repeat the original span for one-to-many expansions. NFC aligns both
canonical decompositions, retaining the hull of contributing source
characters, including Hangul composition and reordered combining marks.
Deleted accents have no independent output position; inserted metaspace
prefix characters have an empty source span. Sequence normalization
composes those spans across stages. Unknown custom transformations use a
conservative whole-input hull rather than inventing per-character offsets.

The tokenizer maps each normalized pre-token span back to its original
segment, then offsets it by the source segment's position. As in the
existing pipeline, subword IDs emitted within one pre-token share its
source hull; this is not a claim of exact per-subword character segmentation.

## Explicit DFA byte spans

When an explicit DFA is supplied, it determines both `split` and
`split_with_offsets`, even if a regular expression is also supplied.
The DFA scanner operates on UTF-8 bytes. Its actual half-open byte spans
are projected onto the original character hull (floor the start and ceil
the end); removing whitespace does not move later source positions.
The ASCII DFA can emit a replacement piece for an individual byte of a
non-ASCII character. Those pieces share that character's source hull.
The general Python regular-expression path instead uses the regex engine's
character offsets and does not promise DFA runtime complexity.

These offsets refer to Python string character indices, not grapheme
clusters or UTF-8 byte indices. For example, a compatibility-normalized
ligature in the synthetic string `ﬁ x` produces pieces from `fi` with
source hull `(0, 1)` and `x` with source hull `(2, 3)` when whitespace
is omitted. The raw source remains the original string.

## Independent installed-wheel checks

The installed-wheel workflow copies `scripts/verify_installed_alignment.py`
to a directory outside the checkout and invokes the isolated wheel's
Python. It verifies that the tokenizer, normalizer and regex modules are
native extensions under that virtual environment, then checks six
literal synthetic token/offset/character-query cases. This acceptance
checks the bounded alignment contract, not tokenizer quality or a new
performance guarantee. Run the same script from outside your checkout
with your installed wheel's interpreter to reproduce it.
