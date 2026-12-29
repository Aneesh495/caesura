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
