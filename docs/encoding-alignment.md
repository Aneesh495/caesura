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
