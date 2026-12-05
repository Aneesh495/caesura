# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""
Incremental Streaming Detokenizer for Real-Time LLM Token Generation
"""

import codecs
from caesura.unicode.utf8 import ByteFallback

cdef class IncrementalDecoder:
    """
    Streaming text reconstructor that buffers incomplete multi-byte UTF-8 sequences
    across sequential token generation steps, guaranteeing clean character boundaries.
    """

    def __init__(self):
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._bf = ByteFallback()

    cpdef str decode_step(self, str token_piece):
        """Processes the next token string piece, buffering trailing incomplete bytes."""
        if not token_piece:
            return ""

        # Decode token_piece to raw bytes using ByteFallback
        cdef bytes raw = self._bf.decode_string_to_bytes(token_piece)
        return self.decode_bytes_step(raw)

    cpdef str decode_bytes_step(self, bytes raw_bytes):
        """Processes raw bytes, yielding complete UTF-8 strings and buffering partial bytes."""
        if not raw_bytes:
            return ""

        return self._decoder.decode(raw_bytes, final=False)

    cpdef str flush(self):
        """Flush any remaining buffered bytes and reset for the next stream."""
        cdef str remaining = self._decoder.decode(b"", final=True)
        self._decoder.reset()
        return remaining

    @property
    def buffer_len(self) -> int:
        return len(self._decoder.getstate()[0])
