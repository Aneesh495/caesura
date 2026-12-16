# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""
Subword Detokenizers and Text Reconstructors
"""

from caesura.unicode.utf8 import ByteFallback

cdef class Decoder:
    """Base class for all text decoders."""

    cpdef str decode(self, str text):
        return text

    cpdef str decode_tokens(self, list tokens):
        """Decode token pieces; byte-style decoders concatenate unchanged."""
        return self.decode("".join(tokens))

    def __call__(self, str text) -> str:
        return self.decode(text)


cdef class ByteLevelDecoder(Decoder):
    """
    Decodes GPT-2 / HuggingFace ByteLevel tokens back to original UTF-8 bytes and text.
    """

    def __init__(self):
        self._bf = ByteFallback()

    cpdef str decode(self, str text):
        if not text:
            return ""
        cdef bytes raw_bytes = self._bf.decode_string_to_bytes(text)
        return raw_bytes.decode("utf-8", errors="replace")


cdef class WordPieceDecoder(Decoder):
    """
    Strips WordPiece continuation prefixes ('##') and normalizes whitespace around punctuation.
    """

    def __init__(self, str prefix="##", bint cleanup_spaces=True):
        self._prefix = prefix
        self._cleanup_spaces = cleanup_spaces

    cpdef str decode(self, str text):
        if not text:
            return ""

        return self.decode_tokens(text.split(" "))

    cpdef str decode_tokens(self, list tokens):
        cdef list output = []
        cdef str token
        cdef Py_ssize_t prefix_len = len(self._prefix)
        for token in tokens:
            if prefix_len and token.startswith(self._prefix):
                output.append(token[prefix_len:])
            else:
                if output:
                    output.append(" ")
                output.append(token)
        cdef str cleaned = "".join(output)
        if self._cleanup_spaces:
            # Clean spaces before punctuation
            cleaned = cleaned.replace(" .", ".").replace(" ,", ",").replace(" !", "!").replace(" ?", "?")
            cleaned = cleaned.replace(" '", "'").replace(" :", ":").replace(" ;", ";")
        return cleaned


cdef class MetaspaceDecoder(Decoder):
    """
    Reverses Metaspace tokenization by replacing metaspace characters (U+2581) with standard spaces.
    """

    def __init__(self, str replacement="\u2581", bint add_prefix_space=True):
        self._replacement = replacement
        self._add_prefix_space = add_prefix_space

    cpdef str decode(self, str text):
        if not text:
            return ""
        cdef str out = text.replace(self._replacement, " ")
        if self._add_prefix_space and out.startswith(" "):
            out = out[1:]
        return out


cdef class SequenceDecoder(Decoder):
    """Chains multiple decoders sequentially."""

    def __init__(self, list decoders):
        self._decoders = list(decoders)

    cpdef str decode(self, str text):
        cdef Decoder dec
        cdef str current = text
        for dec in self._decoders:
            current = dec.decode(current)
        return current

    cpdef str decode_tokens(self, list tokens):
        cdef Decoder decoder
        cdef str current
        if not self._decoders:
            return "".join(tokens)
        decoder = self._decoders[0]
        current = decoder.decode_tokens(tokens)
        for decoder in self._decoders[1:]:
            current = decoder.decode(current)
        return current
