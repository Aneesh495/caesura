# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""
Regex Pre-Tokenizer Compiler and Text Splitting Engine
"""

import re
from caesura.regex.dfa cimport DfaTable, DfaScanner
from caesura.regex.patterns import GPT2_PATTERN, GPT4_PATTERN, WHITESPACE_PATTERN, PUNCTUATION_PATTERN

cdef class RegexPreTokenizer:
    """
    Splits text into chunks prior to subword encoding using DFA or compiled regex patterns.
    """

    def __init__(self, pattern=None, DfaTable dfa=None, bint keep_whitespace=True):
        self._dfa = dfa
        self._keep_whitespace = keep_whitespace
        if isinstance(pattern, str):
            self._pattern_str = pattern
            try:
                self._compiled_regex = re.compile(pattern)
            except re.error:
                # If regex contains regex module syntax like \p{L}, fallback to standard pattern
                self._compiled_regex = re.compile(r"""\w+|[^\w\s]+|\s+""")
        elif dfa is not None:
            self._pattern_str = "custom_dfa"
            self._compiled_regex = None
        else:
            self._pattern_str = r"""\w+|[^\w\s]+|\s+"""
            self._compiled_regex = re.compile(self._pattern_str)

    cpdef list split(self, str text):
        """Split text into raw string chunks."""
        if not text:
            return []

        cdef list result = []
        cdef DfaScanner scanner
        cdef bytes raw_bytes
        cdef list spans
        cdef size_t s, e
        cdef str chunk

        if self._dfa is not None:
            raw_bytes = text.encode("utf-8")
            scanner = DfaScanner(self._dfa, raw_bytes)
            spans = scanner.find_all_spans()
            for s, e in spans:
                chunk = raw_bytes[s:e].decode("utf-8", errors="replace")
                if self._keep_whitespace or not chunk.isspace():
                    result.append(chunk)
            return result

        if self._compiled_regex is not None:
            for m in self._compiled_regex.finditer(text):
                chunk = m.group(0)
                if self._keep_whitespace or not chunk.isspace():
                    result.append(chunk)
            return result

        return [text]

    cpdef list split_with_offsets(self, str text):
        """Split text and return list of (chunk_str, start_char, end_char) tuples."""
        if not text:
            return []

        cdef list result = []
        cdef object match
        cdef str chunk

        # The DFA scans UTF-8 bytes, including whitespace we may discard.
        # Map its actual monotone byte spans to original character hulls
        # instead of advancing a cursor over only the retained chunks.
        cdef bytes raw_bytes
        cdef DfaScanner scanner
        cdef list boundaries
        cdef size_t i, s, e, start_char = 0, end_char = 0
        if self._dfa is not None:
            raw_bytes = text.encode("utf-8")
            scanner = DfaScanner(self._dfa, raw_bytes)
            boundaries = []
            for i in range(len(raw_bytes)):
                if (raw_bytes[i] & 0xc0) != 0x80:
                    boundaries.append(i)
            boundaries.append(len(raw_bytes))
            for s, e in scanner.find_all_spans():
                while start_char + 1 < len(boundaries) and boundaries[start_char + 1] <= s:
                    start_char += 1
                if end_char < start_char:
                    end_char = start_char
                while end_char + 1 < len(boundaries) and boundaries[end_char] < e:
                    end_char += 1
                # The scanner may fall back to one byte inside a multibyte
                # character; its replacement piece gets that source hull.
                chunk = raw_bytes[s:e].decode("utf-8", errors="replace")
                if self._keep_whitespace or not chunk.isspace():
                    result.append((chunk, start_char, end_char))
            return result
        if self._compiled_regex is not None:
            for match in self._compiled_regex.finditer(text):
                chunk = match.group(0)
                if self._keep_whitespace or not chunk.isspace():
                    result.append((chunk, match.start(), match.end()))
            return result

        return [(text, 0, len(text))]

    @property
    def pattern(self) -> str:
        return self._pattern_str


def gpt2_pre_tokenizer(bint keep_whitespace=True) -> RegexPreTokenizer:
    return RegexPreTokenizer(r"""'s|'t|'re|'ve|'m|'ll|'d|\w+|[^\w\s]+|\s+""", keep_whitespace=keep_whitespace)

def gpt4_pre_tokenizer(bint keep_whitespace=True) -> RegexPreTokenizer:
    return RegexPreTokenizer(r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|\w+|\d{1,3}|[^\w\s]+|\s+""", keep_whitespace=keep_whitespace)

def whitespace_pre_tokenizer(bint keep_whitespace=False) -> RegexPreTokenizer:
    return RegexPreTokenizer(WHITESPACE_PATTERN, keep_whitespace=keep_whitespace)

def punctuation_pre_tokenizer(bint keep_whitespace=True) -> RegexPreTokenizer:
    return RegexPreTokenizer(PUNCTUATION_PATTERN, keep_whitespace=keep_whitespace)
