# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""
Text Normalization Pipeline and Concrete Normalizers
"""

import unicodedata


def _identity_spans(str text):
    return [(i, i + 1) for i in range(len(text))]


def _conservative_spans(str source, str normalized):
    return [(0, len(source)) for _ in normalized]


def _decomposed_origins(str text, str form):
    """Stable canonical ordering while preserving each character's source."""
    chars, origins, pending = [], [], []
    for i, original in enumerate(text):
        for char in unicodedata.normalize(form, original):
            combining = unicodedata.combining(char)
            if combining == 0:
                for _, mark, origin in sorted(pending, key=lambda item: item[0]):
                    chars.append(mark)
                    origins.append(origin)
                pending.clear()
                chars.append(char)
                origins.append((i, i + 1))
            else:
                pending.append((combining, char, (i, i + 1)))
    for _, mark, origin in sorted(pending, key=lambda item: item[0]):
        chars.append(mark)
        origins.append(origin)
    return "".join(chars), origins


def project_span(list origins, start, end):
    """Conservative source hull of a normalized half-open interval."""
    if not 0 <= start <= end <= len(origins):
        raise ValueError("normalized span outside alignment")
    if start == end:
        anchor = origins[start][0] if start < len(origins) else (origins[len(origins) - 1][1] if origins else 0)
        return (anchor, anchor)
    rows = origins[start:end]
    return min(row[0] for row in rows), max(row[1] for row in rows)


cdef class Normalizer:
    """Base class for all text normalizers in Caesura."""

    cpdef str normalize(self, str text):
        return text

    def normalize_with_offsets(self, str text):
        """Return normalized text and one conservative source span per character."""
        text = text or ""
        normalized = self.normalize(text)
        if normalized == text:
            return normalized, _identity_spans(text)
        # Subclasses that do not implement provenance must not fabricate
        # one-to-one offsets for arbitrary rewriting.
        return normalized, _conservative_spans(text, normalized)

    def __call__(self, str text) -> str:
        return self.normalize(text)


cdef class LowercaseNormalizer(Normalizer):
    """Folds characters to lower case."""

    cpdef str normalize(self, str text):
        if text is None:
            return ""
        return text.lower()

    def normalize_with_offsets(self, str text):
        text = text or ""
        normalized = self.normalize(text)
        # Python lowercasing preserves the length of context-sensitive
        # substitutions (e.g. final sigma); expansions repeat an origin.
        origins = [(i, i + 1) for i, char in enumerate(text) for _ in char.lower()]
        if len(origins) != len(normalized):
            origins = _conservative_spans(text, normalized)
        return normalized, origins


cdef class StripAccentsNormalizer(Normalizer):
    """Strips combining diacritical marks using NFD decomposition."""

    cpdef str normalize(self, str text):
        if text is None:
            return ""
        cdef str decomposed = unicodedata.normalize("NFD", text)
        cdef list chars = []
        for ch in decomposed:
            if unicodedata.category(ch) != "Mn":
                chars.append(ch)
        return "".join(chars)

    def normalize_with_offsets(self, str text):
        text = text or ""
        decomposed, origins = _decomposed_origins(text, "NFD")
        normalized = self.normalize(text)
        kept = [(char, origin) for char, origin in zip(decomposed, origins)
                if unicodedata.category(char) != "Mn"]
        if "".join(row[0] for row in kept) != normalized:
            return normalized, _conservative_spans(text, normalized)
        return normalized, [row[1] for row in kept]


cdef class NfcNormalizer(Normalizer):
    """Canonical Decomposition followed by Canonical Composition."""

    cpdef str normalize(self, str text):
        if text is None:
            return ""
        return unicodedata.normalize("NFC", text)

    def normalize_with_offsets(self, str text):
        text = text or ""
        normalized = self.normalize(text)
        before, source_origins = _decomposed_origins(text, "NFD")
        after, output_origins = _decomposed_origins(normalized, "NFD")
        if before != after or len(source_origins) != len(output_origins):
            return normalized, _conservative_spans(text, normalized)
        # A composed character corresponds to all source decomposed units
        # carrying its owner. Canonical reordering and Hangul are handled
        # by comparing the same canonical decomposition on both sides.
        owned = [[] for _ in normalized]
        for src, dst in zip(source_origins, output_origins):
            owned[dst[0]].append(src)
        if any(not rows for rows in owned):
            return normalized, _conservative_spans(text, normalized)
        return normalized, [(min(row[0] for row in rows), max(row[1] for row in rows))
                            for rows in owned]


cdef class NfkdNormalizer(Normalizer):
    """Compatibility Decomposition."""

    cpdef str normalize(self, str text):
        if text is None:
            return ""
        return unicodedata.normalize("NFKD", text)

    def normalize_with_offsets(self, str text):
        text = text or ""
        normalized = self.normalize(text)
        decomposed, origins = _decomposed_origins(text, "NFKD")
        if normalized != decomposed:
            origins = _conservative_spans(text, normalized)
        return normalized, origins


cdef class MetaspaceNormalizer(Normalizer):
    """
    Replaces whitespace with a visible meta-space character (e.g. U+2581).
    Used across SentencePiece, LLaMA, and modern subword models.
    """

    def __init__(self, str replacement="\u2581", bint prepend_space=True):
        self._replacement = replacement
        self._prepend_space = prepend_space

    cpdef str normalize(self, str text):
        if not text:
            return self._replacement if self._prepend_space else ""

        cdef str replaced = text.replace(" ", self._replacement)
        if self._prepend_space and not replaced.startswith(self._replacement):
            return self._replacement + replaced
        return replaced

    def normalize_with_offsets(self, str text):
        text = text or ""
        normalized = self.normalize(text)
        origins = [(i, i + 1) for i, char in enumerate(text)
                   for _ in (self._replacement if char == " " else char)]
        if len(normalized) > len(origins):
            origins = [(0, 0)] * (len(normalized) - len(origins)) + origins
        if len(origins) != len(normalized):
            origins = _conservative_spans(text, normalized)
        return normalized, origins


cdef class SequenceNormalizer(Normalizer):
    """Chains multiple normalizers in deterministic sequential order."""

    def __init__(self, list normalizers):
        self._normalizers = list(normalizers)

    cpdef str normalize(self, str text):
        cdef Normalizer norm
        cdef str current = text
        for norm in self._normalizers:
            current = norm.normalize(current)
        return current

    def normalize_with_offsets(self, str text):
        current = text or ""
        origins = _identity_spans(current)
        for norm in self._normalizers:
            normalized, local = norm.normalize_with_offsets(current)
            if len(local) != len(normalized):
                raise ValueError("normalizer alignment length mismatch")
            # Unknown custom stages can conservatively attribute every
            # output character to the same wide input hull. Project such a
            # range once; repeated whole-input scans would be quadratic.
            projected, wide_hulls = [], {}
            for a, b in local:
                if b - a > 1:
                    key = (a, b)
                    if key not in wide_hulls:
                        wide_hulls[key] = project_span(origins, a, b)
                    projected.append(wide_hulls[key])
                else:
                    projected.append(project_span(origins, a, b))
            origins = projected
            current = normalized
        return current, origins

    def add(self, Normalizer norm):
        self._normalizers.append(norm)

    def __len__(self) -> int:
        return len(self._normalizers)
