# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""
Bi-Directional Vocabulary Mapping Engine
"""

from libc.stdint cimport uint32_t
from caesura.unicode.utf8 import ByteFallback

cdef class Vocabulary:
    """
    Two-way mapping between textual subword tokens and integer token IDs.
    """

    def __init__(self, dict initial_vocab=None):
        self._token_to_id = {}
        self._id_to_token = []
        self._size = 0
        self._max_token_length = 0
        self._lengths_by_initial = {}

        if initial_vocab:
            # Sort by ID to ensure contiguous indexing
            sorted_items = sorted(initial_vocab.items(), key=lambda x: x[1])
            for token, tid in sorted_items:
                self.add_token(token, tid)

    cpdef int add_token(self, str token, object token_id=None):
        """Add a token to the vocabulary, returning its assigned integer ID."""
        if token in self._token_to_id:
            return self._token_to_id[token]

        cdef uint32_t assigned_id
        if token_id is not None:
            assigned_id = <uint32_t>token_id
            if assigned_id < len(self._id_to_token) and self._id_to_token[assigned_id] is not None:
                raise ValueError("Token ID is already assigned to another token")
            while len(self._id_to_token) <= assigned_id:
                self._id_to_token.append(None)
            self._id_to_token[assigned_id] = token
        else:
            assigned_id = <uint32_t>len(self._id_to_token)
            self._id_to_token.append(token)

        self._token_to_id[token] = assigned_id
        self._size = len(self._token_to_id)
        self._max_token_length = max(self._max_token_length, len(token))
        # Viterbi only needs lengths that actually occur for this first
        # Unicode character. Keep the mutable vocabulary index in sync.
        if token:
            lengths = self._lengths_by_initial.setdefault(token[0], [])
            if len(token) not in lengths:
                lengths.append(len(token))
                lengths.sort()
        return assigned_id

    cpdef object get_id(self, str token):
        """Look up the integer ID for a token string, returning None if absent."""
        return self._token_to_id.get(token, None)

    cpdef str get_token(self, uint32_t token_id):
        """Look up the string token corresponding to an integer ID."""
        if token_id < len(self._id_to_token):
            return self._id_to_token[token_id]
        return None

    cpdef bint contains(self, str token):
        return token in self._token_to_id

    cpdef dict invert(self):
        """Return inverted mapping of token ID to string token."""
        cdef dict inv = {}
        cdef uint32_t tid
        cdef str tok
        for tid, tok in enumerate(self._id_to_token):
            if tok is not None:
                inv[tid] = tok
        return inv

    cpdef void save_txt(self, str path):
        """Save vocabulary to a line-separated text file (one token per line)."""
        with open(path, "w", encoding="utf-8") as f:
            for tok in self._id_to_token:
                if tok is not None:
                    f.write(tok + "\n")
                else:
                    f.write("\n")

    @classmethod
    def load_txt(cls, str path):
        """Load vocabulary from a line-separated text file."""
        v = cls()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                v.add_token(line.rstrip("\r\n"))
        return v

    def items(self):
        return self._token_to_id.items()

    def keys(self):
        return self._token_to_id.keys()

    def values(self):
        return self._token_to_id.values()

    def to_dict(self) -> dict:
        return dict(self._token_to_id)

    def to_list(self) -> list:
        return list(self._id_to_token)

    @classmethod
    def from_dict(cls, dict d):
        return cls(initial_vocab=d)

    @classmethod
    def from_list(cls, list token_list):
        cdef dict d = {tok: idx for idx, tok in enumerate(token_list) if tok is not None}
        return cls(initial_vocab=d)

    def __len__(self) -> int:
        return len(self._token_to_id)

    def __contains__(self, str token) -> bool:
        return token in self._token_to_id

    def __getitem__(self, object key):
        if isinstance(key, str):
            res = self.get_id(key)
            if res is None:
                raise KeyError(f"Token '{key}' not in vocabulary")
            return res
        elif isinstance(key, int):
            res = self.get_token(<uint32_t>key)
            if res is None:
                raise IndexError(f"Token ID {key} out of range")
            return res
        raise TypeError("Key must be str or int")

    def __repr__(self) -> str:
        return f"<Vocabulary size={len(self)}>"


def create_byte_vocab() -> Vocabulary:
    """Creates a vocabulary containing all 256 byte-level tokens."""
    bf = ByteFallback()
    v = Vocabulary()
    for b in range(256):
        v.add_token(bf.byte_to_char(b), b)
    return v
