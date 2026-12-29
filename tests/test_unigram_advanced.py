"""
Advanced tests for Unigram language model, scoring, and Viterbi trellis offsets.
"""

import pytest
from caesura.vocab.vocab import Vocabulary
from caesura.models.unigram import UnigramModel


def test_unigram_offsets_and_scoring():
    vocab = Vocabulary()
    vocab.add_token("<unk>", 0)
    vocab.add_token("new", 1)
    vocab.add_token("york", 2)
    vocab.add_token("newyork", 3)

    # Make "new" + "york" score higher than single "newyork"
    scores = {
        0: -15.0,
        1: -1.0,
        2: -1.0,
        3: -3.5,
    }

    model = UnigramModel(vocab=vocab, scores=scores)
    offsets = model.encode_with_offsets("newyork")
    assert len(offsets) == 2

    tok1, s1, e1 = offsets[0]
    assert tok1 == 1
    assert "newyork"[s1:e1] == "new"

    tok2, s2, e2 = offsets[1]
    assert tok2 == 2
    assert "newyork"[s2:e2] == "york"

    # Verify score sequence
    score = model.score_sequence([1, 2])
    assert pytest.approx(score) == -2.0


def test_unigram_unk_fallback():
    vocab = Vocabulary()
    vocab.add_token("<unk>", 0)
    vocab.add_token("a", 1)
    vocab.add_token("b", 2)

    scores = {
        0: -10.0,
        1: -1.0,
        2: -1.0,
    }

    model = UnigramModel(vocab=vocab, scores=scores, unk_token="<unk>", unk_score=-10.0)

    # 'z' is not in vocabulary, should trigger fallback
    encoded = model.encode("azb")
    assert len(encoded) == 3
    assert encoded[0] == 1  # 'a'
    assert encoded[1] == 0  # '<unk>'
    assert encoded[2] == 2  # 'b'


def test_unigram_empty_and_single_char():
    vocab = Vocabulary()
    vocab.add_token("<unk>", 0)
    vocab.add_token("x", 1)

    model = UnigramModel(vocab=vocab)
    assert model.encode("") == []
    assert model.encode_with_offsets("") == []
    assert model.encode("x") == [1]


def test_unknown_character_fallback_competes_with_earlier_long_token():
    vocab = Vocabulary()
    for token, ident in (("<unk>", 0), ("a", 1), ("az", 2)):
        vocab.add_token(token, ident)
    model = UnigramModel(vocab=vocab, scores={0: -10., 1: -1., 2: -100.}, unk_score=-10.)
    assert model.encode_with_offsets("az") == [(1, 0, 1), (0, 1, 2)]


def test_viterbi_accepts_exactly_32_character_span():
    vocab = Vocabulary()
    vocab.add_token("<unk>", 0)
    vocab.add_token("x", 1)
    vocab.add_token("x" * 32, 2)
    model = UnigramModel(vocab=vocab, scores={0: -10., 1: -1., 2: -1.})
    assert model.encode("x" * 32) == [2]
    assert model.encode("x" * 31) == [1] * 31


def test_exhaustive_small_lattices_match_literal_segment_score():
    from itertools import product

    entries = {"a": 1, "b": 2, "az": 3, "ab": 4, "baz": 5}
    scores = {0: -7., 1: -1., 2: -2., 3: -20., 4: -2., 5: -4.}
    vocab = Vocabulary()
    vocab.add_token("<unk>", 0)
    for token, ident in entries.items():
        vocab.add_token(token, ident)
    model = UnigramModel(vocab=vocab, scores=scores, unk_score=-7.)

    def reference(text, start=0):
        if start == len(text):
            return [0.]
        arcs = [(ident, start + len(token)) for token, ident in entries.items()
                if text.startswith(token, start)]
        if text[start] not in entries:
            arcs.append((0, start + 1))
        return [scores[ident] + tail for ident, stop in arcs for tail in reference(text, stop)]

    for size in range(1, 6):
        for chars in product("abz", repeat=size):
            text = "".join(chars)
            offsets = model.encode_with_offsets(text)
            assert offsets[0][1] == 0 and offsets[-1][2] == len(text)
            assert all(a[2] == b[1] for a, b in zip(offsets, offsets[1:]))
            assert model.score_sequence([item[0] for item in offsets]) == max(reference(text))


def test_viterbi_uses_actual_vocabulary_character_span():
    vocab = Vocabulary({"<unk>": 0, "a": 1, "é": 2})
    model = UnigramModel(vocab, scores={0: -10., 1: -1., 2: -1.})
    # Model observes vocabulary growth after construction, including Unicode
    # code point offsets rather than encoded byte sizes.
    for token, ident in [("a" * 40, 3), ("é" * 35, 4)]:
        vocab.add_token(token, ident)
        model.scores[ident] = -0.25
        assert model.encode_with_offsets(token) == [(ident, 0, len(token))]
        suffix = "é" if token[0] == "a" else "a"
        assert model.encode(token + suffix) == [ident, vocab.get_id(suffix)]
    assert model.encode("az") == [1, 0]


@pytest.mark.parametrize("score,unknown", [(-float("inf"), -float("inf")), (float("nan"), -float("inf"))])
def test_unreachable_unigram_lattice_never_returns_negative_offsets(score, unknown):
    vocab = Vocabulary({"<unk>": 0, "a": 1, "b": 2, "ab": 3})
    model = UnigramModel(vocab, scores={0: unknown, 1: score, 2: -1., 3: -2.}, unk_score=unknown)
    assert model.encode_with_offsets("ab") == [(3, 0, 2)]
    for text in ("a", "z", "ba"):
        with pytest.raises(ValueError, match="no reachable segmentation"):
            model.encode_with_offsets(text)
    assert model.encode_with_offsets("") == []


def test_unigram_sparse_candidate_lengths_match_literal_offsets():
    """Independent literal DP preserves tie ordering, Unicode, and mutation."""
    import random

    rng = random.Random(551)
    alphabet = "abzé🦊"

    def literal(text, entries, scores):
        best = [-float("inf")] * (len(text) + 1)
        parent = [None] * (len(text) + 1)
        best[0] = 0.
        longest = max(map(len, entries), default=0)
        for i in range(len(text)):
            if best[i] == -float("inf"):
                continue
            for stop in range(i + 1, min(len(text), i + longest) + 1):
                ident = entries.get(text[i:stop])
                if ident is not None:
                    value = best[i] + scores.get(ident, -7.)
                    if value > best[stop]:
                        best[stop] = value
                        parent[stop] = (ident, i, stop)
            if text[i] not in entries:
                value = best[i] - 7.
                if value > best[i + 1]:
                    best[i + 1] = value
                    parent[i + 1] = (0, i, i + 1)
        result = []
        stop = len(text)
        while stop:
            entry = parent[stop]
            result.append(entry)
            stop = entry[1]
        return list(reversed(result))

    for _ in range(256):
        entries = {"<unk>": 0}
        scores = {0: -7.}
        for ident in range(1, 13):
            token = "".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 18)))
            if token not in entries:
                entries[token] = ident
                scores[ident] = -float(rng.randrange(7))
        vocab = Vocabulary(entries)
        model = UnigramModel(vocab, scores=scores, unk_score=-7.)
        for _ in range(2):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 47)))
            assert model.encode_with_offsets(text) == literal(text, entries, scores)
        for token in ("q" * 96, "🦊a" * 23, "é"):
            if token not in entries:
                ident = max(entries.values()) + 1
                vocab.add_token(token, ident)
                entries[token] = ident
                scores[ident] = -0.25
                model.scores[ident] = -0.25
            text = "abz" + token + "é🦊"
            assert model.encode_with_offsets(text) == literal(text, entries, scores)

    vocab = Vocabulary({"<unk>": 0, "a": 1, "b": 2, "q" * 96: 3})
    scores = {0: -7., 1: -1., 2: -1., 3: -1.}
    model = UnigramModel(vocab, scores=scores, unk_score=-7.)
    text = "abzé" * 128
    assert model.encode_with_offsets(text) == literal(text, vocab.to_dict(), scores)
