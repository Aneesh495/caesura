"""
Tests for Pipeline, Encodings, Batching, and Master Tokenizer
"""

import pytest
from caesura.vocab import Vocabulary, create_byte_vocab, SpecialTokenRegistry
from caesura.models import BpeModel
from caesura.unicode import LowercaseNormalizer
from caesura.regex import whitespace_pre_tokenizer
from caesura.pipeline import Encoding, BatchEncoding, Tokenizer


def test_encoding_padding_and_truncation():
    enc = Encoding(ids=[10, 20, 30], tokens=["a", "b", "c"])
    assert len(enc) == 3

    # Test pad right to 5
    enc.pad(5, pad_id=0, pad_token="<pad>", direction="right")
    assert len(enc) == 5
    assert enc.ids == [10, 20, 30, 0, 0]
    assert enc.attention_mask == [1, 1, 1, 0, 0]

    # Test truncate right to 2
    enc.truncate(2, direction="right")
    assert len(enc) == 2
    assert enc.ids == [10, 20]
    assert enc.attention_mask == [1, 1]


def test_batch_encoding():
    enc1 = Encoding(ids=[1, 2, 3])
    enc2 = Encoding(ids=[4, 5])
    batch = BatchEncoding([enc1, enc2])

    assert len(batch) == 2
    # Dynamic pad to batch maximum (3)
    batch.pad(pad_id=0)
    data = batch.as_dict()

    assert data["input_ids"] == [
        [1, 2, 3],
        [4, 5, 0],
    ]
    assert data["attention_mask"] == [
        [1, 1, 1],
        [1, 1, 0],
    ]

    # Test safe iteration and list conversion
    items = list(batch)
    assert len(items) == 2
    assert items[0].ids == [1, 2, 3]


def test_master_tokenizer_end_to_end():
    vocab = create_byte_vocab()
    bpe = BpeModel(vocab=vocab)
    bpe.add_merge("h", "e", rank=0, merged_token="he")
    bpe.add_merge("l", "l", rank=1, merged_token="ll")
    bpe.add_merge("he", "ll", rank=2, merged_token="hell")
    bpe.add_merge("hell", "o", rank=3, merged_token="hello")

    spec = SpecialTokenRegistry()
    spec.register("<|start|>", 500, role="bos")
    spec.register("<|end|>", 501, role="eos")

    tok = Tokenizer(
        model=bpe,
        normalizer=LowercaseNormalizer(),
        pre_tokenizer=whitespace_pre_tokenizer(keep_whitespace=True),
        special_tokens=spec,
    )

    text = "<|start|>HELLO<|end|>"
    encoding = tok.encode(text)

    # First token should be <|start|> (500), then 'hello', then <|end|> (501)
    assert encoding.ids[0] == 500
    assert encoding.ids[-1] == 501
    assert encoding.special_tokens_mask[0] == 1
    assert encoding.special_tokens_mask[-1] == 1

    # Test decode
    decoded = tok.decode(encoding.ids, skip_special_tokens=True)
    assert decoded == "hello"

    decoded_with_spec = tok.decode(encoding.ids, skip_special_tokens=False)
    assert "<|start|>" in decoded_with_spec
    assert "<|end|>" in decoded_with_spec


def test_wordpiece_decode_preserves_token_boundaries():
    from caesura.decoder import SequenceDecoder, WordPieceDecoder
    vocab = Vocabulary()
    tokens = ["C##", "play", "##er", "again", "!"]
    ids = [vocab.add_token(token) for token in tokens]
    model = BpeModel(vocab=vocab)
    decoder = WordPieceDecoder()
    for decorated in (decoder, SequenceDecoder([decoder])):
        tokenizer = Tokenizer(model=model, decoder=decorated)
        assert tokenizer.decode(ids) == "C## player again!"


def test_character_offsets_preserve_skipped_separators_and_special_tokens():
    special = SpecialTokenRegistry()
    special.register("<END>", 500, role="eos")
    tokenizer = Tokenizer(
        model=BpeModel(vocab=create_byte_vocab()),
        pre_tokenizer=whitespace_pre_tokenizer(),
        special_tokens=special,
    )
    text = "  a\t é <END>\n b "
    encoding = tokenizer.encode(text)
    assert encoding.ids == [97, 195, 169, 500, 98]
    assert [text[start:end] for start, end in encoding.offsets] == ["a", "é", "é", "<END>", "b"]
    assert encoding.special_tokens_mask == [0, 0, 0, 1, 0]


def test_parallel_encoding_fields_and_direction_validation():
    fields = {
        "tokens": ["a", "b"],
        "type_ids": [0, 0],
        "attention_mask": [1, 1],
        "special_tokens_mask": [0, 0],
        "offsets": [(0, 1), (1, 2)],
    }
    for field in fields:
        with pytest.raises(ValueError, match="length"):
            Encoding([10, 20], **{field: fields[field][:1]})
    enc = Encoding([10, 20], raw_text="ab", **fields)
    for name in ("ids", "tokens", "type_ids", "attention_mask", "special_tokens_mask", "offsets"):
        exposed = getattr(enc, name)
        exposed.clear()
        assert len(getattr(enc, name)) == 2
    source = [[0, 1], [1, 2]]
    nested = Encoding([10, 20], offsets=source, raw_text="ab")
    source[0][0] = 99
    assert nested.offsets == [(0, 1), (1, 2)]
    for invalid in ([(-1, 1), (1, 2)], [(2, 1), (1, 2)], [(0.5, 1), (1, 2)]):
        with pytest.raises((ValueError, TypeError, OverflowError)):
            Encoding([10, 20], offsets=invalid)
    for operation in (lambda: enc.pad(2, direction="bad"),
                      lambda: enc.truncate(2, direction="bad")):
        with pytest.raises(ValueError, match="direction"):
            operation()
    assert enc.ids == [10, 20]


@pytest.mark.parametrize("direction", ["left", "right"])
@pytest.mark.parametrize("limit", range(5))
def test_encoding_truncation_preserves_parallel_fields_at_zero_and_boundaries(direction, limit):
    enc = Encoding([10, 20, 30], tokens=["a", "b", "c"],
                   type_ids=[0, 1, 2], attention_mask=[1, 0, 1],
                   special_tokens_mask=[0, 1, 0], offsets=[(0, 1), (1, 2), (2, 3)],
                   raw_text="abc")
    before = {name: getattr(enc, name)[:] for name in
              ("ids", "tokens", "type_ids", "attention_mask", "special_tokens_mask", "offsets")}
    enc.truncate(limit, direction=direction)
    start = max(0, 3 - limit) if direction == "left" else 0
    stop = 3 if direction == "left" else limit
    for name, rows in before.items():
        assert getattr(enc, name) == rows[start:stop]
    assert enc.raw_text == "abc"


def test_batch_validates_inputs_before_mutation_and_preserves_unsigned_pad_ids():
    a, b = Encoding([1, 2]), Encoding([3])
    batch = BatchEncoding([a, b])
    with pytest.raises(ValueError, match="direction"):
        batch.pad(2, direction="bad")
    with pytest.raises((ValueError, OverflowError)):
        batch.pad(2, pad_id=-1)
    assert a.ids == [1, 2] and b.ids == [3]
    with pytest.raises((ValueError, TypeError)):
        batch.pad(2.5)
    with pytest.raises(TypeError):
        BatchEncoding([a, "not an encoding"])
    batch.encodings.clear()
    assert len(batch) == 2
    batch.pad(2, pad_id=2**32 - 1)
    assert b.ids == [3, 2**32 - 1]
    snapshot = batch.as_dict()
    snapshot["input_ids"][0].clear()
    assert a.ids == [1, 2]


def test_normalization_alignment_expansion_contraction_and_composition():
    from caesura.unicode import (
        LowercaseNormalizer, NfcNormalizer, NfkdNormalizer,
        StripAccentsNormalizer, MetaspaceNormalizer, SequenceNormalizer,
    )
    cases = [
        (LowercaseNormalizer(), "İΣ", "i\u0307ς", [(0, 1), (0, 1), (1, 2)]),
        (NfkdNormalizer(), "ﬁé", "fie\u0301", [(0, 1), (0, 1), (1, 2), (1, 2)]),
        (NfcNormalizer(), "e\u0301 x", "é x", [(0, 2), (2, 3), (3, 4)]),
        (NfcNormalizer(), "\u1100\u1161", "가", [(0, 2)]),
        (NfcNormalizer(), "a\u0315\u0300", "à\u0315", [(0, 3), (1, 2)]),
        (StripAccentsNormalizer(), "e\u0301x", "ex", [(0, 1), (2, 3)]),
        (SequenceNormalizer([NfkdNormalizer(), StripAccentsNormalizer(), LowercaseNormalizer()]),
         "Éﬃ", "effi", [(0, 1), (1, 2), (1, 2), (1, 2)]),
        (MetaspaceNormalizer(replacement="::"), "a b", "::a::b",
         [(0, 0), (0, 0), (0, 1), (1, 2), (1, 2), (2, 3)]),
    ]
    for norm, text, expected, offsets in cases:
        assert norm.normalize_with_offsets(text) == (expected, offsets)
        assert norm.normalize(text) == expected


def test_tokenizer_offsets_remain_original_after_normalization_and_special_token():
    from caesura.unicode import LowercaseNormalizer, NfcNormalizer, NfkdNormalizer
    special = SpecialTokenRegistry()
    special.register("<END>", 500, role="eos")
    cases = [
        (NfkdNormalizer(), "ﬁ x<END>y", [102, 105, 120, 500, 121],
         [(0, 1), (0, 1), (2, 3), (3, 8), (8, 9)]),
        (NfcNormalizer(), "e\u0301 x", [195, 169, 120], [(0, 2), (0, 2), (3, 4)]),
        (LowercaseNormalizer(), "İ x", [105, 204, 135, 120], [(0, 1), (0, 1), (0, 1), (2, 3)]),
    ]
    for norm, text, ids, offsets in cases:
        tokenizer = Tokenizer(model=BpeModel(vocab=create_byte_vocab()),
                              normalizer=norm, pre_tokenizer=whitespace_pre_tokenizer(),
                              special_tokens=special)
        enc = tokenizer.encode(text)
        assert enc.ids == ids
        assert enc.offsets == offsets
        assert enc.raw_text == text
        assert all(0 <= start <= end <= len(text) for start, end in offsets)
        for i, (start, end) in enumerate(offsets):
            assert enc.token_to_char(i) == (start, end)


def test_custom_normalization_uses_conservative_source_hulls():
    from caesura.unicode import Normalizer

    class ReversingNormalizer(Normalizer):
        def normalize(self, text):
            return text[::-1]

    norm = ReversingNormalizer()
    assert norm.normalize_with_offsets("abc") == ("cba", [(0, 3)] * 3)
    tokenizer = Tokenizer(model=BpeModel(vocab=create_byte_vocab()), normalizer=norm,
                          pre_tokenizer=whitespace_pre_tokenizer())
    result = tokenizer.encode("abc")
    assert result.ids == [99, 98, 97]
    assert result.offsets == [(0, 3)] * 3

def test_alignment_empty_spans_use_boundary_without_wraparound():
    from caesura.unicode.normalizer import project_span
    from caesura.unicode import SequenceNormalizer, StripAccentsNormalizer, MetaspaceNormalizer
    assert project_span([(0, 1), (1, 3)], 2, 2) == (3, 3)
    assert project_span([], 0, 0) == (0, 0)
    norm = SequenceNormalizer([StripAccentsNormalizer(), MetaspaceNormalizer(replacement="::")])
    assert norm.normalize_with_offsets("\u0301") == ("::", [(0, 0), (0, 0)])

def test_sequence_reuses_repeated_conservative_hull():
    import caesura.unicode.normalizer as native
    from caesura.unicode import Normalizer, LowercaseNormalizer, SequenceNormalizer

    class Reverse(Normalizer):
        def normalize(self, text):
            return text[::-1]

    project = native.project_span
    wide = []
    def measured(origins, start, end):
        if end - start > 1:
            wide.append((start, end))
        return project(origins, start, end)

    text = "aB" * 500
    try:
        native.project_span = measured
        value, spans = SequenceNormalizer([LowercaseNormalizer(), Reverse()]).normalize_with_offsets(text)
    finally:
        native.project_span = project
    assert value == text.lower()[::-1]
    assert spans == [(0, len(text))] * len(text)
    assert wide == [(0, len(text))], len(wide)
