"""
Tests for Binary Serialization, mmap, Tiktoken, and Hugging Face I/O
"""

import json
import tempfile
import pytest
from caesura.vocab import Vocabulary, create_byte_vocab, SpecialTokenRegistry
from caesura.models import BpeModel, WordPieceModel
from caesura.pipeline import Tokenizer
from caesura.io import (
    BinarySerializer,
    TiktokenLoader,
    load_huggingface_json,
    save_huggingface_json,
)


def test_binary_serializer_roundtrip():
    vocab = create_byte_vocab()
    bpe = BpeModel(vocab=vocab)
    bpe.add_merge("a", "b", rank=0, merged_token="ab")

    spec = SpecialTokenRegistry()
    spec.register("<|bos|>", 1000, role="bos")
    spec.register("<|eos|>", 1001, role="eos")

    tok = Tokenizer(model=bpe, special_tokens=spec)
    serializer = BinarySerializer()

    with tempfile.NamedTemporaryFile(suffix=".caesura", delete=False) as tmp:
        path = tmp.name

    serializer.save(tok, path)

    # Test standard load
    loaded = serializer.load(path)
    assert len(loaded.model.vocab) == len(vocab)
    assert loaded.special_tokens.is_special_token("<|bos|>") is True
    assert loaded.special_tokens.is_special_token("<|eos|>") is True

    # Test zero-copy mmap load
    loaded_mmap = serializer.load_mmap(path)
    assert len(loaded_mmap.model.vocab) == len(vocab)
    assert loaded_mmap.special_tokens.is_special_token("<|bos|>") is True


def test_huggingface_json_roundtrip():
    vocab = Vocabulary()
    vocab.add_token("[PAD]", 0)
    vocab.add_token("[UNK]", 1)
    vocab.add_token("[CLS]", 2)
    vocab.add_token("hello", 3)
    vocab.add_token("world", 4)

    wp = WordPieceModel(vocab=vocab)
    tok = Tokenizer(model=wp)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        path = tmp.name

    save_huggingface_json(tok, path)
    loaded = load_huggingface_json(path)

    assert len(loaded.model.vocab) == 5
    assert loaded.model.vocab["hello"] == 3
    assert loaded.model.vocab["world"] == 4


@pytest.mark.parametrize("merge", ["a b", ["a", "b"]])
def test_huggingface_bpe_loads_legacy_and_array_merges(tmp_path, merge):
    vocab = create_byte_vocab()
    merged_id = vocab.add_token("ab")
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({
        "model": {"type": "BPE", "vocab": vocab.to_dict(), "merges": [merge]},
    }), encoding="utf-8")

    model = load_huggingface_json(str(path)).model
    assert model.encode("ab") == [merged_id]
    assert model.num_merges == 1


def test_huggingface_bpe_export_roundtrips_rank_order(tmp_path):
    model = BpeModel(vocab=create_byte_vocab())
    model.add_merge("a", "b", rank=17)
    model.add_merge("b", "c", rank=3)
    model.add_merge("a", "bc", rank=24)
    tok = Tokenizer(model=model)
    path = tmp_path / "ranked.json"

    save_huggingface_json(tok, str(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["model"]["merges"] == [["b", "c"], ["a", "b"], ["a", "bc"]]
    loaded = load_huggingface_json(str(path))
    for content in ("abc", "ab", "bc", "f"):
        assert loaded.model.encode(content) == model.encode(content)
    assert loaded.model.encode("abc") == [model.vocab["abc"]]


def test_huggingface_bpe_export_rejects_custom_merge_outputs(tmp_path):
    model = BpeModel(vocab=create_byte_vocab())
    model.add_merge("a", "b", rank=0, merged_token="custom")
    path = tmp_path / "tokenizer.json"
    path.write_text("existing export", encoding="utf-8")
    with pytest.raises(ValueError, match="non-concatenating BPE merge"):
        save_huggingface_json(Tokenizer(model=model), str(path))
    assert path.read_text(encoding="utf-8") == "existing export"


def test_huggingface_bpe_export_uses_effective_pairs(tmp_path):
    model = BpeModel(vocab=create_byte_vocab())
    model.add_merge("a", "b", rank=2)
    model.add_merge("b", "c", rank=5)
    model.add_merge("a", "b", rank=9)
    model.add_merge("c", "d", rank=0xFFFFFFFF)
    path = tmp_path / "tokenizer.json"
    save_huggingface_json(Tokenizer(model=model), str(path))
    assert json.loads(path.read_text(encoding="utf-8"))["model"]["merges"] == [
        ["b", "c"], ["a", "b"],
    ]
    loaded = load_huggingface_json(str(path))
    assert loaded.model.encode("abcd") == model.encode("abcd")


def test_huggingface_bpe_export_rejects_tied_ranks(tmp_path):
    model = BpeModel(vocab=create_byte_vocab())
    model.add_merge("b", "c", rank=1)
    model.add_merge("a", "b", rank=1)
    with pytest.raises(ValueError, match="tied BPE merge ranks"):
        save_huggingface_json(Tokenizer(model=model), str(tmp_path / "tokenizer.json"))


def test_tiktoken_roundtrip():
    vocab = create_byte_vocab()
    bpe = BpeModel(vocab=vocab)
    tok = Tokenizer(model=bpe)

    loader = TiktokenLoader()
    with tempfile.NamedTemporaryFile(suffix=".tiktoken", delete=False) as tmp:
        path = tmp.name

    loader.save_tiktoken(tok, path)
    loaded = loader.load_tiktoken(path)
    assert len(loaded.model.vocab) >= 256
