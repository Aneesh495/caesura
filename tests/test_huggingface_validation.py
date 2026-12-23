"""Import malformed token rules without silently changing model behavior."""
import json
import tempfile
import unittest
from pathlib import Path

from caesura.io import load_huggingface_json
from caesura.vocab import create_byte_vocab


class HuggingFaceValidation(unittest.TestCase):
    def load(self, merges, model_type="BPE"):
        vocab = create_byte_vocab()
        vocab.add_token("ab")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            path.write_text(json.dumps({"model": {"type": model_type,
                                                   "vocab": vocab.to_dict(),
                                                   "merges": merges}}))
            return load_huggingface_json(str(path))

    def test_invalid_merge_cannot_silently_disappear(self):
        for merge in ("a", ["a"], ["a", 5], {"left": "a", "right": "b"}, None):
            with self.subTest(merge=merge), self.assertRaisesRegex(ValueError, "invalid BPE merge"):
                self.load([merge])

    def test_merge_container_must_be_a_list(self):
        for merges in ("a b", {"a": "b"}, None):
            with self.subTest(merges=merges), self.assertRaisesRegex(ValueError, "invalid BPE merges"):
                self.load(merges)

    def test_unsupported_model_cannot_fall_back_to_bpe(self):
        with self.assertRaisesRegex(ValueError, "unsupported tokenizer model"):
            self.load([], model_type="unknown-model")

    def test_valid_merge_encodings_are_preserved(self):
        for merge in ("a b", ["a", "b"]):
            model = self.load([merge]).model
            self.assertEqual(model.num_merges, 1)
            self.assertEqual(model.encode("ab"), [model.vocab["ab"]])


if __name__ == "__main__":
    unittest.main()
