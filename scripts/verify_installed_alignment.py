"""Installed-wheel acceptance for native source-span alignment.

Run from a directory outside the source checkout after installing the wheel.
All text below is a synthetic fixture, not a language model or real user data.
"""
import importlib.machinery
import json
import sys
from pathlib import Path

import caesura.pipeline.tokenizer as native_tokenizer
import caesura.unicode.normalizer as native_normalizer
import caesura.regex.compiler as native_regex
from caesura.pipeline import Tokenizer
from caesura.models import BpeModel
from caesura.vocab import create_byte_vocab, SpecialTokenRegistry
from caesura.unicode import LowercaseNormalizer, NfcNormalizer, NfkdNormalizer
from caesura.regex import RegexPreTokenizer, get_word_dfa, whitespace_pre_tokenizer

for mod in (native_tokenizer, native_normalizer, native_regex):
    assert any(mod.__file__.endswith(ext) for ext in importlib.machinery.EXTENSION_SUFFIXES)
    assert Path(mod.__file__).resolve().is_relative_to(Path(__import__("sys").prefix).resolve())

records = []


def check(text, normalizer, pre, pieces, registry=None):
    tok = Tokenizer(model=BpeModel(vocab=create_byte_vocab()), normalizer=normalizer,
                    pre_tokenizer=pre, special_tokens=registry)
    enc = tok.encode(text)
    ids, spans = [], []
    for word, span in pieces:
        values = [500] if word == "<END>" else list(word.encode("utf-8"))
        ids.extend(values)
        spans.extend([span] * len(values))
    assert enc.ids == ids, (text, enc.ids, ids)
    assert enc.offsets == spans, (text, enc.offsets, spans)
    assert enc.raw_text == text
    for i, span in enumerate(spans):
        assert enc.token_to_char(i) == span
    for pos in range(len(text) + 1):
        expected = next((i for i, (lo, hi) in enumerate(spans) if lo <= pos < hi), None)
        assert enc.char_to_token(pos) == expected
    records.append({
        "text": enc.raw_text,
        "normalizer": type(normalizer).__name__ if normalizer is not None else "None",
        "scanner": type(pre).__name__,
        "ids": list(enc.ids),
        "offsets": [list(span) for span in enc.offsets],
        "char_to_token": [enc.char_to_token(pos) for pos in range(len(text) + 1)],
    })
    return enc

special = SpecialTokenRegistry()
special.register("<END>", 500, role="eos")
pre = whitespace_pre_tokenizer()
check("ﬁ x<END>y", NfkdNormalizer(), pre,
      [("fi", (0, 1)), ("x", (2, 3)), ("<END>", (3, 8)), ("y", (8, 9))], special)
check("e\u0301 x", NfcNormalizer(), pre, [("é", (0, 2)), ("x", (3, 4))])
check("İ x", LowercaseNormalizer(), pre, [("i\u0307", (0, 1)), ("x", (2, 3))])
# Explicit DFA stays authoritative even if a regex is also provided.
dfa = RegexPreTokenizer(pattern=".", dfa=get_word_dfa(), keep_whitespace=False)
check("ab cd", None, dfa, [("ab", (0, 2)), ("cd", (3, 5))])
# The byte DFA produces replacement pieces for non-ASCII fallback bytes;
# each replacement is mapped back to the hull of the original character.
check(" a \té b", None, dfa, [("a", (1, 2)), ("\ufffd", (4, 5)),
       ("\ufffd", (4, 5)), ("b", (6, 7))])
# Composition combines alignment stages before projecting scanner offsets.
check("ﬁ x", NfkdNormalizer(), dfa, [("fi", (0, 1)), ("x", (2, 3))])
print("Installed native alignment accepted: six literal token/offset/character-query controls.")

# Optional evidence for the bounded public Pages lab. Default installed-wheel
# acceptance remains exactly the same six native checks.
if len(sys.argv) != 1:
    if len(sys.argv) != 5 or sys.argv[1] != "--capture" or sys.argv[3] != "--source":
        raise SystemExit("Expected --capture PATH --source COMMIT")
    source = sys.argv[4]
    if len(source) != 40 or any(c not in "0123456789abcdef" for c in source):
        raise SystemExit("Expected a full source commit SHA")
    Path(sys.argv[2]).write_text(json.dumps({"source": source, "cases": records}, indent=2) + "\n", encoding="utf-8")
