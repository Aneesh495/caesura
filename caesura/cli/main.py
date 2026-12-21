"""
Caesura Command-Line Interface and Inspection Tool
"""

import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

from caesura import __version__
from caesura.decoder import ByteLevelDecoder, IncrementalDecoder
from caesura.vocab.vocab import create_byte_vocab, Vocabulary
from caesura.models.bpe import BpeModel
from caesura.trainers.bpe_trainer import BpeTrainer
from caesura.pipeline.tokenizer import Tokenizer
from caesura.io.format import BinarySerializer
from caesura.io.tiktoken_io import TiktokenLoader
from caesura.io.huggingface_io import load_huggingface_json, save_huggingface_json
from caesura.regex.compiler import whitespace_pre_tokenizer

console = Console()
INPUT_FILE = click.Path(exists=True, dir_okay=False)


@click.group()
@click.version_option(version=__version__, prog_name="caesura")
def cli():
    """Caesura: High-Throughput Subword Tokenization and Finite-State Lexical Engine"""
    pass


@cli.command()
@click.argument("text")
@click.option("--model-path", "-m", default=None, type=INPUT_FILE, help="Path to .caesura model file")
def encode(text, model_path):
    """Encode text string into subword tokens and print boundaries."""
    if model_path:
        serializer = BinarySerializer()
        tok = serializer.load(model_path)
    else:
        # Default Byte-level BPE model
        vocab = create_byte_vocab()
        vocab.add_token(" ", 256)
        model = BpeModel(vocab=vocab)
        tok = Tokenizer(model=model, pre_tokenizer=whitespace_pre_tokenizer(keep_whitespace=True))

    encoding = tok.encode(text)

    table = Table(title=f"Encoded Tokens (Total: {len(encoding)})")
    table.add_column("Index", style="cyan")
    table.add_column("Token ID", style="magenta")
    table.add_column("Piece", style="green")
    table.add_column("Offsets", style="yellow")
    table.add_column("Special", style="red")

    for i in range(len(encoding)):
        tid = encoding.ids[i]
        piece = repr(encoding.tokens[i])
        offsets = f"{encoding.offsets[i][0]}..{encoding.offsets[i][1]}"
        spec = "Yes" if encoding.special_tokens_mask[i] else "No"
        table.add_row(str(i), str(tid), piece, offsets, spec)

    console.print(table)


@cli.command()
@click.argument("ids_str")
@click.option("--model-path", "-m", default=None, type=INPUT_FILE, help="Path to .caesura model file")
def decode(ids_str, model_path):
    """Decode comma-separated token IDs back into string."""
    try:
        ids = [int(x.strip()) for x in ids_str.split(",")] if ids_str.strip() else []
    except ValueError as exc:
        raise click.BadParameter(
            "expected comma-separated integer token IDs", param_hint="ids_str"
        ) from exc
    if any(not 0 <= token_id <= 0xFFFFFFFF for token_id in ids):
        raise click.BadParameter(
            "token IDs must be between 0 and 4294967295", param_hint="ids_str"
        )
    if model_path:
        serializer = BinarySerializer()
        tok = serializer.load(model_path)
    else:
        vocab = create_byte_vocab()
        model = BpeModel(vocab=vocab)
        tok = Tokenizer(model=model, decoder=ByteLevelDecoder())

    decoded = tok.decode(ids)
    console.print(Panel(Text(decoded), title="Decoded Text", border_style="green"))


@cli.command()
@click.argument("corpus_path", type=INPUT_FILE)
@click.option("--output", "-o", default="model.caesura", help="Output path for trained model")
@click.option("--vocab-size", "-v", default=1000, type=click.IntRange(min=256, max=sys.maxsize),
              help="Target vocabulary size, including the 256 byte tokens")
@click.option("--min-freq", "-f", default=2, type=click.IntRange(min=1, max=sys.maxsize),
              help="Minimum merge frequency")
def train(corpus_path, output, vocab_size, min_freq):
    """Train a Byte-Pair Encoding model on corpus text files."""
    console.print(f"[bold cyan]Training BPE model from {corpus_path}...[/bold cyan]")
    trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=min_freq)

    t0 = time.perf_counter()
    model = trainer.train_from_files([corpus_path])
    t1 = time.perf_counter()

    tok = Tokenizer(model=model, pre_tokenizer=whitespace_pre_tokenizer(keep_whitespace=True))
    serializer = BinarySerializer()
    serializer.save(tok, output)

    console.print(f"[bold green]Model trained in {t1 - t0:.2f}s and saved to {output}[/bold green]")
    console.print(f"Total vocabulary size: {len(model.vocab)}")
    console.print(f"Total merge rules: {model.num_merges}")


@cli.command()
@click.argument("model_path", type=INPUT_FILE)
def inspect(model_path):
    """Inspect model metadata and header attributes."""
    if model_path.endswith(".caesura"):
        serializer = BinarySerializer()
        tok = serializer.load(model_path)
    elif model_path.endswith(".json"):
        tok = load_huggingface_json(model_path)
    elif model_path.endswith(".tiktoken"):
        loader = TiktokenLoader()
        tok = loader.load_tiktoken(model_path)
    else:
        raise click.BadParameter(
            "expected a .caesura, .json, or .tiktoken model", param_hint="model_path"
        )

    table = Table(title="Model Metadata")
    table.add_column("Attribute", style="cyan")
    table.add_column("Value", style="magenta")

    table.add_row("Model Type", tok.model.__class__.__name__)
    table.add_row("Vocab Size", str(len(tok.model.vocab) if hasattr(tok.model, "vocab") else 0))
    table.add_row("Special Tokens", str(len(tok.special_tokens)))
    table.add_row("Has Normalizer", str(tok.normalizer is not None))
    table.add_row("Has Pre-Tokenizer", str(tok.pre_tokenizer is not None))

    console.print(table)


@cli.command()
@click.option("--num-tokens", "-n", default=100000, type=click.IntRange(min=1),
              help="Number of synthetic tokens to benchmark")
def benchmark(num_tokens):
    """Run throughput benchmark across encoding and decoding routines."""
    console.print(f"[bold cyan]Benchmarking Caesura subword engine with {num_tokens} tokens...[/bold cyan]")

    vocab = create_byte_vocab()
    vocab.add_token(" ", 256)
    bpe = BpeModel(vocab=vocab)
    bpe.add_merge("t", "h", rank=0, merged_token="th")
    bpe.add_merge("th", "e", rank=1, merged_token="the")
    bpe.add_merge("the", " ", rank=2, merged_token="the ")

    tok = Tokenizer(model=bpe, pre_tokenizer=None)

    sample_sentence = "the quick brown fox jumps over the lazy dog " * 20
    repeats = max(1, num_tokens // 200)

    # Warmup
    _ = tok.encode(sample_sentence)

    # Encode benchmark
    t0 = time.perf_counter()
    for _ in range(repeats):
        enc = tok.encode(sample_sentence)
    t1 = time.perf_counter()

    elapsed = t1 - t0
    if elapsed <= 0:
        raise click.ClickException("Benchmark timer did not advance; try a larger workload")
    total_tokens_processed = len(enc) * repeats
    throughput = total_tokens_processed / elapsed

    table = Table(title="Throughput Benchmark Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total Tokens", f"{total_tokens_processed:,}")
    table.add_row("Wall Clock Time", f"{elapsed:.4f}s")
    table.add_row("Tokens / Second", f"{throughput:,.0f} tok/s")
    table.add_row("Megabytes / Second", f"{(len(sample_sentence.encode('utf-8')) * repeats) / (elapsed * 1024 * 1024):.2f} MB/s")

    console.print(table)


@cli.command()
def verify():
    """Run deterministic smoke checks against the installed tokenizer code."""
    def make_tokenizer():
        model = BpeModel(vocab=create_byte_vocab())
        model.add_merge("a", "b", rank=0, merged_token="ab")
        return Tokenizer(model=model)

    def bpe_roundtrip():
        tokenizer = make_tokenizer()
        encoded = tokenizer.encode("ab")
        return encoded.tokens == ["ab"] and tokenizer.decode(encoded.ids) == "ab"

    def lexer_spans():
        lexer = whitespace_pre_tokenizer()
        return lexer.split_with_offsets("red  blue") == [("red", 0, 3), ("blue", 5, 9)]

    def streaming_utf8():
        decoder = IncrementalDecoder()
        payload = "🚀".encode("utf-8")
        return decoder.decode_bytes_step(payload[:2]) == "" and decoder.decode_bytes_step(payload[2:]) == "🚀"

    def mmap_model():
        tokenizer = make_tokenizer()
        expected = tokenizer.encode("ab").ids
        serializer = BinarySerializer()
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "smoke.caesura")
            serializer.save(tokenizer, path)
            restored = serializer.load_mmap(path)
            return restored.encode("ab").ids == expected and restored.decode(expected) == "ab"

    checks = [
        ("BPE merge and decode", bpe_roundtrip),
        ("DFA token boundaries", lexer_spans),
        ("Incremental UTF-8", streaming_utf8),
        ("Memory-mapped model round trip", mmap_model),
    ]

    table = Table(title="Component Health Check")
    table.add_column("Probe", style="cyan")
    table.add_column("Status")
    failures = 0
    for name, check in checks:
        try:
            ok = check()
            status = Text("PASS", style="green") if ok else Text("FAIL: unexpected result", style="red")
        except Exception as error:
            ok = False
            status = Text(f"FAIL: {error}", style="red")
        failures += not ok
        table.add_row(name, status)

    console.print(table)
    if failures:
        raise click.ClickException(f"{failures} smoke check(s) failed")
    console.print(f"[bold green]{len(checks)} smoke checks passed.[/bold green]")

if __name__ == "__main__":
    cli()
