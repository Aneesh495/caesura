"""
Tests for Caesura CLI interface.
"""

import importlib
import os
import tempfile
import pytest
from click.testing import CliRunner
from caesura import __version__
from caesura.cli.main import cli
from caesura.vocab.vocab import create_byte_vocab
from caesura.models.bpe import BpeModel
from caesura.pipeline.tokenizer import Tokenizer
from caesura.io.format import BinarySerializer


def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "Caesura" in result.output
    assert "encode" in result.output
    assert "decode" in result.output
    assert "train" in result.output
    assert "benchmark" in result.output
    assert "verify" in result.output


def test_cli_reports_build_version():
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0, result.output
    assert result.output == f"caesura, version {__version__}\n"


def test_cli_encode_default():
    runner = CliRunner()
    result = runner.invoke(cli, ["encode", "hello world"])
    assert result.exit_code == 0
    assert "Encoded Tokens" in result.output


def test_cli_decode_default():
    runner = CliRunner()
    result = runner.invoke(cli, ["decode", "104, 101, 108, 108, 111"])
    assert result.exit_code == 0
    assert "Decoded Text" in result.output
    assert "hello" in result.output


def test_cli_decode_preserves_literal_bracket_markup():
    decoded = "[bold]hi[/bold]"
    ids = ",".join(str(b) for b in decoded.encode("ascii"))
    result = CliRunner().invoke(cli, ["decode", ids])
    assert result.exit_code == 0
    assert decoded in result.output


def test_cli_decode_default_restores_utf8_and_spaces():
    text = "café au lait ☕"
    ids = ",".join(str(byte) for byte in text.encode("utf-8"))
    result = CliRunner().invoke(cli, ["decode", ids])
    assert result.exit_code == 0
    assert text in result.output


def test_cli_decode_reports_invalid_token_id():
    result = CliRunner().invoke(cli, ["decode", "1,nope"])
    assert result.exit_code == 2
    assert "expected comma-separated integer token IDs" in result.output


@pytest.mark.parametrize("token", ["-1", "4294967296"])
def test_cli_decode_rejects_ids_outside_uint32(token):
    result = CliRunner().invoke(cli, ["decode", f"104,{token}"])
    assert result.exit_code == 2, result.output
    assert "token IDs must be between 0 and 4294967295" in result.output
    assert "Traceback" not in result.output


def test_cli_verify():
    result = CliRunner().invoke(cli, ["verify"])
    assert result.exit_code == 0
    assert "Component Health Check" in result.output
    assert "4 smoke checks passed" in result.output


def test_cli_verify_reports_failed_streaming_probe(monkeypatch):
    class WrongDecoder:
        def decode_bytes_step(self, chunk):
            return "incorrect"

    command_module = importlib.import_module("caesura.cli.main")
    monkeypatch.setattr(command_module, "IncrementalDecoder", WrongDecoder, raising=False)
    result = CliRunner().invoke(cli, ["verify"])
    assert result.exit_code == 1
    assert "Incremental UTF-8" in result.output
    assert "FAIL" in result.output
    assert "1 smoke check(s) failed" in result.output


def test_cli_benchmark():
    runner = CliRunner()
    result = runner.invoke(cli, ["benchmark", "-n", "1000"])
    assert result.exit_code == 0
    assert "Throughput Benchmark Results" in result.output
    assert "Tokens / Second" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["train"],
        ["inspect"],
        ["encode", "hello", "--model-path"],
        ["decode", "104", "--model-path"],
    ],
)
def test_cli_file_inputs_reject_directories(args, tmp_path):
    directory = tmp_path / "input.caesura"
    directory.mkdir()
    result = CliRunner().invoke(cli, [*args, str(directory)])
    assert result.exit_code == 2, result.output
    assert "is a directory" in result.output
    assert "Traceback" not in result.output


def test_cli_train_and_inspect():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmpdir:
        corpus_path = os.path.join(tmpdir, "corpus.txt")
        model_path = os.path.join(tmpdir, "model.caesura")
        with open(corpus_path, "w", encoding="utf-8") as f:
            f.write("apple banana apple orange banana apple grape\n" * 20)

        # Train command
        train_res = runner.invoke(cli, ["train", corpus_path, "-o", model_path, "-v", "300", "-f", "2"])
        assert train_res.exit_code == 0
        assert os.path.exists(model_path)

        # Inspect command
        inspect_res = runner.invoke(cli, ["inspect", model_path])
        assert inspect_res.exit_code == 0
        assert "Model Metadata" in inspect_res.output
        assert "BpeModel" in inspect_res.output

        # Encode with trained model
        enc_res = runner.invoke(cli, ["encode", "apple banana", "-m", model_path])
        assert enc_res.exit_code == 0
        assert "Encoded Tokens" in enc_res.output


@pytest.mark.parametrize("count", ["0", "-10"])
def test_cli_benchmark_rejects_nonpositive_workload(count):
    result = CliRunner().invoke(cli, ["benchmark", "-n", count])
    assert result.exit_code == 2, result.output
    assert "Invalid value for" in result.output
    assert "Throughput Benchmark Results" not in result.output


def test_cli_benchmark_explains_when_the_timer_does_not_advance(monkeypatch):
    command_module = importlib.import_module("caesura.cli.main")
    monkeypatch.setattr(command_module, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: 10.0)}))
    result = CliRunner().invoke(cli, ["benchmark", "-n", "1000"])
    assert result.exit_code == 1, result.output
    assert "Benchmark timer did not advance" in result.output
    assert not isinstance(result.exception, ZeroDivisionError)


@pytest.mark.parametrize(
    "option,value",
    [("--vocab-size", "255"), ("--vocab-size", str(10**30)),
     ("--min-freq", "0"), ("--min-freq", "-1")],
)
def test_cli_train_rejects_invalid_sizes_without_touching_the_model(tmp_path, option, value, monkeypatch):
    from unittest.mock import Mock

    trainer = Mock()
    command_module = importlib.import_module("caesura.cli.main")
    monkeypatch.setattr(command_module, "BpeTrainer", trainer)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("apple apple", encoding="utf-8")
    output = tmp_path / "saved.caesura"
    output.write_bytes(b"saved model")
    result = CliRunner().invoke(cli, ["train", str(corpus), "-o", str(output), option, value])
    assert result.exit_code == 2, result.output
    assert "Invalid value for" in result.output
    assert option in result.output
    assert "Training BPE" not in result.output
    trainer.assert_not_called()
    assert output.read_bytes() == b"saved model"
