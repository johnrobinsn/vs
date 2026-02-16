"""Tests for the CLI interface."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import soundfile as sf
import torch
from click.testing import CliRunner

from vs.audio import MODEL_SAMPLE_RATE
from vs.cli import main
from tests.conftest import save_test_wav, make_mixture, make_speaker_signal


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def cli_source_and_sample(tmp_path):
    """Create source and sample WAV files for CLI tests."""
    source_path = tmp_path / "source.wav"
    sample_path = tmp_path / "sample.wav"

    a = make_speaker_signal(300.0, duration=1.0)
    b = make_speaker_signal(500.0, duration=1.0)
    mixture = make_mixture([a, b])

    save_test_wav(source_path, mixture)
    save_test_wav(sample_path, a[:4000])

    return source_path, sample_path


class TestMainGroup:
    def test_help(self, runner):
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Voice Separate" in result.output

    def test_version(self, runner):
        result = runner.invoke(main, ["--version"])
        assert result.exit_code == 0


class TestExtractCommand:
    def test_help(self, runner):
        result = runner.invoke(main, ["extract", "--help"])
        assert result.exit_code == 0
        assert "SOURCE" in result.output
        assert "SAMPLE" in result.output

    @patch("vs.extract.extract_file")
    def test_basic_invocation(self, mock_extract, runner, cli_source_and_sample, tmp_path):
        source, sample = cli_source_and_sample
        out = tmp_path / "out.wav"

        mock_extract.return_value = (out, tmp_path / "out.json")

        result = runner.invoke(main, [
            "extract", str(source), str(sample),
            "-o", str(out), "-d", "cpu", "-q",
        ])
        assert result.exit_code == 0
        mock_extract.assert_called_once()

    @patch("vs.extract.extract_file")
    def test_no_timestamps_flag(self, mock_extract, runner, cli_source_and_sample, tmp_path):
        source, sample = cli_source_and_sample
        out = tmp_path / "out.wav"
        mock_extract.return_value = (out, None)

        result = runner.invoke(main, [
            "extract", str(source), str(sample),
            "-o", str(out), "-q", "--no-timestamps",
        ])
        assert result.exit_code == 0
        _, kwargs = mock_extract.call_args
        assert kwargs.get("generate_timestamps") is False

    def test_nonexistent_source(self, runner, tmp_path):
        sample = tmp_path / "sample.wav"
        save_test_wav(sample, torch.randn(4000))

        result = runner.invoke(main, [
            "extract", "/nonexistent/source.wav", str(sample),
        ])
        assert result.exit_code != 0

    @patch("vs.extract.extract_file")
    def test_file_not_found_error(self, mock_extract, runner, cli_source_and_sample):
        source, sample = cli_source_and_sample
        mock_extract.side_effect = FileNotFoundError("File not found")

        result = runner.invoke(main, [
            "extract", str(source), str(sample), "-q",
        ])
        assert result.exit_code == 1
        assert "File not found" in result.output


class TestBatchCommand:
    def test_help(self, runner):
        result = runner.invoke(main, ["batch", "--help"])
        assert result.exit_code == 0
        assert "SOURCES" in result.output

    @patch("vs.extract.extract_file")
    @patch("vs.model.load_model")
    def test_batch_directory(self, mock_load_model, mock_extract, runner, tmp_path):
        src_dir = tmp_path / "sources"
        src_dir.mkdir()
        for name in ["a.wav", "b.wav"]:
            signal = make_speaker_signal(440.0, duration=0.5)
            save_test_wav(src_dir / name, signal)

        sample = tmp_path / "sample.wav"
        save_test_wav(sample, torch.randn(4000))

        out_dir = tmp_path / "output"

        mock_model = MagicMock()
        mock_load_model.return_value = mock_model
        mock_extract.return_value = (tmp_path / "out.wav", tmp_path / "out.json")

        result = runner.invoke(main, [
            "batch", str(src_dir), str(sample),
            "-o", str(out_dir), "-d", "cpu", "-q",
        ])
        assert result.exit_code == 0
        assert mock_extract.call_count == 2

    def test_batch_no_files(self, runner, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        sample = tmp_path / "sample.wav"
        save_test_wav(sample, torch.randn(4000))

        result = runner.invoke(main, [
            "batch", str(empty_dir), str(sample), "-q",
        ])
        assert result.exit_code == 1
        assert "No audio files" in result.output
