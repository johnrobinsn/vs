"""Tests for the extraction pipeline."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torchaudio

from vs.audio import MODEL_SAMPLE_RATE
from vs.extract import (
    _count_chunks,
    _crossfade,
    _json_path,
    _output_path,
    _resolve_device,
    extract_file,
)


class TestResolveDevice:
    def test_auto_returns_string(self):
        device = _resolve_device("auto")
        assert device in ("cpu", "cuda")

    def test_explicit_cpu(self):
        assert _resolve_device("cpu") == "cpu"

    def test_explicit_cuda(self):
        assert _resolve_device("cuda") == "cuda"


class TestOutputPath:
    def test_default_from_source(self):
        p = _output_path(Path("/some/dir/interview.mp3"), None)
        assert p == Path("/some/dir/interview_extracted.wav")

    def test_explicit_output(self):
        p = _output_path(Path("/some/dir/interview.mp3"), Path("/other/out.wav"))
        assert p == Path("/other/out.wav")


class TestJsonPath:
    def test_json_from_wav(self):
        p = _json_path(Path("/some/dir/output.wav"))
        assert p == Path("/some/dir/output.json")


class TestCrossfade:
    def test_no_overlap(self):
        a = torch.ones(100)
        b = torch.ones(100) * 2
        result = _crossfade(a, b, 0)
        assert result.numel() == 200
        assert result[0].item() == 1.0
        assert result[-1].item() == 2.0

    def test_with_overlap(self):
        a = torch.ones(100)
        b = torch.ones(100) * 2
        result = _crossfade(a, b, 20)
        # Total length should be 200 - 20 = 180
        assert result.numel() == 180
        # Start should be 1.0 (from a)
        assert result[0].item() == pytest.approx(1.0)
        # End should be 2.0 (from b)
        assert result[-1].item() == pytest.approx(2.0)

    def test_crossfade_midpoint(self):
        a = torch.ones(100)
        b = torch.zeros(100)
        result = _crossfade(a, b, 20)
        # At the midpoint of crossfade, should be ~0.5
        crossfade_start = 80  # a length - overlap
        midpoint = crossfade_start + 10
        assert 0.3 < result[midpoint].item() < 0.7


class TestCountChunks:
    def test_single_chunk(self):
        assert _count_chunks(1000, 2000, 200) == 1

    def test_two_chunks(self):
        assert _count_chunks(2000, 1500, 200) == 2

    def test_many_chunks(self):
        total = 80000  # 10 seconds at 8kHz
        chunk = 24000  # 3 seconds
        overlap = 1600  # 0.2 seconds
        n = _count_chunks(total, chunk, overlap)
        assert n >= 3


class TestExtractFile:
    @patch("vs.extract.load_model")
    @patch("vs.extract.extract_speaker")
    def test_basic_extraction(self, mock_extract, mock_load_model, tmp_source_and_sample, tmp_path):
        source_path, sample_path = tmp_source_and_sample

        # Mock model
        fake_model = MagicMock()
        mock_load_model.return_value = fake_model

        # Mock extraction: return half the mixture
        def fake_extract(model, mix, enr, device="cpu"):
            return mix * 0.5
        mock_extract.side_effect = fake_extract

        out_path = tmp_path / "result.wav"
        audio_out, json_out = extract_file(
            source=source_path,
            sample=sample_path,
            output=out_path,
            device="cpu",
            quiet=True,
        )

        assert audio_out.exists()
        assert json_out is not None
        assert json_out.exists()

    @patch("vs.extract.load_model")
    @patch("vs.extract.extract_speaker")
    def test_no_timestamps(self, mock_extract, mock_load_model, tmp_source_and_sample, tmp_path):
        source_path, sample_path = tmp_source_and_sample

        fake_model = MagicMock()
        mock_load_model.return_value = fake_model
        mock_extract.side_effect = lambda model, mix, enr, device="cpu": mix * 0.5

        out_path = tmp_path / "result.wav"
        audio_out, json_out = extract_file(
            source=source_path,
            sample=sample_path,
            output=out_path,
            device="cpu",
            quiet=True,
            generate_timestamps=False,
        )

        assert audio_out.exists()
        assert json_out is None

    @patch("vs.extract.load_model")
    @patch("vs.extract.extract_speaker")
    def test_default_output_path(self, mock_extract, mock_load_model, tmp_source_and_sample):
        source_path, sample_path = tmp_source_and_sample

        fake_model = MagicMock()
        mock_load_model.return_value = fake_model
        mock_extract.side_effect = lambda model, mix, enr, device="cpu": mix * 0.5

        audio_out, _ = extract_file(
            source=source_path,
            sample=sample_path,
            device="cpu",
            quiet=True,
        )

        expected = source_path.parent / "source_extracted.wav"
        assert audio_out == expected
        assert audio_out.exists()

    @patch("vs.extract.load_model")
    @patch("vs.extract.extract_speaker")
    def test_json_sidecar_content(self, mock_extract, mock_load_model, tmp_source_and_sample, tmp_path):
        source_path, sample_path = tmp_source_and_sample

        fake_model = MagicMock()
        mock_load_model.return_value = fake_model
        mock_extract.side_effect = lambda model, mix, enr, device="cpu": mix * 0.5

        out_path = tmp_path / "result.wav"
        _, json_out = extract_file(
            source=source_path,
            sample=sample_path,
            output=out_path,
            device="cpu",
            quiet=True,
        )

        with open(json_out) as f:
            data = json.load(f)

        assert data["source"] == "source.wav"
        assert data["sample"] == "sample.wav"
        assert "duration_sec" in data
        assert "overall_confidence" in data
        assert "segments" in data

    @patch("vs.extract.load_model")
    @patch("vs.extract.extract_speaker")
    def test_preloaded_model(self, mock_extract, mock_load_model, tmp_source_and_sample, tmp_path):
        """When model is passed, load_model should not be called."""
        source_path, sample_path = tmp_source_and_sample

        preloaded = MagicMock()
        mock_extract.side_effect = lambda model, mix, enr, device="cpu": mix * 0.5

        out_path = tmp_path / "result.wav"
        extract_file(
            source=source_path,
            sample=sample_path,
            output=out_path,
            device="cpu",
            quiet=True,
            model=preloaded,
        )

        mock_load_model.assert_not_called()
