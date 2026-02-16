"""Tests for model loading and inference."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from vs.model import (
    MODEL_CONFIG,
    _build_model,
    _load_checkpoint,
    extract_speaker,
    load_model,
)


class TestBuildModel:
    def test_build_model_creates_instance(self):
        model = _build_model()
        assert model is not None
        assert hasattr(model, "forward")

    def test_build_model_has_correct_layers(self):
        model = _build_model()
        assert model.num_layers == MODEL_CONFIG["num_layers"]
        assert len(model.dual_mdl) == MODEL_CONFIG["num_layers"]

    def test_build_model_forward_shape(self):
        """Test that the model can do a forward pass with correct I/O shapes."""
        model = _build_model()
        model.eval()

        # Small synthetic inputs
        mix = torch.randn(1, 4000)  # 0.5 sec at 8kHz
        aux = torch.randn(1, 2000)  # 0.25 sec

        with torch.no_grad():
            out = model(mix, aux)

        assert out.shape[0] == 1
        # Output length should be close to input length
        assert abs(out.shape[1] - 4000) < 100


class TestLoadCheckpoint:
    def test_load_checkpoint_with_module_prefix(self, tmp_path):
        """Test that 'module.' prefix is stripped from state dict keys."""
        model = _build_model()

        # Create a fake checkpoint with 'module.' prefixed keys
        original_state = model.state_dict()
        prefixed_state = {"module." + k: v for k, v in original_state.items()}
        ckpt = {"model_state_dict": prefixed_state}

        ckpt_path = tmp_path / "test.pth.tar"
        torch.save(ckpt, str(ckpt_path))

        loaded_model = _load_checkpoint(_build_model(), ckpt_path)
        assert loaded_model is not None

    def test_load_checkpoint_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            load_model(weights_path="/nonexistent/weights.pth.tar")


class TestExtractSpeaker:
    def test_extract_speaker_output_shape(self):
        model = _build_model()
        model.eval()

        mix = torch.randn(8000)  # 1 sec at 8kHz
        enr = torch.randn(4000)  # 0.5 sec

        result = extract_speaker(model, mix, enr, device="cpu")

        assert result.dim() == 1
        # Output should be close to input length
        assert abs(result.numel() - 8000) < 100

    def test_extract_speaker_on_cpu(self):
        model = _build_model()
        model.eval()

        mix = torch.randn(4000)
        enr = torch.randn(2000)

        result = extract_speaker(model, mix, enr, device="cpu")
        assert result.device == torch.device("cpu")
