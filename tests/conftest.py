"""Shared test fixtures: synthetic audio generation."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import soundfile as sf
import torch

from vs.audio import MODEL_SAMPLE_RATE


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow", action="store_true", default=False,
        help="Run slow tests (require real model + optional GPU)",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="need --run-slow option to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


def save_test_wav(path: Path, waveform: torch.Tensor, sample_rate: int = MODEL_SAMPLE_RATE) -> None:
    """Save a waveform tensor to a WAV file for testing."""
    data = waveform.numpy()
    if data.ndim == 2:
        data = data.T  # soundfile expects [samples, channels]
    sf.write(str(path), data, sample_rate)


def make_speaker_signal(
    freq: float,
    duration: float = 1.0,
    sample_rate: int = MODEL_SAMPLE_RATE,
    amplitude: float = 0.5,
) -> torch.Tensor:
    """Generate a synthetic speaker signal using multiple harmonics."""
    t = torch.linspace(0, duration, int(sample_rate * duration))
    signal = amplitude * torch.sin(2 * torch.pi * freq * t)
    signal += amplitude * 0.5 * torch.sin(2 * torch.pi * freq * 2 * t)
    signal += amplitude * 0.25 * torch.sin(2 * torch.pi * freq * 3 * t)
    return signal


def make_mixture(
    signals: list[torch.Tensor],
    gains: list[float] | None = None,
) -> torch.Tensor:
    """Mix multiple signals together at specified gains."""
    if gains is None:
        gains = [1.0] * len(signals)

    max_len = max(s.numel() for s in signals)
    padded = [torch.nn.functional.pad(s, (0, max_len - s.numel())) for s in signals]

    mixture = torch.zeros(max_len)
    for signal, gain in zip(padded, gains):
        mixture += gain * signal

    return mixture


@pytest.fixture
def speaker_a():
    return make_speaker_signal(300.0, duration=2.0)


@pytest.fixture
def speaker_b():
    return make_speaker_signal(500.0, duration=2.0)


@pytest.fixture
def mixture_ab(speaker_a, speaker_b):
    return make_mixture([speaker_a, speaker_b])


@pytest.fixture
def sample_a():
    return make_speaker_signal(300.0, duration=0.5)


@pytest.fixture
def sample_b():
    return make_speaker_signal(500.0, duration=0.5)


@pytest.fixture
def tmp_wav(tmp_path) -> Path:
    wav_path = tmp_path / "test.wav"
    signal = make_speaker_signal(440.0, duration=1.0)
    save_test_wav(wav_path, signal)
    return wav_path


@pytest.fixture
def tmp_wav_stereo(tmp_path) -> Path:
    wav_path = tmp_path / "stereo.wav"
    signal = make_speaker_signal(440.0, duration=1.0)
    stereo = torch.stack([signal, signal * 0.8])  # [2, L]
    save_test_wav(wav_path, stereo)
    return wav_path


@pytest.fixture
def tmp_source_and_sample(tmp_path, speaker_a, speaker_b, sample_a):
    source_path = tmp_path / "source.wav"
    sample_path = tmp_path / "sample.wav"

    mixture = make_mixture([speaker_a, speaker_b])
    save_test_wav(source_path, mixture)
    save_test_wav(sample_path, sample_a)

    return source_path, sample_path


@pytest.fixture
def mock_model():
    model = MagicMock()

    def fake_forward(mix, aux):
        return mix * 0.5

    model.side_effect = fake_forward
    model.return_value = None
    model.eval = MagicMock(return_value=model)
    model.to = MagicMock(return_value=model)
    model.__call__ = fake_forward

    return model
