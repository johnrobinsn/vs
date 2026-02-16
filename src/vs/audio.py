"""Audio I/O: load, resample, save."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

MODEL_SAMPLE_RATE = 8000

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}


def load_audio(path: str | Path, target_sr: int = MODEL_SAMPLE_RATE) -> torch.Tensor:
    """Load an audio file and resample to target sample rate as mono.

    Returns:
        1D tensor of shape [num_samples] at target_sr Hz.
    """
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    data, sr = sf.read(str(path), dtype="float32")
    # data shape: [num_samples] for mono, [num_samples, channels] for multi-channel

    waveform = torch.from_numpy(data)

    # Convert to mono
    if waveform.dim() == 2:
        waveform = waveform.mean(dim=1)

    # Resample if needed
    if sr != target_sr:
        waveform = waveform.unsqueeze(0)  # [1, L] for Resample
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform).squeeze(0)

    return waveform  # [num_samples]


def save_audio(waveform: torch.Tensor, path: str | Path, sample_rate: int = MODEL_SAMPLE_RATE) -> None:
    """Save a 1D waveform tensor to a WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if waveform.dim() == 2:
        waveform = waveform.squeeze(0)

    data = waveform.cpu().numpy()
    sf.write(str(path), data, sample_rate)
