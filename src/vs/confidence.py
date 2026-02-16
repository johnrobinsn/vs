"""Confidence scoring for speaker extraction quality."""

import torch
import numpy as np


def compute_confidence(
    mixture: torch.Tensor,
    extracted: torch.Tensor,
    enrollment: torch.Tensor,
) -> float:
    """Compute an overall confidence score for the extraction.

    The score combines:
    1. Energy ratio: How much signal energy was preserved (vs silence)
    2. Spectral similarity: How similar the extracted audio's spectral
       characteristics are to the enrollment sample

    Args:
        mixture: Original mixture waveform [L].
        extracted: Extracted speaker waveform [L].
        enrollment: Reference speaker waveform [L_aux].

    Returns:
        Confidence score between 0.0 and 1.0.
    """
    mix_energy = (mixture**2).mean().item()
    ext_energy = (extracted**2).mean().item()
    enr_energy = (enrollment**2).mean().item()

    if mix_energy < 1e-10:
        return 0.0

    # Energy ratio score: extracted should have meaningful energy but less than mixture
    energy_ratio = ext_energy / (mix_energy + 1e-10)
    # Expect ratio between 0.01 and 1.0 for a good extraction
    energy_score = min(1.0, max(0.0, energy_ratio * 2.0))
    # Penalize if almost no energy extracted
    if energy_ratio < 0.005:
        energy_score = energy_ratio / 0.005 * 0.3

    # Spectral similarity between extracted and enrollment
    spectral_score = _spectral_similarity(extracted, enrollment)

    # Combine scores (weighted)
    confidence = 0.4 * energy_score + 0.6 * spectral_score
    return float(np.clip(confidence, 0.0, 1.0))


def compute_segment_confidence(
    segment: torch.Tensor,
    enrollment: torch.Tensor,
) -> float:
    """Compute confidence for a single speech segment.

    Args:
        segment: Extracted audio segment [L_seg].
        enrollment: Reference speaker waveform [L_aux].

    Returns:
        Confidence score between 0.0 and 1.0.
    """
    seg_energy = (segment**2).mean().item()
    if seg_energy < 1e-10:
        return 0.0

    return float(np.clip(_spectral_similarity(segment, enrollment), 0.0, 1.0))


def _spectral_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute spectral similarity between two waveforms using MFCC-like features."""
    # Use simple FFT-based spectral envelope comparison
    n_fft = 512
    hop = 256

    def _spectral_envelope(wav: torch.Tensor) -> torch.Tensor:
        if wav.numel() < n_fft:
            wav = torch.nn.functional.pad(wav, (0, n_fft - wav.numel()))
        spec = torch.stft(
            wav.unsqueeze(0),
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=torch.hann_window(n_fft, device=wav.device),
            return_complex=True,
        )
        mag = spec.abs().mean(dim=-1).squeeze(0)  # average over time -> [n_freq]
        return mag / (mag.sum() + 1e-10)  # normalize

    env_a = _spectral_envelope(a)
    env_b = _spectral_envelope(b)

    # Cosine similarity
    similarity = torch.nn.functional.cosine_similarity(
        env_a.unsqueeze(0), env_b.unsqueeze(0)
    ).item()

    # Map from [-1, 1] to [0, 1]
    return (similarity + 1.0) / 2.0
